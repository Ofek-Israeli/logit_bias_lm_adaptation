#!/usr/bin/env python3
r"""Estimate per-token IWRE(y) from a confirmatory JSONL dataset.

IWRE stands for importance-weighted reward estimator.

Estimator:
  iwre_hat(y) = (1 / N) * sum_{rows} sum_{t in sampled(row)}
                  1{token_t = y} * r(row) / p0(token_t | prefix_t)

Equivalent formula:
  \frac{1}{M} \sum_{j=1}^m \sum_{k=1}^{n_j} \sum_{\ell=1}^{m_{j, k}}
  \frac{\mathbf{1}\left\{Y_{j, k, t_{j, k, \ell}}=y\right\}}
  {\pi_0\left(y \mid X_j, Y_{j, k, 1: t_{j, k, \ell}-1}\right)} r\left(Y_{j, k}\right)

where sampled(row) chooses min(s, n_tokens) positions uniformly without
replacement for each trajectory row.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import (
    get_designation,
    get_devices,
    get_int,
    get_model_backend,
    get_str,
    load_config,
    require_split_yaml_path,
    validate_runtime_config,
)
from model_load_utils import load_causal_lm
from vocab_size_utils import infer_vocab_size_from_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "calculate_iwre_from_confirmatory_dataset"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ROW_INDEX_KEY = "__row_index__"
ROW_PAYLOAD_KEY = "__row_payload__"
EPS = 1e-12


@dataclass
class RowWorkItem:
    row_index: int
    prompt_text: str
    gen_ids: list[int]
    sampled_positions: list[int]  # 0-indexed over gen_ids
    reward: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute IWRE vector from confirmatory dataset.")
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Sampled positions per trajectory (s).",
    )
    parser.add_argument("--output-pt", default=None, help="Output .pt path for IWRE tensor.")
    parser.add_argument("--model-name", default=None, help="HF model/tokenizer id.")
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Trajectory rows per forward batch per worker.",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap (0 = all).")
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="Model compute dtype.",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help='Comma-separated devices (e.g., "cuda:0,cuda:1" or "cpu").',
    )
    parser.add_argument(
        "--progress-log-every",
        type=int,
        default=None,
        help="Log worker progress every N processed rows (0 disables periodic logs).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Trust remote code when loading model/tokenizer.",
    )
    parser.add_argument(
        "--split-yaml-path",
        default=None,
        help="Split YAML path used to exclude the valid subset (required for IWRE target).",
    )
    return parser.parse_args()


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(value)


def _parse_reward(obj: dict[str, Any], row_index: int) -> float:
    has_correct = "correct" in obj
    has_correctness = "correctness" in obj
    if not has_correct and not has_correctness:
        raise ValueError(f"Missing correctness field at row_index={row_index}.")
    val_a = _coerce_bool(obj.get("correct", False))
    val_b = _coerce_bool(obj.get("correctness", False))
    if has_correct and has_correctness and val_a != val_b:
        raise ValueError(
            f"correct != correctness at row_index={row_index}: {obj.get('correct')} vs {obj.get('correctness')}"
        )
    return 1.0 if (val_a if has_correct else val_b) else 0.0


def _extract_gen_ids(obj: dict[str, Any], row_index: int, vocab_size: int | None = None) -> list[int]:
    gen = obj.get("generated_token_ids")
    out = obj.get("output_token_ids")
    if gen is None and out is None:
        raise ValueError(f"Missing generated_token_ids/output_token_ids at row_index={row_index}.")
    if gen is not None and out is not None and gen != out:
        raise ValueError(f"generated_token_ids != output_token_ids at row_index={row_index}.")

    src = gen if isinstance(gen, list) else out
    if not isinstance(src, list):
        raise ValueError(f"Token id field must be a list at row_index={row_index}.")

    ids: list[int] = []
    for tok in src:
        try:
            tok_id = int(tok)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-integer token id at row_index={row_index}: {tok!r}") from exc
        if tok_id < 0:
            raise ValueError(f"Token id must be non-negative at row_index={row_index}: {tok_id}")
        if vocab_size is not None and tok_id >= int(vocab_size):
            raise ValueError(
                f"Token id out of range at row_index={row_index}: {tok_id} not in [0, {int(vocab_size)})"
            )
        ids.append(tok_id)

    expected_len = obj.get("generated_num_tokens")
    if expected_len is not None:
        try:
            exp_len_int = int(expected_len)
        except (TypeError, ValueError):
            exp_len_int = -1
        if exp_len_int >= 0 and exp_len_int != len(ids):
            raise ValueError(
                f"generated_num_tokens mismatch at row_index={row_index}: expected {exp_len_int}, got {len(ids)}"
            )
    return ids


def _sample_positions(num_tokens: int, s: int, seed: int, row_index: int) -> list[int]:
    if num_tokens <= 0:
        return []
    take = min(s, num_tokens)
    if take == num_tokens:
        return list(range(num_tokens))
    # Deterministic per-row sampling independent of worker sharding.
    row_seed = (int(seed) * 1_000_003 + int(row_index) * 97_409) & 0xFFFFFFFF
    rng = random.Random(row_seed)
    return sorted(rng.sample(range(num_tokens), take))


def _torch_dtype_from_name(dtype_name: str) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name!r}")


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "INPUT_JSONL_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "IWRE_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "IWRE_OUTPUT_PT_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "NUM_SAMPLED_POSITIONS", 0)
    )
    model_name = args.model_name or get_str(cfg, "MODEL_NAME_OR_PATH", DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, "IWRE_SEED", 42)
    batch_size = int(args.batch_size) if args.batch_size is not None else get_int(cfg, "IWRE_BATCH_SIZE", 8)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "IWRE_MAX_ROWS", 0)
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, "IWRE_PROGRESS_LOG_EVERY", 200)
    )
    dtype_name = args.dtype or get_str(cfg, "IWRE_DTYPE", "float16") or "float16"
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, "TRUST_REMOTE_CODE", "y") == "y"
    )
    model_backend = get_model_backend(cfg) if cfg else "transformers"

    cfg_devices_raw = get_str(cfg, "DEVICES", "").strip() if cfg else ""
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(",") if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ["cuda:0"]

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or INPUT_JSONL_PATH in config).")
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or IWRE_OUTPUT_PT_PATH in config).")
    if sampled_positions <= 0:
        raise ValueError("NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0.")
    if batch_size <= 0:
        raise ValueError("IWRE_BATCH_SIZE / --batch-size must be > 0.")
    if not devices:
        raise ValueError("No devices configured.")
    if max_rows < 0:
        raise ValueError("--max-rows must be >= 0.")
    if progress_log_every < 0:
        raise ValueError("--progress-log-every must be >= 0.")

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "output_pt": str(Path(output_pt).expanduser().resolve()),
        "num_sampled_positions": int(sampled_positions),
        "model_name": str(model_name),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "max_rows": int(max_rows),
        "progress_log_every": int(progress_log_every),
        "dtype_name": str(dtype_name),
        "dtype": _torch_dtype_from_name(dtype_name),
        "devices": devices,
        "trust_remote_code": bool(trust_remote_code),
        "model_backend": str(model_backend),
    }


def _normalize_variant(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _load_valid_problem_keys(split_yaml_path: str) -> set[tuple[str, str | None, int]]:
    # Reuse shared split parsing so this path stays consistent with other targets.
    from dataset_subset import parse_split_yaml

    splits = parse_split_yaml(split_yaml_path)
    if "valid" not in splits:
        raise ValueError(f"Split YAML must define a 'valid' subset: {split_yaml_path}")

    keys: set[tuple[str, str | None, int]] = set()
    for hf_split, variant, index in splits["valid"]:
        keys.add((str(hf_split).strip(), _normalize_variant(variant), int(index)))
    return keys


def _problem_key_from_row(
    *,
    obj: dict[str, Any],
    line_no: int,
    input_jsonl: Path,
) -> tuple[str, str | None, int]:
    hf_split = _normalize_variant(obj.get("hf_split"))
    if hf_split is None:
        raise ValueError(f"Missing hf_split at line {line_no} in {input_jsonl}")

    if "problem_index" not in obj:
        raise ValueError(f"Missing problem_index at line {line_no} in {input_jsonl}")
    try:
        problem_index = int(obj["problem_index"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid problem_index at line {line_no} in {input_jsonl}: {obj['problem_index']!r}") from exc

    benchmark = str(obj.get("benchmark", "")).strip().lower()
    variant = _normalize_variant(obj.get("gpqa_variant")) or _normalize_variant(obj.get("aime_variant"))
    if variant is None and benchmark in {"gpqa", "aime"}:
        variant = _normalize_variant(obj.get("subject"))
        if variant is None:
            raise ValueError(
                f"Missing subject/gpqa_variant/aime_variant for benchmark={benchmark!r} "
                f"at line {line_no} in {input_jsonl}"
            )

    return hf_split, variant, problem_index


def _shard_dataset(
    *,
    input_jsonl: Path,
    shard_paths: list[Path],
    max_rows: int,
    valid_problem_keys: set[tuple[str, str | None, int]],
) -> dict[str, Any]:
    writers = [p.open("w", encoding="utf-8") for p in shard_paths]
    per_worker_rows = [0 for _ in shard_paths]
    rows_seen_before_filter = 0
    rows_seen_after_filter = 0
    rows_filtered_by_valid_split = 0
    try:
        with input_jsonl.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                if max_rows > 0 and rows_seen_before_filter >= max_rows:
                    break
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_no} in {input_jsonl}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object at line {line_no} in {input_jsonl}")

                rows_seen_before_filter += 1
                problem_key = _problem_key_from_row(obj=obj, line_no=line_no, input_jsonl=input_jsonl)
                if problem_key in valid_problem_keys:
                    rows_filtered_by_valid_split += 1
                    continue

                row_index = rows_seen_before_filter - 1
                worker_idx = row_index % len(shard_paths)
                wrapped = {ROW_INDEX_KEY: row_index, ROW_PAYLOAD_KEY: obj}
                writers[worker_idx].write(json.dumps(wrapped) + "\n")
                per_worker_rows[worker_idx] += 1
                rows_seen_after_filter += 1
    finally:
        for w in writers:
            w.flush()
            w.close()

    return {
        "rows_seen": int(rows_seen_after_filter),
        "rows_seen_before_filter": int(rows_seen_before_filter),
        "rows_seen_after_filter": int(rows_seen_after_filter),
        "rows_filtered_by_valid_split": int(rows_filtered_by_valid_split),
        "per_worker_rows": [int(x) for x in per_worker_rows],
    }


def _build_work_item(
    obj: dict[str, Any], seed: int, s: int, row_index: int, vocab_size: int | None = None
) -> RowWorkItem | None:
    prompt_text = str(obj.get("prompt_text", ""))
    if not prompt_text:
        raise ValueError(f"Missing prompt_text at row_index={row_index}.")
    gen_ids = _extract_gen_ids(obj, row_index=row_index, vocab_size=vocab_size)
    sampled_positions = _sample_positions(len(gen_ids), s=s, seed=seed, row_index=row_index)
    if not sampled_positions:
        return None
    reward = _parse_reward(obj, row_index=row_index)
    return RowWorkItem(
        row_index=row_index,
        prompt_text=prompt_text,
        gen_ids=gen_ids,
        sampled_positions=sampled_positions,
        reward=reward,
    )


def _score_batch(
    *,
    items: list[RowWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    vocab_size: int,
    iwre_sum: np.ndarray,
    sampled_token_seen: np.ndarray,
) -> tuple[int, int, int]:
    """Score a worker batch and update running accumulators.

    Returns:
      used_positions, clamped_positions, positive_reward_positions
    """
    prompts = [it.prompt_text for it in items]
    prompt_batch = tokenizer(
        prompts,
        add_special_tokens=False,
        return_attention_mask=False,
        padding=False,
    )["input_ids"]

    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for prompt_ids, item in zip(prompt_batch, items):
        if not prompt_ids:
            raise ValueError(f"Empty prompt tokenization at row_index={item.row_index}")
        full_ids = [int(x) for x in prompt_ids] + [int(x) for x in item.gen_ids]
        seqs.append(full_ids)
        prompt_lens.append(len(prompt_ids))

    max_len = max(len(seq) for seq in seqs)
    batch_size = len(seqs)
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, seq in enumerate(seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :L] = 1

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    if hasattr(model, "forward_logits_batch"):
        logits = model.forward_logits_batch(input_ids=input_ids, attention_mask=attention_mask)
    else:
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)

    used_positions = 0
    clamped_positions = 0
    positive_reward_positions = 0

    for i, item in enumerate(items):
        prompt_len = prompt_lens[i]
        reward = float(item.reward)
        for pos0 in item.sampled_positions:
            predictor_pos = prompt_len + pos0 - 1
            if predictor_pos < 0:
                raise ValueError(
                    f"Invalid predictor position at row_index={item.row_index}, sampled_pos={pos0}"
                )
            tok_id = int(item.gen_ids[pos0])
            if tok_id < 0 or tok_id >= vocab_size:
                raise ValueError(f"Token id out of range at row_index={item.row_index}: {tok_id}")
            token_logp = float(log_probs[i, predictor_pos, tok_id].item())
            p0 = math.exp(token_logp)
            if p0 < EPS:
                p0 = EPS
                clamped_positions += 1
            iwre_sum[tok_id] += reward / p0
            sampled_token_seen[tok_id] = True
            used_positions += 1
            if reward > 0.0:
                positive_reward_positions += 1
    return used_positions, clamped_positions, positive_reward_positions


def _worker_main(
    *,
    worker_index: int,
    shard_path: str,
    device: str,
    model_name: str,
    trust_remote_code: bool,
    batch_size: int,
    sampled_positions: int,
    seed: int,
    dtype_name: str,
    model_backend: str,
    expected_rows: int,
    progress_log_every: int,
    result_queue,
) -> None:
    try:
        torch_dtype = _torch_dtype_from_name(dtype_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        pad_token_id = int(tokenizer.pad_token_id)
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            device_map=device,
            backend=model_backend,
            tokenizer=tokenizer,
        )
        model.eval()
        runtime_vocab_size = infer_vocab_size_from_model(model)

        iwre_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        sampled_token_seen = np.zeros(runtime_vocab_size, dtype=np.bool_)
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions = 0
        clamped_positions = 0
        positive_reward_positions = 0
        worker_started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0

        pending: list[RowWorkItem] = []
        with open(shard_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    wrapped = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid shard JSON at line {line_no} ({shard_path})") from exc
                row_index = int(wrapped[ROW_INDEX_KEY])
                payload = wrapped[ROW_PAYLOAD_KEY]
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected object payload at row_index={row_index}")

                item = _build_work_item(
                    payload,
                    seed=seed,
                    s=sampled_positions,
                    row_index=row_index,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - worker_started, 1e-9)
                    pct = (
                        100.0 * float(rows_processed) / float(expected_rows)
                        if expected_rows > 0
                        else float("nan")
                    )
                    log.info(
                        "[worker %d] progress: rows=%d/%d (%.1f%%), used_positions=%d, elapsed=%.1fs, rows_per_sec=%.1f",
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        used_positions,
                        elapsed,
                        rows_processed / elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue
                pending.append(item)
                if len(pending) >= batch_size:
                    u, c, p = _score_batch(
                        items=pending,
                        tokenizer=tokenizer,
                        model=model,
                        pad_token_id=pad_token_id,
                        device=device,
                        vocab_size=runtime_vocab_size,
                        iwre_sum=iwre_sum,
                        sampled_token_seen=sampled_token_seen,
                    )
                    used_positions += u
                    clamped_positions += c
                    positive_reward_positions += p
                    pending.clear()

        if pending:
            u, c, p = _score_batch(
                items=pending,
                tokenizer=tokenizer,
                model=model,
                pad_token_id=pad_token_id,
                device=device,
                vocab_size=runtime_vocab_size,
                iwre_sum=iwre_sum,
                sampled_token_seen=sampled_token_seen,
            )
            used_positions += u
            clamped_positions += c
            positive_reward_positions += p

        elapsed_total = max(time.time() - worker_started, 1e-9)
        log.info(
            "[worker %d] done: rows=%d/%d, used_positions=%d, clamped=%d, elapsed=%.1fs",
            worker_index,
            rows_processed,
            expected_rows,
            used_positions,
            clamped_positions,
            elapsed_total,
        )

        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "iwre_sum": iwre_sum,
                "sampled_token_seen": sampled_token_seen,
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "used_positions": int(used_positions),
                "clamped_positions": int(clamped_positions),
                "positive_reward_positions": int(positive_reward_positions),
                "device": device,
                "vocab_size": int(runtime_vocab_size),
            }
        )
    except Exception as exc:  # pragma: no cover - exercised in integration
        result_queue.put(
            {
                "status": "error",
                "worker_index": int(worker_index),
                "error": repr(exc),
            }
        )


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def main() -> None:
    started = time.time()
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}
    if cfg:
        validate_runtime_config(cfg)

    resolved = _resolve_run_args(args, cfg)
    input_jsonl = Path(resolved["input_jsonl"])
    split_yaml_path = str(resolved["split_yaml_path"])
    output_pt = Path(resolved["output_pt"])
    metadata_path = _output_metadata_path(output_pt)
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {input_jsonl}")

    devices = list(resolved["devices"])
    if len(devices) > 1 and not all(d.startswith("cuda:") for d in devices):
        raise ValueError(f"Multi-device mode requires CUDA devices, got: {devices}")

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    valid_problem_keys = _load_valid_problem_keys(split_yaml_path)
    log.info(
        "Mandatory valid exclusion active: split_yaml=%s valid_problem_keys=%d",
        split_yaml_path,
        len(valid_problem_keys),
    )

    with tempfile.TemporaryDirectory(prefix="iwre_shards_") as td:
        shard_dir = Path(td)
        shard_paths = [shard_dir / f"worker_{i}.jsonl" for i in range(len(devices))]
        shard_meta = _shard_dataset(
            input_jsonl=input_jsonl,
            shard_paths=shard_paths,
            max_rows=int(resolved["max_rows"]),
            valid_problem_keys=valid_problem_keys,
        )
        rows_seen = int(shard_meta["rows_seen"])
        if rows_seen <= 0:
            raise ValueError("No rows remained after mandatory valid-split exclusion.")

        log.info(
            "Sharded %d rows across %d workers: %s",
            rows_seen,
            len(devices),
            shard_meta["per_worker_rows"],
        )
        log.info(
            "Starting IWRE estimation with batch_size=%d, sampled_positions=%d, progress_log_every=%d",
            int(resolved["batch_size"]),
            int(resolved["num_sampled_positions"]),
            int(resolved["progress_log_every"]),
        )

        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        procs: list[mp.Process] = []
        for i, device in enumerate(devices):
            p = ctx.Process(
                target=_worker_main,
                kwargs={
                    "worker_index": i,
                    "shard_path": str(shard_paths[i]),
                    "device": device,
                    "model_name": resolved["model_name"],
                    "trust_remote_code": bool(resolved["trust_remote_code"]),
                    "batch_size": int(resolved["batch_size"]),
                    "sampled_positions": int(resolved["num_sampled_positions"]),
                    "seed": int(resolved["seed"]),
                    "dtype_name": str(resolved["dtype_name"]),
                    "model_backend": str(resolved["model_backend"]),
                    "expected_rows": int(shard_meta["per_worker_rows"][i]),
                    "progress_log_every": int(resolved["progress_log_every"]),
                    "result_queue": result_queue,
                },
            )
            p.start()
            procs.append(p)

        global_iwre_sum: np.ndarray | None = None
        global_sampled_seen: np.ndarray | None = None
        runtime_vocab_size: int | None = None
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions = 0
        clamped_positions = 0
        positive_reward_positions = 0

        for _ in procs:
            msg = result_queue.get()
            if msg.get("status") != "ok":
                raise RuntimeError(f"Worker failed: {msg}")
            worker_vocab_size = int(msg.get("vocab_size", 0))
            if worker_vocab_size <= 0:
                raise RuntimeError(f"Worker returned invalid vocab_size: {msg}")
            if runtime_vocab_size is None:
                runtime_vocab_size = worker_vocab_size
                global_iwre_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
                global_sampled_seen = np.zeros(runtime_vocab_size, dtype=np.bool_)
            elif worker_vocab_size != runtime_vocab_size:
                raise RuntimeError(
                    f"Inconsistent worker vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
                )
            if global_iwre_sum is None or global_sampled_seen is None:
                raise RuntimeError("Internal error: global accumulators were not initialized.")
            global_iwre_sum += msg["iwre_sum"]
            global_sampled_seen |= msg["sampled_token_seen"]
            rows_processed += int(msg["rows_processed"])
            rows_skipped_empty += int(msg["rows_skipped_empty"])
            used_positions += int(msg["used_positions"])
            clamped_positions += int(msg["clamped_positions"])
            positive_reward_positions += int(msg["positive_reward_positions"])

        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()

    if used_positions <= 0:
        raise ValueError("No sampled positions were processed (N=0).")
    if runtime_vocab_size is None or global_iwre_sum is None or global_sampled_seen is None:
        raise RuntimeError("No successful worker outputs were collected.")

    iwre = (global_iwre_sum / float(used_positions)).astype(np.float32)
    if iwre.shape != (runtime_vocab_size,):
        raise RuntimeError(f"IWRE shape mismatch: expected ({runtime_vocab_size},), got {iwre.shape}")
    if not np.isfinite(iwre).all():
        raise RuntimeError("IWRE contains non-finite values.")

    iwre_tensor = torch.from_numpy(iwre)
    torch.save(iwre_tensor, output_pt)

    zero_entries = int(np.count_nonzero(iwre == 0.0))
    metadata = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl_path": str(input_jsonl),
        "split_yaml_path": split_yaml_path,
        "output_pt_path": str(output_pt),
        "model_name_or_path": str(resolved["model_name"]),
        "trust_remote_code": bool(resolved["trust_remote_code"]),
        "devices": list(devices),
        "dtype": str(resolved["dtype_name"]),
        "seed": int(resolved["seed"]),
        "num_sampled_positions_per_trajectory": int(resolved["num_sampled_positions"]),
        "max_rows": int(resolved["max_rows"]),
        "batch_size_per_worker": int(resolved["batch_size"]),
        "progress_log_every_rows": int(resolved["progress_log_every"]),
        "vocab_size": int(runtime_vocab_size),
        "rows_seen": int(rows_seen),
        "rows_seen_before_filter": int(shard_meta["rows_seen_before_filter"]),
        "rows_seen_after_filter": int(shard_meta["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(shard_meta["rows_filtered_by_valid_split"]),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "rows_processed": int(rows_processed),
        "rows_skipped_empty_trajectory": int(rows_skipped_empty),
        "effective_sampled_positions_N": int(used_positions),
        "positive_reward_sampled_positions": int(positive_reward_positions),
        "clamped_probability_count": int(clamped_positions),
        "unique_sampled_token_ids": int(global_sampled_seen.sum()),
        "fraction_vocab_sampled": float(global_sampled_seen.sum() / runtime_vocab_size),
        "num_zero_entries_in_iwre": int(zero_entries),
        "fraction_zero_entries_in_iwre": float(zero_entries / runtime_vocab_size),
        "iwre_min": float(np.min(iwre)),
        "iwre_max": float(np.max(iwre)),
        "iwre_mean": float(np.mean(iwre)),
        "runtime_sec": float(time.time() - started),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved IWRE tensor to %s", output_pt)
    log.info("Saved metadata to %s", metadata_path)


if __name__ == "__main__":
    main()
