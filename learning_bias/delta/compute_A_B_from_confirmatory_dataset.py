#!/usr/bin/env python3
r"""Estimate per-token A(y), B(y) from confirmatory JSONL.

For sampled positions, define:
  N(y) = count of sampled positions where token id equals y.

Then:
  A(y) = (1 / M) * sum 1{tok=y, reward=0} / (p0 + c/sqrt(N(y)))
  B(y) = (1 / M) * sum 1{tok=y, reward=1} / (p0 + c/sqrt(N(y)))

where M is the total number of sampled positions after valid-split exclusion.

Output is a float32 tensor with shape [vocab_size, 2], columns [A, B].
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
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    EPS,
    ROW_INDEX_KEY,
    ROW_PAYLOAD_KEY,
    _extract_gen_ids,
    _parse_reward,
    _load_valid_problem_keys,
    _shard_dataset,
    _torch_dtype_from_name,
)
from config_loader import (  # noqa: E402
    get_designation,
    get_devices,
    get_int,
    get_model_backend,
    get_str,
    load_config,
    require_split_yaml_path,
    validate_runtime_config,
)
from model_load_utils import load_causal_lm  # noqa: E402
from vocab_size_utils import infer_vocab_size_from_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "calculate_A_B_from_confirmatory_dataset"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute A(y), B(y) from confirmatory dataset.")
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Sampled positions per trajectory (s).",
    )
    parser.add_argument(
        "--k-list",
        default=None,
        help="Optional comma-separated k list for shared multi-k compute (e.g. 1,4,8).",
    )
    parser.add_argument("--output-pt", default=None, help="Output .pt path for [A, B] tensor.")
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
        help="Split YAML path used to exclude the valid subset.",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=None,
        help="Constant c in denominator regularization c/sqrt(N(y)).",
    )
    parser.add_argument(
        "--c-list",
        default=None,
        help="Optional comma-separated c list for shared multi-c compute (e.g. 0,0.1,0.2).",
    )
    return parser.parse_args()


@dataclass
class AbWorkItem:
    row_index: int
    prompt_text: str
    gen_ids: list[int]
    sampled_positions: list[int]  # deterministic random order (not sorted)
    reward: float


def _parse_k_list(raw: str) -> list[int]:
    vals: set[int] = set()
    for part in str(raw).split(","):
        token = part.strip()
        if not token:
            continue
        try:
            k = int(token)
        except ValueError as exc:
            raise ValueError(f"Invalid k-list value {token!r} in {raw!r}") from exc
        if k <= 0:
            raise ValueError(f"All k values must be > 0, got {k}")
        vals.add(k)
    if not vals:
        raise ValueError("k-list must contain at least one positive integer.")
    return sorted(vals)


def _parse_c_list(raw: str) -> list[float]:
    vals: set[float] = set()
    for part in str(raw).split(","):
        token = part.strip()
        if not token:
            continue
        try:
            c = float(token)
        except ValueError as exc:
            raise ValueError(f"Invalid c-list value {token!r} in {raw!r}") from exc
        if not math.isfinite(c):
            raise ValueError(f"All c values must be finite, got {c!r}")
        if c < 0:
            raise ValueError(f"All c values must be >= 0, got {c}")
        vals.add(float(c))
    if not vals:
        raise ValueError("c-list must contain at least one non-negative float.")
    return sorted(vals)


def _sample_positions_ordered(num_tokens: int, *, s: int, seed: int, row_index: int) -> list[int]:
    if num_tokens <= 0:
        return []
    take = min(s, num_tokens)
    row_seed = (int(seed) * 1_000_003 + int(row_index) * 97_409) & 0xFFFFFFFF
    rng = random.Random(row_seed)
    # Keep deterministic random order so prefixes [0:k] define nested subsets.
    if take == num_tokens:
        # Important for multi-k sharing: when k < num_tokens <= max_k, sampled[:k]
        # must remain an unbiased random subset instead of a positional prefix.
        return [int(x) for x in rng.sample(range(num_tokens), num_tokens)]
    return [int(x) for x in rng.sample(range(num_tokens), take)]


def _build_ab_work_item(
    obj: dict[str, Any], *, seed: int, s: int, row_index: int, vocab_size: int | None = None
) -> AbWorkItem | None:
    prompt_text = str(obj.get("prompt_text", ""))
    if not prompt_text:
        raise ValueError(f"Missing prompt_text at row_index={row_index}.")
    gen_ids = _extract_gen_ids(obj, row_index=row_index, vocab_size=vocab_size)
    sampled_positions = _sample_positions_ordered(len(gen_ids), s=s, seed=seed, row_index=row_index)
    if not sampled_positions:
        return None
    reward = _parse_reward(obj, row_index=row_index)
    return AbWorkItem(
        row_index=row_index,
        prompt_text=prompt_text,
        gen_ids=gen_ids,
        sampled_positions=sampled_positions,
        reward=reward,
    )


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "AB_INPUT_JSONL_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "AB_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "AB_OUTPUT_PT_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "AB_NUM_SAMPLED_POSITIONS", 0)
    )
    k_list_raw = str(args.k_list).strip() if args.k_list is not None else ""
    c_list_raw = str(args.c_list).strip() if args.c_list is not None else get_str(cfg, "AB_C_LIST", "").strip()
    model_name = args.model_name or get_str(cfg, "MODEL_NAME_OR_PATH", DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, "AB_SEED", 42)
    batch_size = int(args.batch_size) if args.batch_size is not None else get_int(cfg, "AB_BATCH_SIZE", 8)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "AB_MAX_ROWS", 0)
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, "AB_PROGRESS_LOG_EVERY", 200)
    )
    dtype_name = args.dtype or get_str(cfg, "AB_DTYPE", "float16") or "float16"
    c_value = float(args.c) if args.c is not None else float(get_str(cfg, "AB_C", "0.0") or "0.0")
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, "TRUST_REMOTE_CODE", "y") == "y"
    )
    model_backend = get_model_backend(cfg) if cfg else "transformers"

    cfg_devices_raw = get_str(cfg, "AB_DEVICES", "").strip() if cfg else ""
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(",") if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ["cuda:0"]

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or AB_INPUT_JSONL_PATH in config).")
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or AB_OUTPUT_PT_PATH in config).")
    if sampled_positions <= 0:
        raise ValueError("AB_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0.")
    if batch_size <= 0:
        raise ValueError("AB_BATCH_SIZE / --batch-size must be > 0.")
    if not devices:
        raise ValueError("No devices configured.")
    if max_rows < 0:
        raise ValueError("--max-rows must be >= 0.")
    if progress_log_every < 0:
        raise ValueError("--progress-log-every must be >= 0.")
    k_list = [int(sampled_positions)]
    if k_list_raw:
        k_list = _parse_k_list(k_list_raw)
        sampled_positions = max(k_list)
    c_list = [float(c_value)]
    if c_list_raw:
        c_list = _parse_c_list(c_list_raw)
    else:
        if not math.isfinite(c_value):
            raise ValueError(f"--c/AB_C must be finite, got {c_value!r}")
        if c_value < 0:
            raise ValueError(f"--c/AB_C must be >= 0, got {c_value}")

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "output_pt": str(Path(output_pt).expanduser().resolve()),
        "num_sampled_positions": int(sampled_positions),
        "k_list": [int(k) for k in k_list],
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
        "c": float(c_list[0]),
        "c_list": [float(c) for c in c_list],
    }


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _c_key(c_value: float) -> str:
    return f"c_{format(float(c_value), '.12g')}"


def _worker_count_tokens(
    *,
    worker_index: int,
    shard_path: str,
    sampled_positions: int,
    seed: int,
    expected_rows: int,
    progress_log_every: int,
    model_name: str,
    trust_remote_code: bool,
    result_queue,
) -> None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code, use_fast=True)
        runtime_vocab_size = int(max(len(tokenizer), int(tokenizer.vocab_size or 0)))
        token_counts = np.zeros(runtime_vocab_size, dtype=np.int64)
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions = 0
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0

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

                item = _build_ab_work_item(
                    payload,
                    seed=seed,
                    s=sampled_positions,
                    row_index=row_index,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - started, 1e-9)
                    pct = (100.0 * rows_processed / expected_rows) if expected_rows > 0 else float("nan")
                    log.info(
                        "[pass1 worker %d] progress: rows=%d/%d (%.1f%%), used_positions=%d, elapsed=%.1fs",
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        used_positions,
                        elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue

                for pos0 in item.sampled_positions:
                    tok_id = int(item.gen_ids[pos0])
                    token_counts[tok_id] += 1
                    used_positions += 1

        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[pass1 worker %d] done: rows=%d/%d, used_positions=%d, elapsed=%.1fs",
            worker_index,
            rows_processed,
            expected_rows,
            used_positions,
            elapsed_total,
        )

        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "token_counts": token_counts,
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "used_positions": int(used_positions),
                "vocab_size": int(runtime_vocab_size),
            }
        )
    except Exception as exc:  # pragma: no cover
        result_queue.put(
            {
                "status": "error",
                "worker_index": int(worker_index),
                "error": repr(exc),
            }
        )


def _prepare_log_probs(
    *,
    items: list[Any],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
) -> tuple[torch.Tensor, list[int]]:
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
    return log_probs, prompt_lens


def _score_batch_ab(
    *,
    items: list[Any],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    denom_add: np.ndarray,
    a_sum: np.ndarray,
    b_sum: np.ndarray,
) -> tuple[int, int, int]:
    """Score a batch and update A/B numerators.

    Returns: used_positions, clamped_probability_count, invalid_denom_count
    """
    log_probs, prompt_lens = _prepare_log_probs(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
    )

    used_positions = 0
    clamped_positions = 0
    invalid_denom_count = 0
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
            token_logp = float(log_probs[i, predictor_pos, tok_id].item())
            p0 = math.exp(token_logp)
            if p0 < EPS:
                p0 = EPS
                clamped_positions += 1

            denom = p0 + float(denom_add[tok_id])
            if denom <= 0.0:
                invalid_denom_count += 1
                continue

            contrib = 1.0 / denom
            if reward > 0.0:
                b_sum[tok_id] += contrib
            else:
                a_sum[tok_id] += contrib
            used_positions += 1

    return used_positions, clamped_positions, invalid_denom_count


def _worker_score_ab(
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
    denom_add: np.ndarray,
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
        if int(denom_add.shape[0]) != runtime_vocab_size:
            aligned = np.zeros((runtime_vocab_size,), dtype=np.float64)
            copy_n = min(runtime_vocab_size, int(denom_add.shape[0]))
            if copy_n > 0:
                aligned[:copy_n] = denom_add[:copy_n]
            denom_add = aligned

        a_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        b_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions = 0
        clamped_positions = 0
        invalid_denom_count = 0
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0

        pending: list[Any] = []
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

                item = _build_ab_work_item(
                    payload,
                    seed=seed,
                    s=sampled_positions,
                    row_index=row_index,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - started, 1e-9)
                    pct = (100.0 * rows_processed / expected_rows) if expected_rows > 0 else float("nan")
                    log.info(
                        "[pass2 worker %d] progress: rows=%d/%d (%.1f%%), used_positions=%d, elapsed=%.1fs",
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        used_positions,
                        elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue
                pending.append(item)
                if len(pending) >= batch_size:
                    u, c, bad = _score_batch_ab(
                        items=pending,
                        tokenizer=tokenizer,
                        model=model,
                        pad_token_id=pad_token_id,
                        device=device,
                        denom_add=denom_add,
                        a_sum=a_sum,
                        b_sum=b_sum,
                    )
                    used_positions += u
                    clamped_positions += c
                    invalid_denom_count += bad
                    pending.clear()

        if pending:
            u, c, bad = _score_batch_ab(
                items=pending,
                tokenizer=tokenizer,
                model=model,
                pad_token_id=pad_token_id,
                device=device,
                denom_add=denom_add,
                a_sum=a_sum,
                b_sum=b_sum,
            )
            used_positions += u
            clamped_positions += c
            invalid_denom_count += bad

        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[pass2 worker %d] done: rows=%d/%d, used_positions=%d, clamped=%d, elapsed=%.1fs",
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
                "a_sum": a_sum,
                "b_sum": b_sum,
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "used_positions": int(used_positions),
                "clamped_positions": int(clamped_positions),
                "invalid_denom_count": int(invalid_denom_count),
                "vocab_size": int(runtime_vocab_size),
            }
        )
    except Exception as exc:  # pragma: no cover
        result_queue.put(
            {
                "status": "error",
                "worker_index": int(worker_index),
                "error": repr(exc),
            }
        )


def _run_pass1_counts(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []
    for i, _device in enumerate(devices):
        p = ctx.Process(
            target=_worker_count_tokens,
            kwargs={
                "worker_index": i,
                "shard_path": str(shard_paths[i]),
                "sampled_positions": int(resolved["num_sampled_positions"]),
                "seed": int(resolved["seed"]),
                "expected_rows": int(per_worker_rows[i]),
                "progress_log_every": int(resolved["progress_log_every"]),
                "model_name": str(resolved["model_name"]),
                "trust_remote_code": bool(resolved["trust_remote_code"]),
                "result_queue": result_queue,
            },
        )
        p.start()
        procs.append(p)

    token_counts: np.ndarray | None = None
    runtime_vocab_size: int | None = None
    rows_processed = 0
    rows_skipped_empty = 0
    used_positions = 0
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get("status") != "ok":
            raise RuntimeError(f"Pass1 worker failed: {msg}")
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"Pass1 worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
            token_counts = np.zeros(runtime_vocab_size, dtype=np.int64)
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent pass1 worker vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        if token_counts is None:
            raise RuntimeError("Internal error: pass1 token_counts not initialized.")
        token_counts += msg["token_counts"]
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        used_positions += int(msg["used_positions"])
        log.info(
            "Pass1 aggregation: completed_workers=%d/%d rows=%d used_positions=%d",
            int(i + 1),
            int(len(procs)),
            rows_processed,
            used_positions,
        )

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    return {
        "token_counts": token_counts if token_counts is not None else np.zeros((0,), dtype=np.int64),
        "rows_processed": int(rows_processed),
        "rows_skipped_empty": int(rows_skipped_empty),
        "used_positions": int(used_positions),
        "vocab_size": int(runtime_vocab_size or 0),
    }


def _run_pass2_scores(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
    denom_add: np.ndarray,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []
    for i, device in enumerate(devices):
        p = ctx.Process(
            target=_worker_score_ab,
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
                "expected_rows": int(per_worker_rows[i]),
                "progress_log_every": int(resolved["progress_log_every"]),
                "denom_add": denom_add,
                "result_queue": result_queue,
            },
        )
        p.start()
        procs.append(p)

    a_sum: np.ndarray | None = None
    b_sum: np.ndarray | None = None
    runtime_vocab_size: int | None = None
    rows_processed = 0
    rows_skipped_empty = 0
    used_positions = 0
    clamped_positions = 0
    invalid_denom_count = 0
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get("status") != "ok":
            raise RuntimeError(f"Pass2 worker failed: {msg}")
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"Pass2 worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
            a_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
            b_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent pass2 worker vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        if a_sum is None or b_sum is None:
            raise RuntimeError("Internal error: pass2 accumulators not initialized.")
        a_sum += msg["a_sum"]
        b_sum += msg["b_sum"]
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        used_positions += int(msg["used_positions"])
        clamped_positions += int(msg["clamped_positions"])
        invalid_denom_count += int(msg["invalid_denom_count"])
        log.info(
            "Pass2 aggregation: completed_workers=%d/%d rows=%d used_positions=%d clamped=%d",
            int(i + 1),
            int(len(procs)),
            rows_processed,
            used_positions,
            clamped_positions,
        )

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    return {
        "a_sum": a_sum if a_sum is not None else np.zeros((0,), dtype=np.float64),
        "b_sum": b_sum if b_sum is not None else np.zeros((0,), dtype=np.float64),
        "rows_processed": int(rows_processed),
        "rows_skipped_empty": int(rows_skipped_empty),
        "used_positions": int(used_positions),
        "clamped_positions": int(clamped_positions),
        "invalid_denom_count": int(invalid_denom_count),
        "vocab_size": int(runtime_vocab_size or 0),
    }


def _counts_to_denom_add(token_counts: np.ndarray, c_value: float) -> np.ndarray:
    denom_add = np.zeros(token_counts.shape, dtype=np.float64)
    if c_value == 0.0:
        return denom_add
    mask = token_counts > 0
    denom_add[mask] = c_value / np.sqrt(token_counts[mask].astype(np.float64))
    return denom_add


def _worker_count_tokens_multi(
    *,
    worker_index: int,
    shard_path: str,
    max_k: int,
    k_list: list[int],
    seed: int,
    expected_rows: int,
    progress_log_every: int,
    model_name: str,
    trust_remote_code: bool,
    result_queue,
) -> None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code, use_fast=True)
        runtime_vocab_size = int(max(len(tokenizer), int(tokenizer.vocab_size or 0)))
        counts_per_k = [np.zeros(runtime_vocab_size, dtype=np.int64) for _ in k_list]
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions_per_k = [0 for _ in k_list]
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0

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

                item = _build_ab_work_item(
                    payload,
                    seed=seed,
                    s=max_k,
                    row_index=row_index,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - started, 1e-9)
                    pct = (100.0 * rows_processed / expected_rows) if expected_rows > 0 else float("nan")
                    log.info(
                        "[pass1 multi-k worker %d] progress: rows=%d/%d (%.1f%%), elapsed=%.1fs",
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue

                sampled = item.sampled_positions
                for k_idx, k in enumerate(k_list):
                    take = min(int(k), len(sampled))
                    if take <= 0:
                        continue
                    used_positions_per_k[k_idx] += take
                    for pos0 in sampled[:take]:
                        tok_id = int(item.gen_ids[pos0])
                        counts_per_k[k_idx][tok_id] += 1

        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[pass1 multi-k worker %d] done: rows=%d/%d, elapsed=%.1fs",
            worker_index,
            rows_processed,
            expected_rows,
            elapsed_total,
        )
        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "counts_per_k": counts_per_k,
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "used_positions_per_k": [int(x) for x in used_positions_per_k],
                "vocab_size": int(runtime_vocab_size),
            }
        )
    except Exception as exc:  # pragma: no cover
        result_queue.put({"status": "error", "worker_index": int(worker_index), "error": repr(exc)})


def _run_pass1_counts_multi(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
    k_list: list[int],
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []
    max_k = int(max(k_list))
    for i, _device in enumerate(devices):
        p = ctx.Process(
            target=_worker_count_tokens_multi,
            kwargs={
                "worker_index": i,
                "shard_path": str(shard_paths[i]),
                "max_k": max_k,
                "k_list": [int(k) for k in k_list],
                "seed": int(resolved["seed"]),
                "expected_rows": int(per_worker_rows[i]),
                "progress_log_every": int(resolved["progress_log_every"]),
                "model_name": str(resolved["model_name"]),
                "trust_remote_code": bool(resolved["trust_remote_code"]),
                "result_queue": result_queue,
            },
        )
        p.start()
        procs.append(p)

    counts_per_k: list[np.ndarray] | None = None
    runtime_vocab_size: int | None = None
    rows_processed = 0
    rows_skipped_empty = 0
    used_positions_per_k = [0 for _ in k_list]
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get("status") != "ok":
            raise RuntimeError(f"Pass1 multi-k worker failed: {msg}")
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"Pass1 multi-k worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
            counts_per_k = [np.zeros(runtime_vocab_size, dtype=np.int64) for _ in k_list]
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent pass1 multi-k vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        if counts_per_k is None:
            raise RuntimeError("Internal error: pass1 multi-k accumulators not initialized.")
        worker_counts = msg["counts_per_k"]
        for k_idx in range(len(k_list)):
            counts_per_k[k_idx] += worker_counts[k_idx]
            used_positions_per_k[k_idx] += int(msg["used_positions_per_k"][k_idx])
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        log.info(
            "Pass1 multi-k aggregation: completed_workers=%d/%d rows=%d",
            int(i + 1),
            int(len(procs)),
            rows_processed,
        )

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    return {
        "counts_per_k": counts_per_k if counts_per_k is not None else [np.zeros((0,), dtype=np.int64) for _ in k_list],
        "rows_processed": int(rows_processed),
        "rows_skipped_empty": int(rows_skipped_empty),
        "used_positions_per_k": [int(x) for x in used_positions_per_k],
        "vocab_size": int(runtime_vocab_size or 0),
    }


def _score_batch_ab_multi(
    *,
    items: list[Any],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    c_list: list[float],
    k_list: list[int],
    denom_add_per_c_per_k: list[list[np.ndarray]],
    a_sum_per_c_per_k: list[list[np.ndarray]],
    b_sum_per_c_per_k: list[list[np.ndarray]],
) -> tuple[list[list[int]], int, int]:
    log_probs, prompt_lens = _prepare_log_probs(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
    )
    used_positions_per_c_per_k = [[0 for _ in k_list] for _ in c_list]
    clamped_positions = 0
    invalid_denom_count = 0
    for i, item in enumerate(items):
        prompt_len = prompt_lens[i]
        reward = float(item.reward)
        sampled = item.sampled_positions
        take_per_k = [min(int(k), len(sampled)) for k in k_list]
        for rank0, pos0 in enumerate(sampled):
            predictor_pos = prompt_len + pos0 - 1
            if predictor_pos < 0:
                raise ValueError(
                    f"Invalid predictor position at row_index={item.row_index}, sampled_pos={pos0}"
                )
            tok_id = int(item.gen_ids[pos0])
            token_logp = float(log_probs[i, predictor_pos, tok_id].item())
            p0 = math.exp(token_logp)
            if p0 < EPS:
                p0 = EPS
                clamped_positions += 1

            for c_idx in range(len(c_list)):
                for k_idx, take in enumerate(take_per_k):
                    if rank0 >= take:
                        continue
                    denom = p0 + float(denom_add_per_c_per_k[c_idx][k_idx][tok_id])
                    if denom <= 0.0:
                        invalid_denom_count += 1
                        continue
                    contrib = 1.0 / denom
                    if reward > 0.0:
                        b_sum_per_c_per_k[c_idx][k_idx][tok_id] += contrib
                    else:
                        a_sum_per_c_per_k[c_idx][k_idx][tok_id] += contrib
                    used_positions_per_c_per_k[c_idx][k_idx] += 1
    return used_positions_per_c_per_k, clamped_positions, invalid_denom_count


def _worker_score_ab_multi(
    *,
    worker_index: int,
    shard_path: str,
    device: str,
    model_name: str,
    trust_remote_code: bool,
    batch_size: int,
    max_k: int,
    c_list: list[float],
    k_list: list[int],
    seed: int,
    dtype_name: str,
    model_backend: str,
    expected_rows: int,
    progress_log_every: int,
    denom_add_per_c_per_k: list[list[np.ndarray]],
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
        for c_idx in range(len(c_list)):
            for k_idx in range(len(k_list)):
                raw = denom_add_per_c_per_k[c_idx][k_idx]
                if int(raw.shape[0]) == runtime_vocab_size:
                    continue
                aligned = np.zeros((runtime_vocab_size,), dtype=np.float64)
                copy_n = min(runtime_vocab_size, int(raw.shape[0]))
                if copy_n > 0:
                    aligned[:copy_n] = raw[:copy_n]
                denom_add_per_c_per_k[c_idx][k_idx] = aligned

        a_sum_per_c_per_k = [
            [np.zeros(runtime_vocab_size, dtype=np.float64) for _ in k_list] for _ in c_list
        ]
        b_sum_per_c_per_k = [
            [np.zeros(runtime_vocab_size, dtype=np.float64) for _ in k_list] for _ in c_list
        ]
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions_per_c_per_k = [[0 for _ in k_list] for _ in c_list]
        clamped_positions = 0
        invalid_denom_count = 0
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0

        pending: list[Any] = []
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

                item = _build_ab_work_item(
                    payload,
                    seed=seed,
                    s=max_k,
                    row_index=row_index,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - started, 1e-9)
                    pct = (100.0 * rows_processed / expected_rows) if expected_rows > 0 else float("nan")
                    log.info(
                        "[pass2 multi-k worker %d] progress: rows=%d/%d (%.1f%%), elapsed=%.1fs",
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue
                pending.append(item)
                if len(pending) >= batch_size:
                    used, c, bad = _score_batch_ab_multi(
                        items=pending,
                        tokenizer=tokenizer,
                        model=model,
                        pad_token_id=pad_token_id,
                        device=device,
                        c_list=c_list,
                        k_list=k_list,
                        denom_add_per_c_per_k=denom_add_per_c_per_k,
                        a_sum_per_c_per_k=a_sum_per_c_per_k,
                        b_sum_per_c_per_k=b_sum_per_c_per_k,
                    )
                    for c_idx in range(len(c_list)):
                        for k_idx in range(len(k_list)):
                            used_positions_per_c_per_k[c_idx][k_idx] += int(used[c_idx][k_idx])
                    clamped_positions += c
                    invalid_denom_count += bad
                    pending.clear()

        if pending:
            used, c, bad = _score_batch_ab_multi(
                items=pending,
                tokenizer=tokenizer,
                model=model,
                pad_token_id=pad_token_id,
                device=device,
                c_list=c_list,
                k_list=k_list,
                denom_add_per_c_per_k=denom_add_per_c_per_k,
                a_sum_per_c_per_k=a_sum_per_c_per_k,
                b_sum_per_c_per_k=b_sum_per_c_per_k,
            )
            for c_idx in range(len(c_list)):
                for k_idx in range(len(k_list)):
                    used_positions_per_c_per_k[c_idx][k_idx] += int(used[c_idx][k_idx])
            clamped_positions += c
            invalid_denom_count += bad

        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[pass2 multi-k worker %d] done: rows=%d/%d, clamped=%d, elapsed=%.1fs",
            worker_index,
            rows_processed,
            expected_rows,
            clamped_positions,
            elapsed_total,
        )
        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "a_sum_per_c_per_k": a_sum_per_c_per_k,
                "b_sum_per_c_per_k": b_sum_per_c_per_k,
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "used_positions_per_c_per_k": [
                    [int(x) for x in used_positions_per_k] for used_positions_per_k in used_positions_per_c_per_k
                ],
                "clamped_positions": int(clamped_positions),
                "invalid_denom_count": int(invalid_denom_count),
                "vocab_size": int(runtime_vocab_size),
            }
        )
    except Exception as exc:  # pragma: no cover
        result_queue.put({"status": "error", "worker_index": int(worker_index), "error": repr(exc)})


def _run_pass2_scores_multi(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
    c_list: list[float],
    k_list: list[int],
    denom_add_per_c_per_k: list[list[np.ndarray]],
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []
    max_k = int(max(k_list))
    for i, device in enumerate(devices):
        p = ctx.Process(
            target=_worker_score_ab_multi,
            kwargs={
                "worker_index": i,
                "shard_path": str(shard_paths[i]),
                "device": device,
                "model_name": resolved["model_name"],
                "trust_remote_code": bool(resolved["trust_remote_code"]),
                "batch_size": int(resolved["batch_size"]),
                "max_k": max_k,
                "c_list": [float(c) for c in c_list],
                "k_list": [int(k) for k in k_list],
                "seed": int(resolved["seed"]),
                "dtype_name": str(resolved["dtype_name"]),
                "model_backend": str(resolved["model_backend"]),
                "expected_rows": int(per_worker_rows[i]),
                "progress_log_every": int(resolved["progress_log_every"]),
                "denom_add_per_c_per_k": denom_add_per_c_per_k,
                "result_queue": result_queue,
            },
        )
        p.start()
        procs.append(p)

    a_sum_per_c_per_k: list[list[np.ndarray]] | None = None
    b_sum_per_c_per_k: list[list[np.ndarray]] | None = None
    runtime_vocab_size: int | None = None
    rows_processed = 0
    rows_skipped_empty = 0
    used_positions_per_c_per_k = [[0 for _ in k_list] for _ in c_list]
    clamped_positions = 0
    invalid_denom_count = 0
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get("status") != "ok":
            raise RuntimeError(f"Pass2 multi-k worker failed: {msg}")
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"Pass2 multi-k worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
            a_sum_per_c_per_k = [
                [np.zeros(runtime_vocab_size, dtype=np.float64) for _ in k_list] for _ in c_list
            ]
            b_sum_per_c_per_k = [
                [np.zeros(runtime_vocab_size, dtype=np.float64) for _ in k_list] for _ in c_list
            ]
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent pass2 multi-k vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        if a_sum_per_c_per_k is None or b_sum_per_c_per_k is None:
            raise RuntimeError("Internal error: pass2 multi-k accumulators not initialized.")
        for c_idx in range(len(c_list)):
            for k_idx in range(len(k_list)):
                a_sum_per_c_per_k[c_idx][k_idx] += msg["a_sum_per_c_per_k"][c_idx][k_idx]
                b_sum_per_c_per_k[c_idx][k_idx] += msg["b_sum_per_c_per_k"][c_idx][k_idx]
                used_positions_per_c_per_k[c_idx][k_idx] += int(msg["used_positions_per_c_per_k"][c_idx][k_idx])
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        clamped_positions += int(msg["clamped_positions"])
        invalid_denom_count += int(msg["invalid_denom_count"])
        log.info(
            "Pass2 multi-k aggregation: completed_workers=%d/%d rows=%d clamped=%d",
            int(i + 1),
            int(len(procs)),
            rows_processed,
            clamped_positions,
        )

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    return {
        "a_sum_per_c_per_k": a_sum_per_c_per_k
        if a_sum_per_c_per_k is not None
        else [[np.zeros((0,), dtype=np.float64) for _ in k_list] for _ in c_list],
        "b_sum_per_c_per_k": b_sum_per_c_per_k
        if b_sum_per_c_per_k is not None
        else [[np.zeros((0,), dtype=np.float64) for _ in k_list] for _ in c_list],
        "rows_processed": int(rows_processed),
        "rows_skipped_empty": int(rows_skipped_empty),
        "used_positions_per_c_per_k": [
            [int(x) for x in used_positions_per_k] for used_positions_per_k in used_positions_per_c_per_k
        ],
        "clamped_positions": int(clamped_positions),
        "invalid_denom_count": int(invalid_denom_count),
        "vocab_size": int(runtime_vocab_size or 0),
    }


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

    with tempfile.TemporaryDirectory(prefix="ab_shards_") as td:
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

        k_list = [int(k) for k in resolved["k_list"]]
        c_list = [float(c) for c in resolved["c_list"]]
        per_worker_rows = [int(x) for x in shard_meta["per_worker_rows"]]
        final_vocab_size = 0
        if len(k_list) == 1 and len(c_list) == 1:
            log.info("Pass1: counting N(y) over sampled positions.")
            pass1 = _run_pass1_counts(
                shard_paths=shard_paths,
                resolved=resolved,
                devices=devices,
                per_worker_rows=per_worker_rows,
            )
            token_counts = pass1["token_counts"]
            used_positions_pass1 = int(pass1["used_positions"])
            if used_positions_pass1 <= 0:
                raise ValueError("No sampled positions were processed (M=0).")
            log.info(
                "Pass1 complete: rows=%d used_positions=%d unique_tokens=%d",
                int(pass1["rows_processed"]),
                used_positions_pass1,
                int(np.count_nonzero(token_counts > 0)),
            )

            denom_add = _counts_to_denom_add(token_counts, float(resolved["c"]))
            log.info("Pass2: scoring A/B with denominator regularization c=%s", resolved["c"])
            pass2 = _run_pass2_scores(
                shard_paths=shard_paths,
                resolved=resolved,
                devices=devices,
                per_worker_rows=per_worker_rows,
                denom_add=denom_add,
            )
            log.info(
                "Pass2 complete: rows=%d used_positions=%d clamped=%d",
                int(pass2["rows_processed"]),
                int(pass2["used_positions"]),
                int(pass2["clamped_positions"]),
            )
            if int(pass2["invalid_denom_count"]) > 0:
                raise ValueError(
                    f"Encountered non-positive denominator in {int(pass2['invalid_denom_count'])} sampled positions."
                )
            if int(pass2["used_positions"]) != used_positions_pass1:
                raise RuntimeError(
                    "Pass mismatch: used_positions in pass2 differs from pass1 "
                    f"({pass2['used_positions']} vs {used_positions_pass1})."
                )

            norm = float(used_positions_pass1)
            a = (pass2["a_sum"] / norm).astype(np.float32)
            b = (pass2["b_sum"] / norm).astype(np.float32)
            ab = np.stack([a, b], axis=1)
            runtime_vocab_size = int(pass2.get("vocab_size", 0))
            if runtime_vocab_size <= 0:
                raise RuntimeError("Invalid runtime vocab size reported by pass2.")
            final_vocab_size = runtime_vocab_size
            if ab.shape != (runtime_vocab_size, 2):
                raise RuntimeError(f"A/B shape mismatch: expected ({runtime_vocab_size}, 2), got {ab.shape}")
            if not np.isfinite(ab).all():
                raise RuntimeError("A/B tensor contains non-finite values.")
            output_obj: torch.Tensor | dict[str, torch.Tensor] = torch.from_numpy(ab)
            multi_stats = {
                "k_list": k_list,
                "used_positions_per_k": [int(used_positions_pass1)],
                "unique_tokens_per_k": [int(np.count_nonzero(token_counts > 0))],
                "c_list": c_list,
            }
        else:
            log.info("Pass1 (multi-k): counting N_k(y) for k_list=%s", k_list)
            pass1m = _run_pass1_counts_multi(
                shard_paths=shard_paths,
                resolved=resolved,
                devices=devices,
                per_worker_rows=per_worker_rows,
                k_list=k_list,
            )
            counts_per_k = pass1m["counts_per_k"]
            used_positions_per_k_pass1 = [int(x) for x in pass1m["used_positions_per_k"]]
            for k_idx, k in enumerate(k_list):
                if used_positions_per_k_pass1[k_idx] <= 0:
                    raise ValueError(f"No sampled positions were processed for k={k} (M_k=0).")
            log.info(
                "Pass1 (multi-k) complete: rows=%d used_positions_per_k=%s",
                int(pass1m["rows_processed"]),
                used_positions_per_k_pass1,
            )

            denom_add_per_c_per_k = [
                [_counts_to_denom_add(counts_per_k[k_idx], float(c_value)) for k_idx in range(len(k_list))]
                for c_value in c_list
            ]
            log.info(
                "Pass2 (multi-k, multi-c): scoring A_k/B_k for c_list=%s",
                c_list,
            )
            pass2m = _run_pass2_scores_multi(
                shard_paths=shard_paths,
                resolved=resolved,
                devices=devices,
                per_worker_rows=per_worker_rows,
                c_list=c_list,
                k_list=k_list,
                denom_add_per_c_per_k=denom_add_per_c_per_k,
            )
            if int(pass2m["invalid_denom_count"]) > 0:
                raise ValueError(
                    f"Encountered non-positive denominator in {int(pass2m['invalid_denom_count'])} sampled positions."
                )
            used_positions_per_c_per_k_pass2 = [
                [int(x) for x in used_positions_per_k] for used_positions_per_k in pass2m["used_positions_per_c_per_k"]
            ]
            for c_idx, c_value in enumerate(c_list):
                if used_positions_per_c_per_k_pass2[c_idx] != used_positions_per_k_pass1:
                    raise RuntimeError(
                        "Pass mismatch in multi-k mode: used_positions_per_k differs "
                        f"for c={c_value} ({used_positions_per_c_per_k_pass2[c_idx]} vs {used_positions_per_k_pass1})."
                    )
            log.info(
                "Pass2 (multi-k, multi-c) complete: rows=%d clamped=%d",
                int(pass2m["rows_processed"]),
                int(pass2m["clamped_positions"]),
            )
            if len(c_list) == 1:
                used_positions_per_k_pass2 = used_positions_per_c_per_k_pass2[0]
            out_dict: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {}
            for c_idx, c_value in enumerate(c_list):
                per_k_dict: dict[str, torch.Tensor] = {}
                for k_idx, k in enumerate(k_list):
                    norm = float(used_positions_per_c_per_k_pass2[c_idx][k_idx])
                    a_k = (pass2m["a_sum_per_c_per_k"][c_idx][k_idx] / norm).astype(np.float32)
                    b_k = (pass2m["b_sum_per_c_per_k"][c_idx][k_idx] / norm).astype(np.float32)
                    ab_k = np.stack([a_k, b_k], axis=1)
                    runtime_vocab_size = int(pass2m.get("vocab_size", 0))
                    if runtime_vocab_size <= 0:
                        raise RuntimeError("Invalid runtime vocab size reported by pass2 multi-k.")
                    final_vocab_size = runtime_vocab_size
                    if ab_k.shape != (runtime_vocab_size, 2):
                        raise RuntimeError(
                            f"A/B shape mismatch for c={c_value}, k={k}: expected ({runtime_vocab_size}, 2), got {ab_k.shape}"
                        )
                    if not np.isfinite(ab_k).all():
                        raise RuntimeError(f"A/B tensor contains non-finite values for c={c_value}, k={k}.")
                    per_k_dict[f"k_{k}"] = torch.from_numpy(ab_k)
                out_dict[_c_key(c_value)] = per_k_dict

            if len(c_list) == 1:
                output_obj = out_dict[_c_key(c_list[0])]
            else:
                output_obj = out_dict
            multi_stats = {
                "k_list": k_list,
                "c_list": c_list,
                "used_positions_per_k": used_positions_per_k_pass1,
                "used_positions_per_c_per_k": used_positions_per_c_per_k_pass2,
                "unique_tokens_per_k": [int(np.count_nonzero(counts_per_k[i] > 0)) for i in range(len(k_list))],
            }

    if final_vocab_size <= 0:
        raise RuntimeError(f"Invalid final vocab size: {final_vocab_size}")
    torch.save(output_obj, output_pt)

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
        "c": float(resolved["c"]),
        "c_list": [float(c) for c in multi_stats["c_list"]],
        "num_sampled_positions_per_trajectory": int(resolved["num_sampled_positions"]),
        "k_list": [int(k) for k in multi_stats["k_list"]],
        "max_rows": int(resolved["max_rows"]),
        "batch_size_per_worker": int(resolved["batch_size"]),
        "progress_log_every_rows": int(resolved["progress_log_every"]),
        "vocab_size": int(final_vocab_size),
        "rows_seen": int(rows_seen),
        "rows_seen_before_filter": int(shard_meta["rows_seen_before_filter"]),
        "rows_seen_after_filter": int(shard_meta["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(shard_meta["rows_filtered_by_valid_split"]),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "effective_sampled_positions_per_k": [int(x) for x in multi_stats["used_positions_per_k"]],
        "unique_sampled_token_ids_per_k": [int(x) for x in multi_stats["unique_tokens_per_k"]],
        "runtime_sec": float(time.time() - started),
    }
    if "used_positions_per_c_per_k" in multi_stats:
        metadata["effective_sampled_positions_per_c_per_k"] = [
            [int(x) for x in row] for row in multi_stats["used_positions_per_c_per_k"]
        ]
    if isinstance(output_obj, torch.Tensor):
        out_arr = output_obj.numpy()
        metadata["a_min"] = float(np.min(out_arr[:, 0]))
        metadata["a_max"] = float(np.max(out_arr[:, 0]))
        metadata["a_mean"] = float(np.mean(out_arr[:, 0]))
        metadata["b_min"] = float(np.min(out_arr[:, 1]))
        metadata["b_max"] = float(np.max(out_arr[:, 1]))
        metadata["b_mean"] = float(np.mean(out_arr[:, 1]))
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved A/B tensor to %s", output_pt)
    log.info("Saved metadata to %s", metadata_path)


if __name__ == "__main__":
    main()
