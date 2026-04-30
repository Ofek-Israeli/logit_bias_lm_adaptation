#!/usr/bin/env python3
"""Extend confirmatory dataset continuations to a larger max token budget.

This module reads an existing build_confirmatory_dataset run directory, reuses
its configuration artifacts, and extends each row's generated continuation up to
a target generated-token cap (default: 5120).
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import multiprocessing as mp
import os
import random
import shutil
import signal
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, GenerationConfig

from config_loader import write_split_yaml_snapshot
from hendrycks_stop import build_hendrycks_generate_kwargs
from model_load_utils import load_causal_lm
from minerva_prompt import get_stop_strings_for_prompt
from response_format import extract_explanation_only, extract_final_answer_letter
from reward import compute_correctness

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SCORER_TIMEOUT_SEC = 30
ROW_INDEX_KEY = "__row_index__"
ROW_PAYLOAD_KEY = "__row_payload__"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extend confirmatory dataset rows to max generated tokens.",
    )
    parser.add_argument(
        "--source-run-dir",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/outputs/hendrycks_math_confirmatory_ds/q_datasets/build_confirmatory_dataset/math",
        help="Path to source run directory containing outputs.jsonl + metadata/config snapshots.",
    )
    parser.add_argument(
        "--output-run-dir",
        default=None,
        help="Optional output run directory. Defaults to <source>_max<tokens>.",
    )
    parser.add_argument(
        "--max-generated-tokens",
        type=int,
        default=5120,
        help="Target max generated token count per row.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional row cap for partial runs (0 means all rows).",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help='Optional device override, comma-separated (e.g., "cuda:0,...,cuda:7").',
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Optional worker cap. Uses the first N resolved devices (0 means all resolved devices).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional model override (defaults to source metadata model_name).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Rows processed per worker iteration.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed override (defaults to source metadata seed).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional temperature override (defaults to source metadata temperature).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional trust_remote_code override.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default=None,
        help="Optional torch dtype override.",
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return obj


def _parse_cfg(path: Path) -> dict[str, str]:
    cfg: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"')
        cfg[key] = value
    return cfg


def _parse_bool_from_cfg(cfg: dict[str, str], key: str, default: bool = False) -> bool:
    raw = cfg.get(key)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"y", "1", "true", "yes"}


def _get_cfg_value(cfg: dict[str, str], key: str, default: Any = None) -> Any:
    """Read config_used key, supporting both CONFIG_FOO and FOO forms."""
    if key in cfg:
        return cfg[key]
    if key.startswith("CONFIG_"):
        bare = key[len("CONFIG_") :]
        if bare in cfg:
            return cfg[bare]
    else:
        prefixed = f"CONFIG_{key}"
        if prefixed in cfg:
            return cfg[prefixed]
    return default


def _resolve_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name!r}")


def _compute_correctness_with_timeout(*, row: dict[str, Any], timeout_sec: int = SCORER_TIMEOUT_SEC) -> bool:
    def _alarm_handler(_signum, _frame):
        raise TimeoutError(f"compute_correctness timed out after {timeout_sec}s")

    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(int(timeout_sec))
    try:
        generated = str(row.get("generated_text_full", row.get("generated_text", "")))
        solution = str(row.get("solution", ""))
        return bool(compute_correctness(generated, solution, problem=row))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def _build_generation_config(remaining_tokens: int, temperature: float) -> GenerationConfig:
    if temperature <= 0.0:
        return GenerationConfig(max_new_tokens=remaining_tokens, do_sample=False, temperature=1.0)
    return GenerationConfig(max_new_tokens=remaining_tokens, do_sample=True, temperature=float(temperature))


def _effective_tokenizer_vocab_size(tokenizer: Any) -> int:
    base_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    # Some tokenizers report base vocab only via vocab_size; len(tokenizer)
    # includes added/special tokens that can appear in existing generations.
    try:
        total_size = int(len(tokenizer))
    except Exception:
        total_size = 0
    return max(base_size, total_size)


def _validate_row(row: dict[str, Any], row_index: int) -> None:
    required = [
        "problem_index",
        "dataset_position",
        "sample_id",
        "prompt_text",
        "generated_text",
        "generated_text_full",
        "output_token_ids",
        "generated_token_ids",
        "generated_num_tokens",
        "solution",
        "benchmark",
        "hf_split",
        "subject",
        "level",
    ]
    for key in required:
        if key not in row:
            raise ValueError(f"Missing required key {key!r} at row_index={row_index}")
    if row["generated_token_ids"] != row["output_token_ids"]:
        raise ValueError(f"generated_token_ids != output_token_ids at row_index={row_index}")
    if int(row["generated_num_tokens"]) != len(row["generated_token_ids"]):
        raise ValueError(f"generated_num_tokens mismatch at row_index={row_index}")


def _shard_input_dataset(
    *,
    input_jsonl: Path,
    shard_paths: list[Path],
    max_rows: int,
) -> dict[str, Any]:
    writers = [p.open("w", encoding="utf-8") for p in shard_paths]
    per_worker_rows = [0 for _ in shard_paths]
    rows_seen = 0
    max_token_id_seen = -1
    try:
        with input_jsonl.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                if max_rows > 0 and rows_seen >= max_rows:
                    break
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_no} in {input_jsonl}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object at line {line_no} in {input_jsonl}")
                _validate_row(obj, row_index=rows_seen)
                gen_ids = obj.get("generated_token_ids", [])
                if isinstance(gen_ids, list) and gen_ids:
                    local_max = max(int(x) for x in gen_ids)
                    if local_max > max_token_id_seen:
                        max_token_id_seen = local_max
                worker_idx = rows_seen % len(shard_paths)
                wrapped = {ROW_INDEX_KEY: rows_seen, ROW_PAYLOAD_KEY: obj}
                writers[worker_idx].write(json.dumps(wrapped) + "\n")
                per_worker_rows[worker_idx] += 1
                rows_seen += 1
    finally:
        for w in writers:
            w.flush()
            w.close()
    return {
        "rows_seen": int(rows_seen),
        "per_worker_rows": [int(x) for x in per_worker_rows],
        "max_token_id_seen": int(max_token_id_seen),
    }


def _preflight_tokenizer_vocab_coverage(
    *,
    model_name: str,
    trust_remote_code: bool,
    max_token_id_seen: int,
) -> dict[str, Any]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    except Exception as exc:
        raise RuntimeError(
            "Failed to load tokenizer during preflight. "
            f"model_name={model_name!r}. This may be an auth/gated-model issue."
        ) from exc

    vocab_size = _effective_tokenizer_vocab_size(tokenizer)
    if vocab_size <= 0:
        raise RuntimeError(
            f"Tokenizer preflight returned invalid vocab_size={vocab_size} for model {model_name!r}."
        )
    if max_token_id_seen >= vocab_size:
        raise RuntimeError(
            "Tokenizer/model mismatch detected during preflight: "
            f"dataset max token id is {max_token_id_seen}, but tokenizer effective vocab size is {vocab_size}. "
            "Use the exact model/tokenizer used to create the source confirmatory dataset."
        )
    return {
        "tokenizer_vocab_size": int(vocab_size),
        "max_token_id_seen": int(max_token_id_seen),
    }


def _process_row(
    *,
    row: dict[str, Any],
    row_index: int,
    tokenizer,
    model,
    device: str,
    max_generated_tokens: int,
    temperature: float,
    seed: int,
    confirmatory_store_explanation_only: bool,
    max_model_context_tokens: int | None,
) -> tuple[dict[str, Any], bool]:
    _validate_row(row, row_index=row_index)

    prompt_text = str(row["prompt_text"])
    existing_gen_ids = [int(x) for x in row["generated_token_ids"]]
    vocab_size = _effective_tokenizer_vocab_size(tokenizer)
    if vocab_size > 0:
        bad_tok = next((tok for tok in existing_gen_ids if tok < 0 or tok >= vocab_size), None)
        if bad_tok is not None:
            raise ValueError(
                f"Token id {bad_tok} is out of tokenizer vocab range [0, {vocab_size}) at row_index={row_index}. "
                "This usually means the selected model/tokenizer does not match the source dataset tokenization."
            )
    remaining = int(max_generated_tokens) - len(existing_gen_ids)
    extended = False

    if remaining > 0:
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        input_seq = prompt_ids + existing_gen_ids
        # Guard against model context overflow when source rows were generated
        # with a longer-context model than the currently loaded model.
        if max_model_context_tokens is not None and max_model_context_tokens > 0:
            max_input = max(int(max_model_context_tokens) - 1, 1)
            if len(input_seq) > max_input:
                input_seq = input_seq[-max_input:]
        input_ids = torch.tensor([input_seq], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        row_seed = int(seed * 1_000_003 + row_index * 97_409)
        torch.manual_seed(row_seed)
        if device.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(row_seed)

        problem_for_stop = {
            "benchmark": row.get("benchmark"),
            "subject": row.get("subject"),
            "hf_split": row.get("hf_split"),
        }
        stop_strings = get_stop_strings_for_prompt(prompt_text, problem_for_stop)
        gen_config = _build_generation_config(remaining_tokens=remaining, temperature=float(temperature))
        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=problem_for_stop,
                input_ids=input_ids,
                stop_strings=stop_strings,
            )
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )

        new_ids = outputs[0, input_ids.shape[1] :]
        if tokenizer.pad_token_id is not None:
            new_ids = new_ids[new_ids != tokenizer.pad_token_id]
        appended = [int(x) for x in new_ids.detach().cpu().tolist()]
        if appended:
            existing_gen_ids = existing_gen_ids + appended
            extended = True

    generated_text_full = tokenizer.decode(existing_gen_ids, skip_special_tokens=True)
    generated_text = (
        extract_explanation_only(generated_text_full)
        if confirmatory_store_explanation_only
        else generated_text_full
    )

    out = dict(row)
    out["generated_token_ids"] = existing_gen_ids
    out["output_token_ids"] = list(existing_gen_ids)
    out["generated_num_tokens"] = int(len(existing_gen_ids))
    out["generated_text_full"] = generated_text_full
    out["generated_text"] = generated_text

    predicted_answer_letter = extract_final_answer_letter(generated_text_full, strict=True)
    out["predicted_answer_label"] = f"({predicted_answer_letter})" if predicted_answer_letter else None
    try:
        is_correct = _compute_correctness_with_timeout(row=out)
    except Exception as exc:
        log.warning("Correctness scoring failed at row_index=%d: %s", row_index, exc)
        is_correct = False
    out["correctness"] = bool(is_correct)
    out["correct"] = bool(is_correct)
    return out, extended


def _worker_main(
    *,
    worker_index: int,
    device: str,
    shard_in_path: str,
    shard_out_path: str,
    model_name: str,
    trust_remote_code: bool,
    dtype_name: str,
    max_generated_tokens: int,
    temperature: float,
    seed: int,
    batch_size: int,
    confirmatory_store_explanation_only: bool,
    model_backend: str,
    result_queue,
) -> None:
    started = time.time()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote_code,
            torch_dtype=_resolve_dtype(dtype_name),
            device_map=device,
            backend=model_backend,
            tokenizer=tokenizer,
        )
        model.eval()
        max_ctx = getattr(model.config, "max_position_embeddings", None)
        if max_ctx is not None:
            try:
                max_ctx = int(max_ctx)
            except (TypeError, ValueError):
                max_ctx = None

        rows_processed = 0
        rows_extended = 0
        rows_reached_target = 0
        rows_ended_early = 0
        rows_correct = 0

        with open(shard_in_path, "r", encoding="utf-8") as fin, open(shard_out_path, "w", encoding="utf-8") as fout:
            pending: list[tuple[int, dict[str, Any]]] = []

            def _flush_pending() -> None:
                nonlocal rows_processed, rows_extended, rows_reached_target, rows_ended_early, rows_correct
                for row_index, row in pending:
                    out_row, extended = _process_row(
                        row=row,
                        row_index=row_index,
                        tokenizer=tokenizer,
                        model=model,
                        device=device,
                        max_generated_tokens=max_generated_tokens,
                        temperature=temperature,
                        seed=seed,
                        confirmatory_store_explanation_only=confirmatory_store_explanation_only,
                        max_model_context_tokens=max_ctx,
                    )
                    rows_processed += 1
                    if extended:
                        rows_extended += 1
                    if int(out_row["generated_num_tokens"]) >= int(max_generated_tokens):
                        rows_reached_target += 1
                    else:
                        rows_ended_early += 1
                    if bool(out_row.get("correct", False)):
                        rows_correct += 1
                    fout.write(json.dumps({ROW_INDEX_KEY: row_index, ROW_PAYLOAD_KEY: out_row}, default=str) + "\n")
                pending.clear()

            for line_no, line in enumerate(fin, start=1):
                raw = line.strip()
                if not raw:
                    continue
                wrapped = json.loads(raw)
                row_index = int(wrapped[ROW_INDEX_KEY])
                row = wrapped[ROW_PAYLOAD_KEY]
                pending.append((row_index, row))
                if len(pending) >= int(batch_size):
                    _flush_pending()

            if pending:
                _flush_pending()

        elapsed = max(time.time() - started, 1e-9)
        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "device": str(device),
                "rows_processed": int(rows_processed),
                "rows_extended": int(rows_extended),
                "rows_reached_target": int(rows_reached_target),
                "rows_ended_early": int(rows_ended_early),
                "rows_correct": int(rows_correct),
                "elapsed_sec": float(elapsed),
                "rows_per_sec": float(rows_processed / elapsed),
                "batch_size": int(batch_size),
                "shard_out_path": str(shard_out_path),
            }
        )
    except Exception as exc:
        result_queue.put(
            {
                "status": "error",
                "worker_index": int(worker_index),
                "device": str(device),
                "error": repr(exc),
            }
        )


def _merge_worker_outputs(*, worker_output_paths: list[Path], output_jsonl_path: Path) -> int:
    files = [p.open("r", encoding="utf-8") for p in worker_output_paths]
    try:
        heap: list[tuple[int, int, dict[str, Any]]] = []
        for i, fp in enumerate(files):
            line = fp.readline()
            if not line:
                continue
            wrapped = json.loads(line)
            heap.append((int(wrapped[ROW_INDEX_KEY]), i, wrapped))
        heapq.heapify(heap)

        count = 0
        with output_jsonl_path.open("w", encoding="utf-8") as fout:
            while heap:
                _, file_idx, wrapped = heapq.heappop(heap)
                fout.write(json.dumps(wrapped[ROW_PAYLOAD_KEY], default=str) + "\n")
                count += 1
                nxt = files[file_idx].readline()
                if nxt:
                    nwrapped = json.loads(nxt)
                    heapq.heappush(heap, (int(nwrapped[ROW_INDEX_KEY]), file_idx, nwrapped))
        return count
    finally:
        for fp in files:
            fp.close()


def _resolve_run_configuration(args: argparse.Namespace) -> dict[str, Any]:
    source_run_dir = Path(args.source_run_dir).expanduser().resolve()
    if not source_run_dir.is_dir():
        raise FileNotFoundError(f"Source run directory not found: {source_run_dir}")

    metadata_path = source_run_dir / "metadata.json"
    dataset_info_path = source_run_dir / "dataset_info.json"
    config_used_path = source_run_dir / "config_used.cfg"
    split_used_path = source_run_dir / "split_used.yaml"
    outputs_path = source_run_dir / "outputs.jsonl"
    for p in [metadata_path, dataset_info_path, config_used_path, split_used_path, outputs_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required source artifact missing: {p}")

    metadata = _read_json(metadata_path)
    _ = _read_json(dataset_info_path)
    cfg = _parse_cfg(config_used_path)

    model_name = str(args.model_name or metadata.get("model_name") or _get_cfg_value(cfg, "CONFIG_MODEL_NAME_OR_PATH", "") or "")
    if not model_name:
        raise ValueError("Could not resolve model_name from args/metadata/config_used.cfg")

    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        md_devices = metadata.get("devices")
        if isinstance(md_devices, list) and md_devices:
            devices = [str(d).strip() for d in md_devices if str(d).strip()]
        else:
            cfg_device = str(_get_cfg_value(cfg, "CONFIG_DEVICE", "cuda:0"))
            devices = [d.strip() for d in cfg_device.split(",") if d.strip()]
    if not devices:
        raise ValueError("No devices resolved for extension run.")
    if int(args.num_workers) < 0:
        raise ValueError("--num-workers must be >= 0")
    if int(args.num_workers) > 0:
        devices = devices[: int(args.num_workers)]
        if not devices:
            raise ValueError("No devices left after applying --num-workers.")
    if int(args.batch_size) <= 0:
        raise ValueError("--batch-size must be > 0")

    if args.trust_remote_code is not None:
        trust_remote_code = bool(args.trust_remote_code)
    else:
        trust_remote_code = _parse_bool_from_cfg(cfg, "CONFIG_TRUST_REMOTE_CODE", True)

    if args.seed is not None:
        seed = int(args.seed)
    else:
        seed = int(metadata.get("seed", _get_cfg_value(cfg, "CONFIG_DELTA_SEED", 42)))

    if args.temperature is not None:
        temperature = float(args.temperature)
    else:
        temperature = float(metadata.get("temperature", _get_cfg_value(cfg, "CONFIG_TEMPERATURE", 1.0)))

    dtype_name = str(args.dtype or "float16")
    confirmatory_store_explanation_only = _parse_bool_from_cfg(
        cfg, "CONFIG_CONFIRMATORY_STORE_EXPLANATION_ONLY", False
    )
    model_backend = str(_get_cfg_value(cfg, "CONFIG_MODEL_BACKEND", "transformers")).strip().lower() or "transformers"

    if args.output_run_dir:
        output_run_dir = Path(args.output_run_dir).expanduser().resolve()
    else:
        output_run_dir = source_run_dir.with_name(f"{source_run_dir.name}_max{int(args.max_generated_tokens)}")

    return {
        "source_run_dir": source_run_dir,
        "source_outputs_path": outputs_path,
        "source_metadata_path": metadata_path,
        "source_config_used_path": config_used_path,
        "source_split_used_path": split_used_path,
        "metadata": metadata,
        "model_name": model_name,
        "devices": devices,
        "num_workers": len(devices),
        "batch_size": int(args.batch_size),
        "trust_remote_code": trust_remote_code,
        "seed": seed,
        "temperature": temperature,
        "dtype_name": dtype_name,
        "confirmatory_store_explanation_only": confirmatory_store_explanation_only,
        "model_backend": model_backend,
        "output_run_dir": output_run_dir,
        "max_generated_tokens": int(args.max_generated_tokens),
        "max_rows": int(args.max_rows),
    }


def main() -> None:
    started = time.time()
    args = _parse_args()
    if int(args.max_generated_tokens) <= 0:
        raise ValueError("--max-generated-tokens must be > 0")
    if int(args.max_rows) < 0:
        raise ValueError("--max-rows must be >= 0")

    resolved = _resolve_run_configuration(args)
    source_outputs_path: Path = resolved["source_outputs_path"]
    output_run_dir: Path = resolved["output_run_dir"]
    output_run_dir.mkdir(parents=True, exist_ok=True)

    output_jsonl = output_run_dir / "outputs.jsonl"
    output_metadata = output_run_dir / "metadata.json"
    output_dataset_info = output_run_dir / "dataset_info.json"

    random.seed(int(resolved["seed"]))
    torch.manual_seed(int(resolved["seed"]))

    log.info(
        "extend_confirmatory_dataset: source=%s output=%s model=%s devices=%s max_generated_tokens=%d max_rows=%d batch_size=%d",
        source_outputs_path,
        output_jsonl,
        resolved["model_name"],
        resolved["devices"],
        int(resolved["max_generated_tokens"]),
        int(resolved["max_rows"]),
        int(resolved["batch_size"]),
    )

    with tempfile.TemporaryDirectory(prefix="extend_confirmatory_") as td:
        tmp_dir = Path(td)
        shard_in_paths = [tmp_dir / f"worker_{i}.in.jsonl" for i in range(len(resolved["devices"]))]
        shard_out_paths = [tmp_dir / f"worker_{i}.out.jsonl" for i in range(len(resolved["devices"]))]
        shard_meta = _shard_input_dataset(
            input_jsonl=source_outputs_path,
            shard_paths=shard_in_paths,
            max_rows=int(resolved["max_rows"]),
        )
        rows_total = int(shard_meta["rows_seen"])
        if rows_total <= 0:
            raise ValueError("No rows found to process.")
        log.info("Sharded %d rows across workers: %s", rows_total, shard_meta["per_worker_rows"])
        preflight = _preflight_tokenizer_vocab_coverage(
            model_name=str(resolved["model_name"]),
            trust_remote_code=bool(resolved["trust_remote_code"]),
            max_token_id_seen=int(shard_meta["max_token_id_seen"]),
        )
        log.info(
            "Tokenizer preflight passed: vocab_size=%d max_token_id_seen=%d",
            int(preflight["tokenizer_vocab_size"]),
            int(preflight["max_token_id_seen"]),
        )

        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        workers: list[mp.Process] = []
        for i, device in enumerate(resolved["devices"]):
            p = ctx.Process(
                target=_worker_main,
                kwargs={
                    "worker_index": i,
                    "device": device,
                    "shard_in_path": str(shard_in_paths[i]),
                    "shard_out_path": str(shard_out_paths[i]),
                    "model_name": resolved["model_name"],
                    "trust_remote_code": bool(resolved["trust_remote_code"]),
                    "dtype_name": str(resolved["dtype_name"]),
                    "max_generated_tokens": int(resolved["max_generated_tokens"]),
                    "temperature": float(resolved["temperature"]),
                    "seed": int(resolved["seed"]),
                    "batch_size": int(resolved["batch_size"]),
                    "confirmatory_store_explanation_only": bool(
                        resolved["confirmatory_store_explanation_only"]
                    ),
                    "model_backend": str(resolved["model_backend"]),
                    "result_queue": result_queue,
                },
            )
            p.start()
            workers.append(p)

        worker_stats: list[dict[str, Any]] = []
        worker_error: dict[str, Any] | None = None
        try:
            for _ in workers:
                msg = result_queue.get()
                if msg.get("status") != "ok":
                    worker_error = msg
                    break
                worker_stats.append(msg)
        finally:
            for p in workers:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
            for p in workers:
                p.join(timeout=5.0)
        if worker_error is not None:
            raise RuntimeError(f"Worker failed: {worker_error}")
        worker_stats.sort(key=lambda x: int(x["worker_index"]))

        merged_rows = _merge_worker_outputs(worker_output_paths=shard_out_paths, output_jsonl_path=output_jsonl)
        if merged_rows != rows_total:
            raise RuntimeError(f"Merged row count mismatch: expected {rows_total}, got {merged_rows}")

    rows_correct = sum(int(s["rows_correct"]) for s in worker_stats)
    rows_extended = sum(int(s["rows_extended"]) for s in worker_stats)
    rows_reached_target = sum(int(s["rows_reached_target"]) for s in worker_stats)
    rows_ended_early = sum(int(s["rows_ended_early"]) for s in worker_stats)
    elapsed = max(time.time() - started, 1e-9)

    # Keep source artifacts for provenance.
    source_metadata = _read_json(resolved["source_metadata_path"])
    (output_run_dir / "source_metadata.json").write_text(
        json.dumps(source_metadata, indent=2),
        encoding="utf-8",
    )
    shutil.copy2(resolved["source_config_used_path"], output_run_dir / "config_used.cfg")
    write_split_yaml_snapshot(output_run_dir, str(resolved["source_split_used_path"]))

    metadata = {
        "designation": "extend_confirmatory_dataset",
        "source_run_dir": str(resolved["source_run_dir"]),
        "source_outputs_jsonl": str(source_outputs_path),
        "output_jsonl": str(output_jsonl),
        "model_name": str(resolved["model_name"]),
        "devices": list(resolved["devices"]),
        "trust_remote_code": bool(resolved["trust_remote_code"]),
        "dtype": str(resolved["dtype_name"]),
        "temperature": float(resolved["temperature"]),
        "batch_size": int(resolved["batch_size"]),
        "seed": int(resolved["seed"]),
        "target_max_generated_tokens": int(resolved["max_generated_tokens"]),
        "extension_mode": "continue_existing",
        "rows_total": int(rows_total),
        "rows_extended": int(rows_extended),
        "rows_reached_target": int(rows_reached_target),
        "rows_ended_early": int(rows_ended_early),
        "rows_correct": int(rows_correct),
        "correctness": float(rows_correct / max(rows_total, 1)),
        "elapsed_sec": float(elapsed),
        "rows_per_sec": float(rows_total / elapsed),
        "per_worker_stats": worker_stats,
        "worker_rows_assignment": [int(x) for x in shard_meta["per_worker_rows"]],
        "tokenizer_vocab_size": int(preflight["tokenizer_vocab_size"]),
        "max_token_id_seen": int(preflight["max_token_id_seen"]),
        "gpu_utilization_verified": bool(
            len(resolved["devices"]) == len(worker_stats)
            and all(int(s.get("rows_processed", 0)) > 0 for s in worker_stats)
        ),
    }
    output_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    dataset_info = {
        "path": str(output_jsonl),
        "num_rows": int(rows_total),
        "num_correct": int(rows_correct),
        "correctness": float(rows_correct / max(rows_total, 1)),
        "target_max_generated_tokens": int(resolved["max_generated_tokens"]),
        "rows_extended": int(rows_extended),
        "rows_reached_target": int(rows_reached_target),
        "rows_ended_early": int(rows_ended_early),
        "devices": list(resolved["devices"]),
        "per_worker_rows_processed": [int(s["rows_processed"]) for s in worker_stats],
    }
    output_dataset_info.write_text(json.dumps(dataset_info, indent=2), encoding="utf-8")

    log.info("Extension completed: rows=%d extended=%d output=%s", rows_total, rows_extended, output_jsonl)
    print(str(output_run_dir))


if __name__ == "__main__":
    main()

