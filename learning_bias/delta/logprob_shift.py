#!/usr/bin/env python3
r"""Compute per-token bias-induced log-probability shift S_hat from confirmatory JSONL.

For each retained rollout k, sample |T_k| = min(len(rollout_k), P) positions. At each
sampled position t, look only at the REALIZED token y_{k,t} that actually occupies
that position, and measure how the bias changes its next-token log-probability:

  Delta_{k,t} = log q_b(y_{k,t} | h_{k,t}) - log p_0(y_{k,t} | h_{k,t})

where:
  - q_b(. | h) = softmax(z(h) + bias)            (biased policy)
  - p_0(. | h) = softmax(z(h))                   (base policy)
  - z(h)       = base model logits at history h

The output is a per-token mean over occurrences: for each vocabulary token a,

  S_hat[a] = mean of Delta_{k,t} over all sampled positions where y_{k,t} == a

(i.e. sum of Delta at positions realizing token a, divided by that token's visit
count). Tokens never realized at a sampled position are left at 0. Note the
per-token log-probability still requires the full-vocabulary log_softmax (to
include the partition term); only the realized token's entry is kept.

Rows mapped to the YAML valid split are always excluded.
Output is a float32 1D tensor of shape [vocab_size].

This target mirrors the multi-GPU / sharding / valid-exclusion machinery of
ips_matrix.py, but accumulates one dense vocabulary vector instead of a sparse
[N, vocab] matrix.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from confirmatory_row_utils import (  # noqa: E402
    ROW_PAYLOAD_KEY,
    _load_valid_problem_keys,
    _problem_key_from_row,
    _torch_dtype_from_name,
    input_jsonl_has_exact_token_ids,
    input_jsonl_has_prompt_num_tokens,
)
from config_loader import (  # noqa: E402
    get_apply_chat_template,
    get_designation,
    get_devices,
    get_int,
    get_model_backend,
    get_str,
    load_config,
    require_split_yaml_path,
    validate_runtime_config,
)
from ips_matrix import (  # noqa: E402
    ROW_COMPACT_INDEX_KEY,
    RowMassWorkItem,
    _build_work_item,
    _is_cuda_oom_error,
    _prepare_log_probs_raw_logits,
    _shard_dataset_with_compact_index,
)
from model_load_utils import load_causal_lm  # noqa: E402
from prompt_encoding import special_tokens_for  # noqa: E402
from transform_bias_by_cluster_visits import load_bias_vector  # noqa: E402
from vocab_size_utils import infer_vocab_size_from_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "logprob-shift"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-token bias-induced log-probability shift vector from a confirmatory dataset."
    )
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument("--bias-pt", default=None, help="Path to bias vector (.pt), tensor or dict with delta/bias.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Sampled positions per trajectory (P).",
    )
    parser.add_argument("--output-pt", default=None, help="Output .pt path for the [vocab_size] shift vector.")
    parser.add_argument("--model-name", default=None, help="HF model/tokenizer id.")
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Trajectory rows per forward batch per worker.",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap before filtering (0 = all).")
    parser.add_argument(
        "--position-chunk",
        type=int,
        default=None,
        help="Sampled positions processed per log-softmax slice (0 = all positions in a batch at once).",
    )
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
    return parser.parse_args()


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "LOGPROB_SHIFT_INPUT_JSONL_PATH", "")
    bias_pt = args.bias_pt or get_str(cfg, "LOGPROB_SHIFT_BIAS_PT_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "LOGPROB_SHIFT_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "LOGPROB_SHIFT_OUTPUT_PT_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "LOGPROB_SHIFT_NUM_SAMPLED_POSITIONS", 0)
    )
    model_name = args.model_name or get_str(cfg, "MODEL_NAME_OR_PATH", DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, "LOGPROB_SHIFT_SEED", 42)
    batch_size = int(args.batch_size) if args.batch_size is not None else get_int(cfg, "LOGPROB_SHIFT_BATCH_SIZE", 8)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "LOGPROB_SHIFT_MAX_ROWS", 0)
    position_chunk = (
        int(args.position_chunk)
        if args.position_chunk is not None
        else get_int(cfg, "LOGPROB_SHIFT_POSITION_CHUNK", 0)
    )
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, "LOGPROB_SHIFT_PROGRESS_LOG_EVERY", 200)
    )
    dtype_name = args.dtype or get_str(cfg, "LOGPROB_SHIFT_DTYPE", "float16") or "float16"
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, "TRUST_REMOTE_CODE", "y") == "y"
    )
    apply_chat_template = get_apply_chat_template(cfg) if cfg else False
    model_backend = get_model_backend(cfg) if cfg else "transformers"
    if model_backend == "openai_api":
        raise ValueError(
            "logprob-shift is not supported with "
            "MODEL_BACKEND='openai_api'. This target requires local forward logits over "
            "the full vocabulary. Use MODEL_BACKEND='transformers' (or vllm with local "
            "HF fallback) for this pipeline."
        )

    cfg_devices_raw = get_str(cfg, "LOGPROB_SHIFT_DEVICES", "").strip() if cfg else ""
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(",") if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ["cuda:0"]

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or LOGPROB_SHIFT_INPUT_JSONL_PATH in config).")
    if not bias_pt:
        raise ValueError("Missing bias vector path (use --bias-pt or LOGPROB_SHIFT_BIAS_PT_PATH in config).")
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or LOGPROB_SHIFT_OUTPUT_PT_PATH in config).")
    if sampled_positions <= 0:
        raise ValueError("LOGPROB_SHIFT_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0.")
    if batch_size <= 0:
        raise ValueError("LOGPROB_SHIFT_BATCH_SIZE / --batch-size must be > 0.")
    if not devices:
        raise ValueError("No devices configured.")
    if max_rows < 0:
        raise ValueError("--max-rows must be >= 0.")
    if position_chunk < 0:
        raise ValueError("--position-chunk must be >= 0.")
    if progress_log_every < 0:
        raise ValueError("--progress-log-every must be >= 0.")

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "bias_pt": str(Path(bias_pt).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "output_pt": str(Path(output_pt).expanduser().resolve()),
        "num_sampled_positions": int(sampled_positions),
        "model_name": str(model_name),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "max_rows": int(max_rows),
        "position_chunk": int(position_chunk),
        "progress_log_every": int(progress_log_every),
        "dtype_name": str(dtype_name),
        "dtype": _torch_dtype_from_name(dtype_name),
        "devices": devices,
        "trust_remote_code": bool(trust_remote_code),
        "apply_chat_template": bool(apply_chat_template),
        "model_backend": str(model_backend),
    }


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _prepare_bias_vector(bias_pt: str, vocab_size: int, device: str) -> tuple[torch.Tensor, int, bool]:
    """Load the bias vector and align it to the runtime vocab size.

    Shorter vectors are zero-padded (consistent with BiasLogitsProcessor); longer
    vectors are an error. Returns (bias_on_device_float32, raw_length, padded).
    """
    bias_np = load_bias_vector(bias_pt)
    raw_length = int(bias_np.shape[0])
    if raw_length > vocab_size:
        raise ValueError(
            f"Bias vector length {raw_length} exceeds model vocab size {vocab_size}; cannot apply."
        )
    bias = torch.from_numpy(np.ascontiguousarray(bias_np)).to(torch.float32)
    padded = raw_length < vocab_size
    if padded:
        pad = torch.zeros(vocab_size - raw_length, dtype=torch.float32)
        bias = torch.cat([bias, pad])
    return bias.to(device), raw_length, padded


def _accumulate_batch_shift(
    *,
    items: list[RowMassWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    bias: torch.Tensor,
    position_chunk: int,
    shift_sum_accum: torch.Tensor,
    visit_count_accum: torch.Tensor,
    apply_chat_template: bool,
) -> tuple[int, int]:
    """Accumulate realized-token log-prob shift contributions for a batch.

    For each sampled position with realized token ``y_t`` and history ``h``, the
    contribution is ``Delta = log q_b(y_t | h) - log p_0(y_t | h)``, where the
    per-token log-probability is the full-vocabulary ``log_softmax`` evaluated at
    ``y_t`` (so the partition term is included). Each contribution is added to the
    realized token's bucket in ``shift_sum_accum`` (float64, [V]) and the token's
    visit count is incremented in ``visit_count_accum`` (int64, [V]); both are
    updated in place. The per-token mean is computed by the caller after
    aggregation (sum / visit_count).

    Returns (rollouts_used, positions_used).
    """
    logits, prompt_lens = _prepare_log_probs_raw_logits(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
        apply_chat_template=apply_chat_template,
    )

    vocab_size = int(logits.shape[-1])
    bias_row = bias[:vocab_size]

    # Gather predictor positions and the realized token id at each position.
    flat_batch_idx: list[int] = []
    flat_pos_idx: list[int] = []
    flat_token_idx: list[int] = []
    rollouts_used = 0
    positions_used = 0
    for i, item in enumerate(items):
        if not item.sampled_positions:
            continue
        rollouts_used += 1
        prompt_len = prompt_lens[i]
        for pos0 in item.sampled_positions:
            predictor_pos = prompt_len + pos0 - 1
            if predictor_pos < 0:
                raise ValueError(
                    f"Invalid predictor position at compact_row_index={item.compact_row_index}, sampled_pos={pos0}"
                )
            token_id = int(item.gen_ids[pos0])
            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"Realized token id out of range at compact_row_index={item.compact_row_index}: "
                    f"{token_id} not in [0, {vocab_size})"
                )
            flat_batch_idx.append(i)
            flat_pos_idx.append(predictor_pos)
            flat_token_idx.append(token_id)
            positions_used += 1

    if not flat_pos_idx:
        return rollouts_used, positions_used

    batch_index = torch.tensor(flat_batch_idx, dtype=torch.long, device=device)
    pos_index = torch.tensor(flat_pos_idx, dtype=torch.long, device=device)
    token_index = torch.tensor(flat_token_idx, dtype=torch.long, device=device)

    total_positions = int(pos_index.shape[0])
    chunk = total_positions if position_chunk <= 0 else int(position_chunk)
    for start in range(0, total_positions, chunk):
        end = min(start + chunk, total_positions)
        sel_logits = logits[batch_index[start:end], pos_index[start:end], :].float()
        realized = token_index[start:end]
        base_lp = torch.log_softmax(sel_logits, dim=-1)
        biased_lp = torch.log_softmax(sel_logits + bias_row, dim=-1)
        gather_idx = realized.unsqueeze(1)
        base_realized = base_lp.gather(1, gather_idx).squeeze(1)
        biased_realized = biased_lp.gather(1, gather_idx).squeeze(1)
        delta = (biased_realized - base_realized).to(torch.float64)
        shift_sum_accum.index_add_(0, realized, delta)
        visit_count_accum.index_add_(
            0, realized, torch.ones_like(realized, dtype=torch.int64)
        )

    return rollouts_used, positions_used


def _worker_score_shift(
    *,
    worker_index: int,
    shard_path: str,
    device: str,
    model_name: str,
    trust_remote_code: bool,
    bias_pt: str,
    batch_size: int,
    sampled_positions: int,
    position_chunk: int,
    seed: int,
    dtype_name: str,
    model_backend: str,
    apply_chat_template: bool,
    expected_rows: int,
    progress_log_every: int,
    worker_output_npz: str,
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
        bias, bias_raw_length, bias_padded = _prepare_bias_vector(bias_pt, runtime_vocab_size, device)

        shift_sum_accum = torch.zeros(runtime_vocab_size, dtype=torch.float64, device=device)
        visit_count_accum = torch.zeros(runtime_vocab_size, dtype=torch.int64, device=device)
        rows_processed = 0
        rows_skipped_empty = 0
        rollouts_used = 0
        used_positions = 0
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0
        active_batch_size = max(1, int(batch_size))
        min_batch_size_used = active_batch_size

        def _flush(batch_items: list[RowMassWorkItem]) -> None:
            nonlocal rollouts_used, used_positions, active_batch_size, min_batch_size_used
            while True:
                try:
                    r, u = _accumulate_batch_shift(
                        items=batch_items,
                        tokenizer=tokenizer,
                        model=model,
                        pad_token_id=pad_token_id,
                        device=device,
                        bias=bias,
                        position_chunk=position_chunk,
                        shift_sum_accum=shift_sum_accum,
                        visit_count_accum=visit_count_accum,
                        apply_chat_template=apply_chat_template,
                    )
                    rollouts_used += r
                    used_positions += u
                    return
                except Exception as exc:
                    if not _is_cuda_oom_error(exc):
                        raise
                    if len(batch_items) <= 1:
                        raise RuntimeError(
                            f"[logprob_shift worker {worker_index}] CUDA OOM even at batch_size=1 on {device}"
                        ) from exc
                    prev = len(batch_items)
                    new_size = max(1, len(batch_items) // 2)
                    active_batch_size = min(active_batch_size, new_size)
                    min_batch_size_used = min(min_batch_size_used, active_batch_size)
                    log.warning(
                        "[logprob_shift worker %d] CUDA OOM at batch_size=%d on %s; retrying with batch_size=%d",
                        worker_index,
                        prev,
                        device,
                        new_size,
                    )
                    if str(device).startswith("cuda:"):
                        torch.cuda.empty_cache()
                    # Process smaller sub-batches sequentially.
                    for sub_start in range(0, len(batch_items), new_size):
                        _flush(batch_items[sub_start : sub_start + new_size])
                    return

        pending: list[RowMassWorkItem] = []
        with open(shard_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    wrapped = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid shard JSON at line {line_no} ({shard_path})") from exc
                compact_row_index = int(wrapped[ROW_COMPACT_INDEX_KEY])
                payload = wrapped[ROW_PAYLOAD_KEY]
                if not isinstance(payload, dict):
                    raise ValueError(f"Expected object payload at compact_row_index={compact_row_index}")

                item = _build_work_item(
                    payload,
                    compact_row_index=compact_row_index,
                    seed=seed,
                    sampled_positions=sampled_positions,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - started, 1e-9)
                    pct = (100.0 * rows_processed / expected_rows) if expected_rows > 0 else float("nan")
                    log.info(
                        "[logprob_shift worker %d] progress: rows=%d/%d (%.1f%%), rollouts_used=%d, "
                        "used_positions=%d, elapsed=%.1fs",
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        rollouts_used,
                        used_positions,
                        elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue
                pending.append(item)
                while len(pending) >= active_batch_size:
                    take = active_batch_size
                    _flush(pending[:take])
                    del pending[:take]

        while pending:
            take = min(active_batch_size, len(pending))
            _flush(pending[:take])
            del pending[:take]

        np.savez_compressed(
            worker_output_npz,
            shift_sum=shift_sum_accum.detach().cpu().numpy().astype(np.float64, copy=False),
            visit_counts=visit_count_accum.detach().cpu().numpy().astype(np.int64, copy=False),
            n_rollouts=np.asarray([rollouts_used], dtype=np.int64),
            used_positions=np.asarray([used_positions], dtype=np.int64),
        )
        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[logprob_shift worker %d] done: rows=%d/%d, rollouts_used=%d, used_positions=%d, "
            "effective_batch_size=%d, elapsed=%.1fs",
            worker_index,
            rows_processed,
            expected_rows,
            rollouts_used,
            used_positions,
            min_batch_size_used,
            elapsed_total,
        )

        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "rollouts_used": int(rollouts_used),
                "used_positions": int(used_positions),
                "worker_output_npz": str(worker_output_npz),
                "vocab_size": int(runtime_vocab_size),
                "bias_raw_length": int(bias_raw_length),
                "bias_padded": bool(bias_padded),
                "min_batch_size_used": int(min_batch_size_used),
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


def _run_score_shift(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []

    worker_output_files = [p.with_suffix(".shift.npz") for p in shard_paths]
    for i, device in enumerate(devices):
        p = ctx.Process(
            target=_worker_score_shift,
            kwargs={
                "worker_index": i,
                "shard_path": str(shard_paths[i]),
                "device": device,
                "model_name": resolved["model_name"],
                "trust_remote_code": bool(resolved["trust_remote_code"]),
                "bias_pt": str(resolved["bias_pt"]),
                "batch_size": int(resolved["batch_size"]),
                "sampled_positions": int(resolved["num_sampled_positions"]),
                "position_chunk": int(resolved["position_chunk"]),
                "seed": int(resolved["seed"]),
                "dtype_name": str(resolved["dtype_name"]),
                "model_backend": str(resolved["model_backend"]),
                "apply_chat_template": bool(resolved["apply_chat_template"]),
                "expected_rows": int(per_worker_rows[i]),
                "progress_log_every": int(resolved["progress_log_every"]),
                "worker_output_npz": str(worker_output_files[i]),
                "result_queue": result_queue,
            },
        )
        p.start()
        procs.append(p)

    rows_processed = 0
    rows_skipped_empty = 0
    rollouts_used = 0
    used_positions = 0
    runtime_vocab_size: int | None = None
    bias_raw_length: int | None = None
    bias_padded = False
    completed_output_files: list[Path] = []
    min_batch_size_used_global: int | None = None
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get("status") != "ok":
            raise RuntimeError(f"logprob-shift worker failed: {msg}")
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        rollouts_used += int(msg["rollouts_used"])
        used_positions += int(msg["used_positions"])
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"logprob-shift worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent worker vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        if bias_raw_length is None:
            bias_raw_length = int(msg.get("bias_raw_length", 0))
        bias_padded = bias_padded or bool(msg.get("bias_padded", False))
        worker_min_batch = int(msg.get("min_batch_size_used", resolved["batch_size"]))
        if min_batch_size_used_global is None:
            min_batch_size_used_global = worker_min_batch
        else:
            min_batch_size_used_global = min(min_batch_size_used_global, worker_min_batch)
        completed_output_files.append(Path(str(msg["worker_output_npz"])))
        log.info(
            "logprob-shift aggregation: completed_workers=%d/%d rows=%d rollouts_used=%d used_positions=%d",
            int(i + 1),
            int(len(procs)),
            rows_processed,
            rollouts_used,
            used_positions,
        )

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    return {
        "rows_processed": int(rows_processed),
        "rows_skipped_empty": int(rows_skipped_empty),
        "rollouts_used": int(rollouts_used),
        "used_positions": int(used_positions),
        "worker_output_files": completed_output_files,
        "vocab_size": int(runtime_vocab_size or 0),
        "bias_raw_length": int(bias_raw_length or 0),
        "bias_padded": bool(bias_padded),
        "min_batch_size_used": int(min_batch_size_used_global or int(resolved["batch_size"])),
    }


def _aggregate_shift(
    *,
    vocab_size: int,
    worker_output_files: list[Path],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    shift_sum = np.zeros((vocab_size,), dtype=np.float64)
    visit_counts = np.zeros((vocab_size,), dtype=np.int64)
    total_rollouts = 0
    total_positions = 0
    for worker_npz in worker_output_files:
        with np.load(worker_npz) as data:
            worker_shift = data["shift_sum"].astype(np.float64, copy=False)
            worker_visits = data["visit_counts"].astype(np.int64, copy=False)
            if worker_shift.shape[0] != vocab_size:
                raise RuntimeError(
                    f"Worker shift vector length {worker_shift.shape[0]} != vocab_size {vocab_size}"
                )
            if worker_visits.shape[0] != vocab_size:
                raise RuntimeError(
                    f"Worker visit-count vector length {worker_visits.shape[0]} != vocab_size {vocab_size}"
                )
            shift_sum += worker_shift
            visit_counts += worker_visits
            total_rollouts += int(data["n_rollouts"][0])
            total_positions += int(data["used_positions"][0])
    return shift_sum, visit_counts, total_rollouts, total_positions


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
    if not Path(resolved["bias_pt"]).is_file():
        raise FileNotFoundError(f"Bias vector file not found: {resolved['bias_pt']}")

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

    with tempfile.TemporaryDirectory(prefix="logprob_shift_shards_") as td:
        shard_dir = Path(td)
        shard_paths = [shard_dir / f"worker_{i}.jsonl" for i in range(len(devices))]
        shard_meta = _shard_dataset_with_compact_index(
            input_jsonl=input_jsonl,
            shard_paths=shard_paths,
            max_rows=int(resolved["max_rows"]),
            valid_problem_keys=valid_problem_keys,
        )
        rows_seen = int(shard_meta["rows_seen"])
        if rows_seen <= 0:
            raise ValueError("No rows remained after mandatory valid-split exclusion.")

        per_worker_rows = [int(x) for x in shard_meta["per_worker_rows"]]
        scored = _run_score_shift(
            shard_paths=shard_paths,
            resolved=resolved,
            devices=devices,
            per_worker_rows=per_worker_rows,
        )
        worker_output_files = [Path(p) for p in scored["worker_output_files"]]

        runtime_vocab_size = int(scored.get("vocab_size", 0))
        if runtime_vocab_size <= 0:
            raise RuntimeError(f"Invalid runtime vocab size from workers: {runtime_vocab_size}")
        shift_sum, visit_counts, total_rollouts, total_positions = _aggregate_shift(
            vocab_size=runtime_vocab_size,
            worker_output_files=worker_output_files,
        )

    if total_rollouts <= 0:
        raise ValueError("No rollouts contributed any sampled positions (N = 0).")
    if total_rollouts != scored["rollouts_used"]:
        raise RuntimeError(
            f"Rollout count mismatch: aggregated {total_rollouts} != reported {scored['rollouts_used']}"
        )

    total_visits = int(visit_counts.sum())
    if total_visits != total_positions:
        raise RuntimeError(
            f"Visit-count aggregation mismatch: total_visits={total_visits} sum_sampled_positions={total_positions}"
        )

    # Per-token mean over the sampled positions where each token was the realized
    # token. Tokens never visited as a realized token stay at 0.
    visited_mask = visit_counts > 0
    shift_vector = np.zeros((runtime_vocab_size,), dtype=np.float64)
    shift_vector[visited_mask] = shift_sum[visited_mask] / visit_counts[visited_mask].astype(np.float64)
    shift_vector = shift_vector.astype(np.float32, copy=False)
    if not np.isfinite(shift_vector).all():
        raise RuntimeError("logprob-shift vector contains non-finite values.")

    num_tokens_visited = int(visited_mask.sum())
    output_tensor = torch.from_numpy(np.ascontiguousarray(shift_vector)).to(torch.float32)
    torch.save(output_tensor, output_pt)

    metadata = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl_path": str(input_jsonl),
        "bias_pt_path": str(resolved["bias_pt"]),
        "split_yaml_path": split_yaml_path,
        "output_pt_path": str(output_pt),
        "model_name_or_path": str(resolved["model_name"]),
        "trust_remote_code": bool(resolved["trust_remote_code"]),
        "apply_chat_template": bool(resolved["apply_chat_template"]),
        "prompt_add_special_tokens": bool(special_tokens_for(resolved["apply_chat_template"])),
        "prompt_length_check": (
            "verified" if input_jsonl_has_prompt_num_tokens(input_jsonl) else "skipped_legacy"
        ),
        "exact_token_ids_check": (
            "verified" if input_jsonl_has_exact_token_ids(input_jsonl) else "skipped_legacy"
        ),
        "devices": list(devices),
        "dtype": str(resolved["dtype_name"]),
        "seed": int(resolved["seed"]),
        "num_sampled_positions_per_trajectory": int(resolved["num_sampled_positions"]),
        "position_chunk": int(resolved["position_chunk"]),
        "max_rows": int(resolved["max_rows"]),
        "batch_size_per_worker": int(resolved["batch_size"]),
        "min_effective_batch_size_per_worker_used": int(scored.get("min_batch_size_used", resolved["batch_size"])),
        "progress_log_every_rows": int(resolved["progress_log_every"]),
        "vocab_size": int(runtime_vocab_size),
        "bias_raw_length": int(scored.get("bias_raw_length", 0)),
        "bias_zero_padded": bool(scored.get("bias_padded", False)),
        "num_rollouts_n": int(total_rollouts),
        "rows_seen_before_filter": int(shard_meta["rows_seen_before_filter"]),
        "rows_seen_after_filter": int(shard_meta["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(shard_meta["rows_filtered_by_valid_split"]),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "rows_processed": int(scored["rows_processed"]),
        "rows_skipped_empty_trajectory": int(scored["rows_skipped_empty"]),
        "sum_sampled_positions": int(total_positions),
        "num_tokens_visited": int(num_tokens_visited),
        "unvisited_tokens_fill_value": 0.0,
        "shift_min_over_visited": (
            float(np.min(shift_vector[visited_mask])) if num_tokens_visited > 0 else 0.0
        ),
        "shift_max_over_visited": (
            float(np.max(shift_vector[visited_mask])) if num_tokens_visited > 0 else 0.0
        ),
        "shift_mean_over_visited": (
            float(np.mean(shift_vector[visited_mask])) if num_tokens_visited > 0 else 0.0
        ),
        "value_domain": "logprob_shift_realized_token_mean",
        "formula": (
            "S_hat[a] = mean over sampled positions t with realized token y_t == a of "
            "[log softmax(z_t + bias)[a] - log softmax(z_t)[a]]; "
            "tokens never realized are 0"
        ),
        "runtime_sec": float(time.time() - started),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved logprob-shift vector to %s", output_pt)
    log.info("Saved metadata to %s", metadata_path)
    log.info(
        "N (rollouts) = %d, sum_sampled_positions = %d, tokens_visited = %d",
        total_rollouts,
        total_positions,
        num_tokens_visited,
    )

    print(f"output: {output_pt}")
    print(f"metadata: {metadata_path}")
    print(f"num_rollouts_n: {total_rollouts}")
    print(f"sum_sampled_positions: {total_positions}")
    print(f"num_tokens_visited: {num_tokens_visited}")


if __name__ == "__main__":
    main()
