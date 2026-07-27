#!/usr/bin/env python3
r"""Compute per-example token mass matrix M from confirmatory JSONL.

For each retained row i and token y:
  M[i, y] = sum_{p in sampled_positions(i)} 1{tok_p = y} / pi0(y | prefix_p)

Rows mapped to the YAML valid split are always excluded.
Output is a float32 sparse CSR tensor with shape [N, vocab_size], where N is
the number of retained rows after filtering.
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
from confirmatory_row_utils import (  # noqa: E402
    EPS,
    ROW_PAYLOAD_KEY,
    _extract_gen_ids,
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
from model_load_utils import load_causal_lm  # noqa: E402
from prompt_encoding import encode_prompt_ids, special_tokens_for  # noqa: E402
from vocab_size_utils import infer_vocab_size_from_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "ips_matrix"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
ROW_COMPACT_INDEX_KEY = "__compact_row_index__"

# Warn at most once per worker process when a dataset predates prompt_num_tokens
# and the prompt-length drift check has to be skipped.
_WARNED_MISSING_PROMPT_LEN = False
# Warn at most once per worker process when a dataset predates the per-row
# apply_chat_template flag and the template-consistency check has to be skipped.
_WARNED_MISSING_APPLY_CHAT_TEMPLATE = False
# Warn at most once per worker process when a dataset predates the per-row
# exact_token_ids flag and the exact-token provenance check has to be skipped.
_WARNED_MISSING_EXACT_TOKEN_IDS = False


@dataclass
class RowMassWorkItem:
    compact_row_index: int
    prompt_text: str
    gen_ids: list[int]
    sampled_positions: list[int]
    # Prompt token count recorded at generation time (None for legacy datasets).
    prompt_num_tokens: int | None = None
    # Whether the chat template was applied at generation time (None for legacy
    # datasets). Must match the scoring flag; enforced in the log-prob pass.
    apply_chat_template: bool | None = None
    # Whether gen_ids are the exact sampled tokens (True) or re-encoded from text
    # (False, e.g. the vLLM backend). None for legacy datasets predating the flag.
    # exact_token_ids=False is rejected by the log-prob pass: pi_0 must be scored
    # for the tokens that were actually sampled.
    exact_token_ids: bool | None = None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute per-example token-mass matrix from confirmatory dataset.")
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Sampled positions per trajectory (P).",
    )
    parser.add_argument("--output-pt", default=None, help="Output .pt path for sparse [N, vocab_size] tensor.")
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


def _sample_positions_ordered(num_tokens: int, *, s: int, seed: int, row_index: int) -> list[int]:
    if num_tokens <= 0:
        return []
    take = min(s, num_tokens)
    if take == num_tokens:
        return list(range(num_tokens))
    row_seed = (int(seed) * 1_000_003 + int(row_index) * 97_409) & 0xFFFFFFFF
    rng = random.Random(row_seed)
    return [int(x) for x in rng.sample(range(num_tokens), take)]


def _build_work_item(
    obj: dict[str, Any], *, compact_row_index: int, seed: int, sampled_positions: int, vocab_size: int | None = None
) -> RowMassWorkItem | None:
    prompt_text = str(obj.get("prompt_text", ""))
    if not prompt_text:
        raise ValueError(f"Missing prompt_text at compact_row_index={compact_row_index}.")
    recorded_prompt_len = obj.get("prompt_num_tokens")
    prompt_num_tokens = int(recorded_prompt_len) if recorded_prompt_len is not None else None
    recorded_apply_chat_template = obj.get("apply_chat_template")
    apply_chat_template = (
        bool(recorded_apply_chat_template) if recorded_apply_chat_template is not None else None
    )
    recorded_exact_token_ids = obj.get("exact_token_ids")
    exact_token_ids = (
        bool(recorded_exact_token_ids) if recorded_exact_token_ids is not None else None
    )
    gen_ids = _extract_gen_ids(obj, row_index=compact_row_index, vocab_size=vocab_size)
    sampled = _sample_positions_ordered(
        len(gen_ids),
        s=sampled_positions,
        seed=seed,
        row_index=compact_row_index,
    )
    if not sampled:
        return None
    return RowMassWorkItem(
        compact_row_index=compact_row_index,
        prompt_text=prompt_text,
        gen_ids=gen_ids,
        sampled_positions=sampled,
        prompt_num_tokens=prompt_num_tokens,
        apply_chat_template=apply_chat_template,
        exact_token_ids=exact_token_ids,
    )


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "IPS_MATRIX_INPUT_JSONL_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "IPS_MATRIX_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "IPS_MATRIX_OUTPUT_PT_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "IPS_MATRIX_NUM_SAMPLED_POSITIONS", 0)
    )
    model_name = args.model_name or get_str(cfg, "MODEL_NAME_OR_PATH", DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, "IPS_MATRIX_SEED", 42)
    batch_size = int(args.batch_size) if args.batch_size is not None else get_int(cfg, "IPS_MATRIX_BATCH_SIZE", 8)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "IPS_MATRIX_MAX_ROWS", 0)
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, "IPS_MATRIX_PROGRESS_LOG_EVERY", 200)
    )
    dtype_name = args.dtype or get_str(cfg, "IPS_MATRIX_DTYPE", "float16") or "float16"
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, "TRUST_REMOTE_CODE", "y") == "y"
    )
    apply_chat_template = get_apply_chat_template(cfg) if cfg else False
    model_backend = get_model_backend(cfg) if cfg else "transformers"
    if model_backend == "openai_api":
        raise ValueError(
            "ips_matrix is not supported with "
            "MODEL_BACKEND='openai_api'. This target requires local forward logits over "
            "the full vocabulary. Use MODEL_BACKEND='transformers' (or vllm with local "
            "HF fallback) for this pipeline."
        )

    cfg_devices_raw = get_str(cfg, "IPS_MATRIX_DEVICES", "").strip() if cfg else ""
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(",") if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ["cuda:0"]

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or IPS_MATRIX_INPUT_JSONL_PATH in config).")
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or IPS_MATRIX_OUTPUT_PT_PATH in config).")
    if sampled_positions <= 0:
        raise ValueError("IPS_MATRIX_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0.")
    if batch_size <= 0:
        raise ValueError("IPS_MATRIX_BATCH_SIZE / --batch-size must be > 0.")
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
        "apply_chat_template": bool(apply_chat_template),
        "model_backend": str(model_backend),
    }


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _output_token_visit_counts_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".token_visit_counts.npz")


def _shard_dataset_with_compact_index(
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

                compact_row_index = rows_seen_after_filter
                worker_idx = compact_row_index % len(shard_paths)
                wrapped = {ROW_COMPACT_INDEX_KEY: compact_row_index, ROW_PAYLOAD_KEY: obj}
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


def _prepare_log_probs_raw_logits(
    *,
    items: list[RowMassWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    apply_chat_template: bool,
) -> tuple[torch.Tensor, list[int]]:
    """Forward the batch of prompt+rollout sequences and return raw float logits.

    Returns ``(logits[B, L, V], prompt_lens)``. Callers that need probabilities
    apply ``log_softmax`` themselves (optionally after adding a bias vector).
    """
    global _WARNED_MISSING_PROMPT_LEN, _WARNED_MISSING_APPLY_CHAT_TEMPLATE
    global _WARNED_MISSING_EXACT_TOKEN_IDS
    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for item in items:
        # pi_0 must be evaluated at the tokens that were actually sampled. Rollouts
        # whose ids were re-encoded from text (e.g. the vLLM backend) are not the
        # sampled tokens, so scoring them would silently mis-estimate pi_0. Fail
        # loudly; legacy datasets predate the flag and only get a one-time warning.
        recorded_exact = item.exact_token_ids
        if recorded_exact is not None:
            if not bool(recorded_exact):
                raise ValueError(
                    "exact_token_ids=False at compact_row_index="
                    f"{item.compact_row_index}: this rollout's token ids were "
                    "re-encoded from text (e.g. the vLLM backend) and are not the "
                    "tokens actually sampled, so pi_0 cannot be estimated for them. "
                    "Regenerate the confirmatory dataset with the transformers "
                    "backend (MODEL_BACKEND=transformers)."
                )
        elif not _WARNED_MISSING_EXACT_TOKEN_IDS:
            _WARNED_MISSING_EXACT_TOKEN_IDS = True
            log.warning(
                "Confirmatory rows do not record exact_token_ids; skipping the "
                "exact-token provenance check. Regenerate the dataset to enable it."
            )
        # A template mismatch changes the prefix the tokens were sampled under, so
        # fail loudly rather than silently mis-estimating pi_0. Legacy datasets
        # predate the per-row flag; skip the check (with a one-time warning).
        recorded_tpl = item.apply_chat_template
        if recorded_tpl is not None:
            if bool(recorded_tpl) != bool(apply_chat_template):
                raise ValueError(
                    "apply_chat_template mismatch at compact_row_index="
                    f"{item.compact_row_index}: dataset row recorded "
                    f"apply_chat_template={bool(recorded_tpl)} but this scoring pass uses "
                    f"apply_chat_template={bool(apply_chat_template)}. Generation and scoring "
                    "must wrap prompts identically (see prompt_encoding.format_prompt)."
                )
        elif not _WARNED_MISSING_APPLY_CHAT_TEMPLATE:
            _WARNED_MISSING_APPLY_CHAT_TEMPLATE = True
            log.warning(
                "Confirmatory rows do not record apply_chat_template; skipping the "
                "template-consistency check. Regenerate the dataset to enable it."
            )
        # Tokenize via the shared helper so the prompt prefix (including any BOS or
        # chat-template headers) is byte-identical to the one the tokens were
        # sampled under at generation time. A raw re-tokenization with the wrong
        # add_special_tokens / template would estimate pi_0 at the wrong prefix.
        prompt_ids = encode_prompt_ids(
            tokenizer, item.prompt_text, apply_chat_template=apply_chat_template
        )
        if not prompt_ids:
            raise ValueError(f"Empty prompt tokenization at compact_row_index={item.compact_row_index}")
        recorded = item.prompt_num_tokens
        if recorded is not None:
            if len(prompt_ids) != int(recorded):
                raise ValueError(
                    "Prompt tokenization drift at compact_row_index="
                    f"{item.compact_row_index}: re-tokenized prompt has {len(prompt_ids)} "
                    f"tokens but the dataset recorded prompt_num_tokens={int(recorded)}. "
                    "Generation and scoring must tokenize prompts identically "
                    "(see prompt_encoding.encode_prompt_ids)."
                )
        elif not _WARNED_MISSING_PROMPT_LEN:
            _WARNED_MISSING_PROMPT_LEN = True
            log.warning(
                "Confirmatory rows do not record prompt_num_tokens; skipping the "
                "prompt-length drift check. Regenerate the dataset to enable it."
            )
        full_ids = prompt_ids + [int(x) for x in item.gen_ids]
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
    return logits.float(), prompt_lens


def _prepare_log_probs(
    *,
    items: list[RowMassWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    apply_chat_template: bool,
) -> tuple[torch.Tensor, list[int]]:
    logits, prompt_lens = _prepare_log_probs_raw_logits(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
        apply_chat_template=apply_chat_template,
    )
    log_probs = torch.log_softmax(logits, dim=-1)
    return log_probs, prompt_lens


def _score_batch_row_mass(
    *,
    items: list[RowMassWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    row_index_accum: list[int],
    token_id_accum: list[int],
    value_accum: list[float],
    apply_chat_template: bool,
) -> tuple[int, int]:
    log_probs, prompt_lens = _prepare_log_probs(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
        apply_chat_template=apply_chat_template,
    )

    used_positions = 0
    clamped_positions = 0
    for i, item in enumerate(items):
        prompt_len = prompt_lens[i]
        batch_vocab_size = int(log_probs.shape[-1])
        for pos0 in item.sampled_positions:
            predictor_pos = prompt_len + pos0 - 1
            if predictor_pos < 0:
                raise ValueError(
                    f"Invalid predictor position at compact_row_index={item.compact_row_index}, sampled_pos={pos0}"
                )
            tok_id = int(item.gen_ids[pos0])
            if tok_id < 0 or tok_id >= batch_vocab_size:
                raise ValueError(
                    f"Token id out of range at compact_row_index={item.compact_row_index}: "
                    f"{tok_id} not in [0, {batch_vocab_size})"
                )
            token_logp = float(log_probs[i, predictor_pos, tok_id].item())
            p0 = math.exp(token_logp)
            if p0 < EPS:
                p0 = EPS
                clamped_positions += 1
            row_index_accum.append(int(item.compact_row_index))
            token_id_accum.append(tok_id)
            value_accum.append(1.0 / p0)
            used_positions += 1

    return used_positions, clamped_positions


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("cuda" in msg and "out of memory" in msg) or "cuda out of memory" in msg


def _worker_score_row_mass(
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

        rows_processed = 0
        rows_skipped_empty = 0
        used_positions = 0
        clamped_positions = 0
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0
        active_batch_size = max(1, int(batch_size))
        min_batch_size_used = active_batch_size

        row_index_accum: list[int] = []
        token_id_accum: list[int] = []
        value_accum: list[float] = []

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
                        "[row_mass worker %d] progress: rows=%d/%d (%.1f%%), used_positions=%d, elapsed=%.1fs",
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
                while len(pending) >= active_batch_size:
                    batch_items = pending[:active_batch_size]
                    while True:
                        try:
                            u, c = _score_batch_row_mass(
                                items=batch_items,
                                tokenizer=tokenizer,
                                model=model,
                                pad_token_id=pad_token_id,
                                device=device,
                                row_index_accum=row_index_accum,
                                token_id_accum=token_id_accum,
                                value_accum=value_accum,
                                apply_chat_template=apply_chat_template,
                            )
                            used_positions += u
                            clamped_positions += c
                            del pending[:active_batch_size]
                            break
                        except Exception as exc:
                            if not _is_cuda_oom_error(exc):
                                raise
                            if active_batch_size <= 1:
                                raise RuntimeError(
                                    f"[row_mass worker {worker_index}] CUDA OOM even at batch_size=1 on {device}"
                                ) from exc
                            prev_batch_size = active_batch_size
                            active_batch_size = max(1, active_batch_size // 2)
                            min_batch_size_used = min(min_batch_size_used, active_batch_size)
                            log.warning(
                                "[row_mass worker %d] CUDA OOM at batch_size=%d on %s; retrying with batch_size=%d",
                                worker_index,
                                prev_batch_size,
                                device,
                                active_batch_size,
                            )
                            if str(device).startswith("cuda:"):
                                torch.cuda.empty_cache()
                            batch_items = pending[:active_batch_size]

        if pending:
            while pending:
                current_take = min(active_batch_size, len(pending))
                batch_items = pending[:current_take]
                while True:
                    try:
                        u, c = _score_batch_row_mass(
                            items=batch_items,
                            tokenizer=tokenizer,
                            model=model,
                            pad_token_id=pad_token_id,
                            device=device,
                            row_index_accum=row_index_accum,
                            token_id_accum=token_id_accum,
                            value_accum=value_accum,
                            apply_chat_template=apply_chat_template,
                        )
                        used_positions += u
                        clamped_positions += c
                        del pending[:current_take]
                        break
                    except Exception as exc:
                        if not _is_cuda_oom_error(exc):
                            raise
                        if active_batch_size <= 1:
                            raise RuntimeError(
                                f"[row_mass worker {worker_index}] CUDA OOM even at batch_size=1 on {device}"
                            ) from exc
                        prev_batch_size = active_batch_size
                        active_batch_size = max(1, active_batch_size // 2)
                        min_batch_size_used = min(min_batch_size_used, active_batch_size)
                        current_take = min(active_batch_size, len(pending))
                        batch_items = pending[:current_take]
                        log.warning(
                            "[row_mass worker %d] CUDA OOM at batch_size=%d on %s; retrying with batch_size=%d",
                            worker_index,
                            prev_batch_size,
                            device,
                            active_batch_size,
                        )
                        if str(device).startswith("cuda:"):
                            torch.cuda.empty_cache()

        np.savez_compressed(
            worker_output_npz,
            row_indices=np.asarray(row_index_accum, dtype=np.int64),
            token_ids=np.asarray(token_id_accum, dtype=np.int32),
            values=np.asarray(value_accum, dtype=np.float64),
        )
        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[row_mass worker %d] done: rows=%d/%d, used_positions=%d, clamped=%d, "
            "effective_batch_size=%d, elapsed=%.1fs",
            worker_index,
            rows_processed,
            expected_rows,
            used_positions,
            clamped_positions,
            min_batch_size_used,
            elapsed_total,
        )

        result_queue.put(
            {
                "status": "ok",
                "worker_index": int(worker_index),
                "rows_processed": int(rows_processed),
                "rows_skipped_empty": int(rows_skipped_empty),
                "used_positions": int(used_positions),
                "clamped_positions": int(clamped_positions),
                "worker_output_npz": str(worker_output_npz),
                "vocab_size": int(runtime_vocab_size),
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


def _run_score_row_mass(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []

    worker_output_files = [p.with_suffix(".contribs.npz") for p in shard_paths]
    for i, device in enumerate(devices):
        p = ctx.Process(
            target=_worker_score_row_mass,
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
    used_positions = 0
    clamped_positions = 0
    runtime_vocab_size: int | None = None
    completed_output_files: list[Path] = []
    min_batch_size_used_global: int | None = None
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get("status") != "ok":
            raise RuntimeError(f"Row-mass worker failed: {msg}")
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        used_positions += int(msg["used_positions"])
        clamped_positions += int(msg["clamped_positions"])
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"Row-mass worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent row-mass worker vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        worker_min_batch = int(msg.get("min_batch_size_used", resolved["batch_size"]))
        if min_batch_size_used_global is None:
            min_batch_size_used_global = worker_min_batch
        else:
            min_batch_size_used_global = min(min_batch_size_used_global, worker_min_batch)
        completed_output_files.append(Path(str(msg["worker_output_npz"])))
        log.info(
            "Row-mass aggregation: completed_workers=%d/%d rows=%d used_positions=%d clamped=%d",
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
        "rows_processed": int(rows_processed),
        "rows_skipped_empty": int(rows_skipped_empty),
        "used_positions": int(used_positions),
        "clamped_positions": int(clamped_positions),
        "worker_output_files": completed_output_files,
        "vocab_size": int(runtime_vocab_size or 0),
        "min_batch_size_used": int(min_batch_size_used_global or int(resolved["batch_size"])),
    }


def _coalesce_row_entries(token_ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if token_ids.size == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float32)
    uniq_tokens, inverse = np.unique(token_ids.astype(np.int32, copy=False), return_inverse=True)
    summed = np.zeros((uniq_tokens.shape[0],), dtype=np.float64)
    np.add.at(summed, inverse, values.astype(np.float64, copy=False))
    return uniq_tokens.astype(np.int64, copy=False), summed.astype(np.float32, copy=False)


def _build_sparse_csr_components(
    *,
    num_rows: int,
    worker_output_files: list[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nnz_per_row = np.zeros((num_rows,), dtype=np.int64)

    for worker_npz in worker_output_files:
        with np.load(worker_npz) as data:
            row_indices = data["row_indices"].astype(np.int64, copy=False)
            token_ids = data["token_ids"]
            values = data["values"]
        if row_indices.size == 0:
            continue
        start = 0
        total = int(row_indices.shape[0])
        while start < total:
            row = int(row_indices[start])
            end = start + 1
            while end < total and int(row_indices[end]) == row:
                end += 1
            uniq_tokens, _ = _coalesce_row_entries(token_ids[start:end], values[start:end])
            nnz_per_row[row] = int(uniq_tokens.shape[0])
            start = end

    crow_indices = np.zeros((num_rows + 1,), dtype=np.int64)
    np.cumsum(nnz_per_row, out=crow_indices[1:])
    total_nnz = int(crow_indices[-1])
    col_indices = np.zeros((total_nnz,), dtype=np.int64)
    values_out = np.zeros((total_nnz,), dtype=np.float32)

    for worker_npz in worker_output_files:
        with np.load(worker_npz) as data:
            row_indices = data["row_indices"].astype(np.int64, copy=False)
            token_ids = data["token_ids"]
            values = data["values"]
        if row_indices.size == 0:
            continue
        start = 0
        total = int(row_indices.shape[0])
        while start < total:
            row = int(row_indices[start])
            end = start + 1
            while end < total and int(row_indices[end]) == row:
                end += 1
            uniq_tokens, summed_values = _coalesce_row_entries(token_ids[start:end], values[start:end])
            dst_start = int(crow_indices[row])
            dst_end = int(crow_indices[row + 1])
            expected = dst_end - dst_start
            if expected != int(uniq_tokens.shape[0]):
                raise RuntimeError(
                    f"CSR row nnz mismatch at row={row}: expected {expected}, got {uniq_tokens.shape[0]}"
                )
            col_indices[dst_start:dst_end] = uniq_tokens
            values_out[dst_start:dst_end] = summed_values
            start = end

    return crow_indices, col_indices, values_out


def _build_token_visit_counts(
    *,
    vocab_size: int,
    worker_output_files: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    visit_counts = np.zeros((vocab_size,), dtype=np.int64)
    for worker_npz in worker_output_files:
        with np.load(worker_npz) as data:
            token_ids = data["token_ids"].astype(np.int64, copy=False)
        if token_ids.size == 0:
            continue
        if int(token_ids.min()) < 0 or int(token_ids.max()) >= vocab_size:
            raise RuntimeError(
                f"Worker token id out of range in {worker_npz}: "
                f"min={int(token_ids.min())} max={int(token_ids.max())} vocab_size={vocab_size}"
            )
        visit_counts += np.bincount(token_ids, minlength=vocab_size).astype(np.int64, copy=False)

    nonzero_token_ids = np.flatnonzero(visit_counts).astype(np.int64, copy=False)
    nonzero_visit_counts = visit_counts[nonzero_token_ids].astype(np.int64, copy=False)
    return nonzero_token_ids, nonzero_visit_counts


def left_multiply_vector_with_sparse_csr(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Compute v @ M for M in sparse CSR layout."""
    if m.layout != torch.sparse_csr:
        raise ValueError(f"Expected sparse CSR matrix, got layout={m.layout}.")
    if v.ndim != 1:
        raise ValueError(f"Expected 1D vector v, got shape={tuple(v.shape)}.")
    if v.shape[0] != m.shape[0]:
        raise ValueError(f"Shape mismatch: v has {v.shape[0]} rows, M has {m.shape[0]} rows.")
    if v.device != m.device:
        raise ValueError(f"Device mismatch: v on {v.device}, M on {m.device}.")

    try:
        return torch.sparse.mm(m.transpose(0, 1), v.unsqueeze(1)).squeeze(1)
    except RuntimeError:
        crow = m.crow_indices()
        cols = m.col_indices()
        vals = m.values()
        row_counts = crow[1:] - crow[:-1]
        row_ids = torch.repeat_interleave(
            torch.arange(m.size(0), device=v.device, dtype=torch.long),
            row_counts.to(torch.long),
        )
        weighted = vals * v[row_ids].to(vals.dtype)
        out = torch.zeros((m.size(1),), device=v.device, dtype=vals.dtype)
        out.index_add_(0, cols.to(torch.long), weighted)
        return out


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
    token_visit_counts_path = _output_token_visit_counts_path(output_pt)
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {input_jsonl}")

    devices = list(resolved["devices"])
    if len(devices) > 1 and not all(d.startswith("cuda:" ) for d in devices):
        raise ValueError(f"Multi-device mode requires CUDA devices, got: {devices}")

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    token_visit_counts_path.parent.mkdir(parents=True, exist_ok=True)
    valid_problem_keys = _load_valid_problem_keys(split_yaml_path)
    log.info(
        "Mandatory valid exclusion active: split_yaml=%s valid_problem_keys=%d",
        split_yaml_path,
        len(valid_problem_keys),
    )

    with tempfile.TemporaryDirectory(prefix="row_mass_shards_") as td:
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
        scored = _run_score_row_mass(
            shard_paths=shard_paths,
            resolved=resolved,
            devices=devices,
            per_worker_rows=per_worker_rows,
        )
        worker_output_files = [Path(p) for p in scored["worker_output_files"]]

        crow_np, col_np, values_np = _build_sparse_csr_components(
            num_rows=rows_seen,
            worker_output_files=worker_output_files,
        )

        runtime_vocab_size = int(scored.get("vocab_size", 0))
        if runtime_vocab_size <= 0:
            raise RuntimeError(f"Invalid runtime vocab size from workers: {runtime_vocab_size}")
        token_ids_nonzero, visit_counts_nonzero = _build_token_visit_counts(
            vocab_size=runtime_vocab_size,
            worker_output_files=worker_output_files,
        )

    sum_sampled_positions = int(scored["used_positions"])
    if sum_sampled_positions <= 0:
        raise ValueError("No sampled positions were processed (sum_n |S_n| = 0).")
    total_token_visits = int(np.sum(visit_counts_nonzero, dtype=np.int64))
    if total_token_visits != sum_sampled_positions:
        raise RuntimeError(
            "Token visit-count aggregation mismatch: "
            f"total_token_visits={total_token_visits} sum_sampled_positions={sum_sampled_positions}"
        )

    nnz = int(values_np.shape[0])
    if nnz <= 0:
        raise ValueError("Sparse CSR matrix has zero nnz; this is unexpected after scoring.")
    if not np.isfinite(values_np).all():
        raise RuntimeError("Row-mass sparse values contain non-finite values.")

    output_tensor = torch.sparse_csr_tensor(
        torch.from_numpy(crow_np),
        torch.from_numpy(col_np),
        torch.from_numpy(values_np),
        size=(rows_seen, runtime_vocab_size),
        dtype=torch.float32,
    )
    torch.save(output_tensor, output_pt)
    np.savez_compressed(
        token_visit_counts_path,
        token_ids=token_ids_nonzero,
        visit_counts=visit_counts_nonzero,
    )

    metadata = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl_path": str(input_jsonl),
        "split_yaml_path": split_yaml_path,
        "output_pt_path": str(output_pt),
        "token_visit_counts_npz_path": str(token_visit_counts_path),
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
        "max_rows": int(resolved["max_rows"]),
        "batch_size_per_worker": int(resolved["batch_size"]),
        "min_effective_batch_size_per_worker_used": int(scored.get("min_batch_size_used", resolved["batch_size"])),
        "progress_log_every_rows": int(resolved["progress_log_every"]),
        "vocab_size": int(runtime_vocab_size),
        "num_rows_matrix_n": int(rows_seen),
        "rows_seen_before_filter": int(shard_meta["rows_seen_before_filter"]),
        "rows_seen_after_filter": int(shard_meta["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(shard_meta["rows_filtered_by_valid_split"]),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "rows_processed": int(scored["rows_processed"]),
        "rows_skipped_empty_trajectory": int(scored["rows_skipped_empty"]),
        "sum_sampled_positions": int(sum_sampled_positions),
        "total_token_visits": int(total_token_visits),
        "num_tokens_visited": int(token_ids_nonzero.shape[0]),
        "clamped_probabilities": int(scored["clamped_positions"]),
        "sparse_layout": "sparse_csr",
        "nnz": int(nnz),
        "density": float(nnz / float(rows_seen * runtime_vocab_size)),
        "index_dtype_crow": str(crow_np.dtype),
        "index_dtype_col": str(col_np.dtype),
        "value_dtype": str(values_np.dtype),
        "nonzero_min": float(np.min(values_np)),
        "nonzero_max": float(np.max(values_np)),
        "nonzero_mean": float(np.mean(values_np)),
        "recommended_v_mul_m": (
            "Use left_multiply_vector_with_sparse_csr(v_cuda, m_cuda) for efficient GPU v@M."
        ),
        "runtime_sec": float(time.time() - started),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved row-mass sparse CSR tensor to %s", output_pt)
    log.info("Saved token visit-count map to %s", token_visit_counts_path)
    log.info("Saved metadata to %s", metadata_path)
    log.info("Sigma_n |S_n| = %d", sum_sampled_positions)

    print(f"output: {output_pt}")
    print(f"token_visit_counts: {token_visit_counts_path}")
    print(f"metadata: {metadata_path}")
    print(f"sum_sampled_positions: {sum_sampled_positions}")


if __name__ == "__main__":
    main()
