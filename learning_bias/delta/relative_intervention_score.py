#!/usr/bin/env python3
r"""Compute the relative intervention score S_phi from confirmatory JSONL and a bias vector.

Let delta_hat be the bias vector and p_0 = softmax(z) the base next-token policy. The
confirmatory rollouts supply a set of decoding contexts h = (x, y_{1:t-1}, t); the
dataset may have been generated under pi_0 or pi_delta (it only supplies contexts).

For each sampled context h a reference distribution nu_h over a reference set K_h is
computed from the BASE-policy logits z, where:

  - full_vocab: K_h = full vocab,    nu_h = softmax(z)
  - top_k:      K_h = top-k tokens,  nu_h = softmax(z) restricted+renormalized on K_h
  - nucleus:    K_h = smallest highest-prob set with cumulative base prob >= top_p,
                nu_h = softmax(z) restricted+renormalized on K_h

The averaged competitor distribution over all sampled positions is

  ref_weight(a) = (1 / sum_i |T_i|) * sum_{i,t} nu_{i,t}(a),

and the output is a configurable pairwise phi-based KL-derived intervention score

  S_phi(y) = sum_a ref_weight(a) * phi(delta_hat(y) - delta_hat(a)).

Under the fixed-bias approximation of the KL-regularized optimum, the pairwise log-odds
improvement of y over a is approximated by delta_hat(y) - delta_hat(a) (the context
constant cancels). Supported phi:

  - identity: phi(u) = u.   S(y) = delta_hat(y) - c_rel with c_rel = <ref_weight, delta>
              (reproduces the original relative-intervention-score exactly).
  - sign:     phi(u) = sign(u).  Rank-style score P(delta_hat(y) > delta_hat(A))
              - P(delta_hat(y) < delta_hat(A)) for A ~ ref_weight; ties contribute 0.
  - tanh:     phi(u) = tanh(u / gamma).  Smooth rank-style score.

For each retained rollout i, |T_i| = min(len(rollout_i), P) positions are sampled.
Rows mapped to the YAML valid split are always excluded.
Output is a float32 1D tensor of shape [vocab_size].

This target mirrors the multi-GPU / sharding / valid-exclusion machinery of
bias_advantage.py; instead of bucketing by realized token, each worker accumulates the
averaged reference distribution ref_weight, and the main process applies phi once.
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
from ips_matrix import (  # noqa: E402
    ROW_COMPACT_INDEX_KEY,
    RowMassWorkItem,
    _build_work_item,
    _is_cuda_oom_error,
    _prepare_log_probs_raw_logits,
    _shard_dataset_with_compact_index,
)
from model_load_utils import load_causal_lm  # noqa: E402
from transform_bias_by_cluster_visits import load_bias_vector  # noqa: E402
from vocab_size_utils import infer_vocab_size_from_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "relative-intervention-score"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
REFERENCE_SET_MODES = ("full_vocab", "top_k", "nucleus")
PHI_FUNCTIONS = ("identity", "sign", "tanh")
PHI_VOCAB_CHUNK_DEFAULT = 1024


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the relative intervention score S_rel = delta_hat - c_rel from a confirmatory dataset."
    )
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument("--bias-pt", default=None, help="Path to bias vector (.pt), tensor or dict with delta/bias.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Sampled positions per trajectory (P).",
    )
    parser.add_argument("--output-pt", default=None, help="Output .pt path for the [vocab_size] S_rel vector.")
    parser.add_argument(
        "--reference-set-mode",
        default=None,
        choices=list(REFERENCE_SET_MODES),
        help="Reference set K_h and weights nu_h used for the per-context expected delta.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Top-k size for reference-set-mode=top_k.")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus threshold for reference-set-mode=nucleus.")
    parser.add_argument(
        "--phi-function",
        default=None,
        choices=list(PHI_FUNCTIONS),
        help="Pairwise phi applied to delta_hat(y) - delta_hat(a): identity|sign|tanh.",
    )
    parser.add_argument(
        "--phi-gamma",
        type=float,
        default=None,
        help="Temperature gamma for phi=tanh (must be > 0).",
    )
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
        help="Sampled positions processed per softmax slice (0 = all positions in a batch at once).",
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

    input_jsonl = args.input_jsonl or get_str(cfg, "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH", "")
    bias_pt = args.bias_pt or get_str(cfg, "REL_INTERVENTION_SCORE_BIAS_PT_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS", 0)
    )
    reference_set_mode = (
        args.reference_set_mode
        or get_str(cfg, "REL_INTERVENTION_SCORE_REFERENCE_SET_MODE", "full_vocab")
        or "full_vocab"
    )
    top_k = int(args.top_k) if args.top_k is not None else get_int(cfg, "REL_INTERVENTION_SCORE_TOP_K", 50)
    top_p = (
        float(args.top_p)
        if args.top_p is not None
        else float(get_str(cfg, "REL_INTERVENTION_SCORE_TOP_P", "0.9") or "0.9")
    )
    phi_function = (
        args.phi_function
        or get_str(cfg, "REL_INTERVENTION_SCORE_PHI_FUNCTION", "identity")
        or "identity"
    )
    phi_gamma = (
        float(args.phi_gamma)
        if args.phi_gamma is not None
        else float(get_str(cfg, "REL_INTERVENTION_SCORE_PHI_GAMMA", "0.01") or "0.01")
    )
    model_name = args.model_name or get_str(cfg, "MODEL_NAME_OR_PATH", DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, "REL_INTERVENTION_SCORE_SEED", 42)
    batch_size = (
        int(args.batch_size) if args.batch_size is not None else get_int(cfg, "REL_INTERVENTION_SCORE_BATCH_SIZE", 8)
    )
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "REL_INTERVENTION_SCORE_MAX_ROWS", 0)
    position_chunk = (
        int(args.position_chunk)
        if args.position_chunk is not None
        else get_int(cfg, "REL_INTERVENTION_SCORE_POSITION_CHUNK", 0)
    )
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, "REL_INTERVENTION_SCORE_PROGRESS_LOG_EVERY", 200)
    )
    dtype_name = args.dtype or get_str(cfg, "REL_INTERVENTION_SCORE_DTYPE", "float16") or "float16"
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, "TRUST_REMOTE_CODE", "y") == "y"
    )
    model_backend = get_model_backend(cfg) if cfg else "transformers"
    if model_backend == "openai_api":
        raise ValueError(
            "relative-intervention-score is not supported with "
            "MODEL_BACKEND='openai_api'. This target requires local forward logits over "
            "the full vocabulary. Use MODEL_BACKEND='transformers' (or vllm with local "
            "HF fallback) for this pipeline."
        )

    cfg_devices_raw = get_str(cfg, "REL_INTERVENTION_SCORE_DEVICES", "").strip() if cfg else ""
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(",") if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ["cuda:0"]

    if not input_jsonl:
        raise ValueError(
            "Missing input JSONL path (use --input-jsonl or REL_INTERVENTION_SCORE_INPUT_JSONL_PATH in config)."
        )
    if not bias_pt:
        raise ValueError(
            "Missing bias vector path (use --bias-pt or REL_INTERVENTION_SCORE_BIAS_PT_PATH in config)."
        )
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError(
            "Missing output path (use --output-pt or REL_INTERVENTION_SCORE_OUTPUT_PT_PATH in config)."
        )
    if sampled_positions <= 0:
        raise ValueError("REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0.")
    if batch_size <= 0:
        raise ValueError("REL_INTERVENTION_SCORE_BATCH_SIZE / --batch-size must be > 0.")
    if reference_set_mode not in REFERENCE_SET_MODES:
        raise ValueError(
            f"--reference-set-mode must be one of {REFERENCE_SET_MODES}, got {reference_set_mode!r}."
        )
    if reference_set_mode == "top_k" and top_k <= 0:
        raise ValueError("REL_INTERVENTION_SCORE_TOP_K / --top-k must be > 0 for reference-set-mode=top_k.")
    if reference_set_mode == "nucleus" and not (0.0 < top_p <= 1.0):
        raise ValueError("REL_INTERVENTION_SCORE_TOP_P / --top-p must be in (0, 1] for reference-set-mode=nucleus.")
    if phi_function not in PHI_FUNCTIONS:
        raise ValueError(
            f"--phi-function must be one of {PHI_FUNCTIONS}, got {phi_function!r}."
        )
    if phi_function == "tanh" and not (phi_gamma > 0.0):
        raise ValueError("REL_INTERVENTION_SCORE_PHI_GAMMA / --phi-gamma must be > 0 for phi-function=tanh.")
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
        "reference_set_mode": str(reference_set_mode),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "phi_function": str(phi_function),
        "phi_gamma": float(phi_gamma),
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
        "model_backend": str(model_backend),
    }


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _prepare_bias_vector(bias_pt: str, vocab_size: int, device: str | None = None) -> tuple[torch.Tensor, int, bool]:
    """Load the bias vector and align it to the runtime vocab size.

    Shorter vectors are zero-padded (consistent with BiasLogitsProcessor); longer
    vectors are an error. Returns (bias_float32, raw_length, padded). When ``device``
    is None the tensor stays on CPU (used by the main process for the final
    S_rel = delta_hat - c_rel transform).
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
    if device is not None:
        bias = bias.to(device)
    return bias, raw_length, padded


def _reference_expected_delta(
    sel_logits: torch.Tensor,
    delta_row: torch.Tensor,
    reference_set_mode: str,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Compute the per-context expected delta m(h) for a batch of sampled contexts.

    ``sel_logits`` has shape [num_positions, vocab_size]; ``delta_row`` has shape
    [vocab_size]. Returns a [num_positions] tensor of m(h) values.

      - full_vocab: m = < softmax(z), delta >.
      - top_k:      restrict to the top-k tokens under softmax(z), renormalize the base
                    probabilities on that set, then dot with delta on those indices.
      - nucleus:    restrict to the smallest highest-probability token set whose
                    cumulative base probability reaches top_p, renormalize, then dot.
    """
    sel_logits = sel_logits.float()
    if reference_set_mode == "full_vocab":
        probs = torch.softmax(sel_logits, dim=-1)
        return torch.matmul(probs, delta_row)

    if reference_set_mode == "top_k":
        vocab_size = int(sel_logits.shape[-1])
        k = min(int(top_k), vocab_size)
        top_logits, top_idx = torch.topk(sel_logits, k, dim=-1)
        nu = torch.softmax(top_logits, dim=-1)
        delta_gathered = delta_row[top_idx]
        return (nu * delta_gathered).sum(dim=-1)

    if reference_set_mode == "nucleus":
        sorted_logits, sorted_idx = torch.sort(sel_logits, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the smallest prefix whose cumulative probability reaches top_p: every
        # position whose predecessor's cumulative prob is still below top_p is in K
        # (so the first token to cross the threshold is included). The top-1 token is
        # always kept.
        keep = cumprobs - sorted_probs < top_p
        keep[..., 0] = True
        kept_probs = sorted_probs * keep.to(sorted_probs.dtype)
        denom = kept_probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(kept_probs.dtype).tiny)
        nu = kept_probs / denom
        delta_gathered = delta_row[sorted_idx]
        return (nu * delta_gathered).sum(dim=-1)

    raise ValueError(f"Unknown reference_set_mode: {reference_set_mode!r}")


def _accumulate_reference_weights(
    sel_logits: torch.Tensor,
    reference_set_mode: str,
    top_k: int,
    top_p: float,
    ref_weight_accum: torch.Tensor,
) -> None:
    """Scatter-add the per-context reference distribution nu into ``ref_weight_accum``.

    ``sel_logits`` has shape [num_positions, vocab_size]; ``ref_weight_accum`` is a
    [vocab_size] float64 tensor updated in place. Each sampled position contributes a
    probability distribution nu_h (summing to 1) over the reference set K_h, computed
    from the BASE-policy logits z:

      - full_vocab: nu_h = softmax(z) over the full vocabulary.
      - top_k:      softmax(z) restricted to the top-k tokens and renormalized.
      - nucleus:    softmax(z) restricted to the smallest highest-probability set whose
                    cumulative base probability reaches top_p, renormalized.
    """
    sel_logits = sel_logits.float()
    if reference_set_mode == "full_vocab":
        probs = torch.softmax(sel_logits, dim=-1)
        ref_weight_accum += probs.sum(dim=0).to(torch.float64)
        return

    if reference_set_mode == "top_k":
        vocab_size = int(sel_logits.shape[-1])
        k = min(int(top_k), vocab_size)
        top_logits, top_idx = torch.topk(sel_logits, k, dim=-1)
        nu = torch.softmax(top_logits, dim=-1)
        ref_weight_accum.index_add_(0, top_idx.reshape(-1), nu.reshape(-1).to(torch.float64))
        return

    if reference_set_mode == "nucleus":
        sorted_logits, sorted_idx = torch.sort(sel_logits, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = cumprobs - sorted_probs < top_p
        keep[..., 0] = True
        kept_probs = sorted_probs * keep.to(sorted_probs.dtype)
        denom = kept_probs.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(kept_probs.dtype).tiny)
        nu = kept_probs / denom
        ref_weight_accum.index_add_(0, sorted_idx.reshape(-1), nu.reshape(-1).to(torch.float64))
        return

    raise ValueError(f"Unknown reference_set_mode: {reference_set_mode!r}")


def _phi_score(
    delta: torch.Tensor,
    ref_weight: torch.Tensor,
    phi_function: str,
    phi_gamma: float,
    chunk: int = 0,
) -> torch.Tensor:
    r"""Compute S_phi(y) = sum_a ref_weight(a) * phi(delta(y) - delta(a)).

    ``delta`` and ``ref_weight`` are 1D [vocab_size] tensors; ``ref_weight`` is the
    averaged competitor distribution (normalized to sum ~1). Returns a float32
    [vocab_size] tensor.

      - identity: phi(u) = u. Uses the closed form S = delta - <ref_weight, delta>.
      - sign:     phi(u) = sign(u). S(y) = W(delta(a) < delta(y)) - W(delta(a) > delta(y));
                  equal values (ties, including y itself) contribute 0. Computed by
                  sorting delta and grouping equal values with cumulative ref weights.
      - tanh:     phi(u) = tanh(u / gamma). Computed in vocabulary chunks over y with
                  zero-weight competitors dropped, never materializing a [V, V] matrix.
    """
    delta = delta.to(torch.float64)
    ref_weight = ref_weight.to(torch.float64)
    vocab_size = int(delta.shape[0])

    if phi_function == "identity":
        c_rel = torch.dot(ref_weight, delta)
        return (delta - c_rel).to(torch.float32)

    if phi_function == "sign":
        sorted_vals, order = torch.sort(delta)
        sorted_w = ref_weight[order]
        csum = torch.cumsum(sorted_w, dim=0)
        total = csum[-1] if vocab_size > 0 else torch.zeros((), dtype=torch.float64)
        _, inverse, counts = torch.unique_consecutive(
            sorted_vals, return_inverse=True, return_counts=True
        )
        group_end = torch.cumsum(counts, dim=0) - 1
        group_start = group_end - counts + 1
        weight_less = csum[group_start] - sorted_w[group_start]  # strictly-less weight
        weight_le = csum[group_end]  # <= value weight
        weight_greater = total - weight_le
        s_group = weight_less - weight_greater
        s_sorted = s_group[inverse]
        s = torch.empty(vocab_size, dtype=torch.float64)
        s[order] = s_sorted
        return s.to(torch.float32)

    if phi_function == "tanh":
        if not (phi_gamma > 0.0):
            raise ValueError("phi_gamma must be > 0 for phi-function=tanh.")
        nz = ref_weight != 0
        delta_nz = delta[nz]
        weight_nz = ref_weight[nz]
        step = int(chunk) if int(chunk) > 0 else PHI_VOCAB_CHUNK_DEFAULT
        out = torch.empty(vocab_size, dtype=torch.float64)
        if delta_nz.numel() == 0:
            out.zero_()
            return out.to(torch.float32)
        for start in range(0, vocab_size, step):
            end = min(start + step, vocab_size)
            diff = (delta[start:end].unsqueeze(1) - delta_nz.unsqueeze(0)) / phi_gamma
            out[start:end] = torch.matmul(torch.tanh(diff), weight_nz)
        return out.to(torch.float32)

    raise ValueError(f"Unknown phi_function: {phi_function!r}")


def _accumulate_batch_relative(
    *,
    items: list[RowMassWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    reference_set_mode: str,
    top_k: int,
    top_p: float,
    position_chunk: int,
    ref_weight_accum: torch.Tensor,
) -> tuple[int, int]:
    """Accumulate the averaged competitor distribution for a batch.

    For each sampled position with history ``h`` the base-policy reference distribution
    ``nu_h`` over the reference set K_h (the bias is NOT added to the logits) is scatter-
    added into ``ref_weight_accum`` (a [vocab_size] float64 tensor, updated in place). No
    per-realized-token bucketing is done; the competitor weights are pooled globally.

    Returns (rollouts_used, positions_used).
    """
    logits, prompt_lens = _prepare_log_probs_raw_logits(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
    )

    # Gather predictor positions for every sampled position (no realized token needed).
    flat_batch_idx: list[int] = []
    flat_pos_idx: list[int] = []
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
            flat_batch_idx.append(i)
            flat_pos_idx.append(predictor_pos)
            positions_used += 1

    if not flat_pos_idx:
        return rollouts_used, positions_used

    batch_index = torch.tensor(flat_batch_idx, dtype=torch.long, device=device)
    pos_index = torch.tensor(flat_pos_idx, dtype=torch.long, device=device)

    total_positions = int(pos_index.shape[0])
    chunk = total_positions if position_chunk <= 0 else int(position_chunk)
    for start in range(0, total_positions, chunk):
        end = min(start + chunk, total_positions)
        sel_logits = logits[batch_index[start:end], pos_index[start:end], :]
        _accumulate_reference_weights(sel_logits, reference_set_mode, top_k, top_p, ref_weight_accum)

    return rollouts_used, positions_used


def _worker_score_relative(
    *,
    worker_index: int,
    shard_path: str,
    device: str,
    model_name: str,
    trust_remote_code: bool,
    bias_pt: str,
    batch_size: int,
    sampled_positions: int,
    reference_set_mode: str,
    top_k: int,
    top_p: float,
    position_chunk: int,
    seed: int,
    dtype_name: str,
    model_backend: str,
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
        # delta is loaded only to report bias raw length / padding; phi is applied in main.
        _delta, bias_raw_length, bias_padded = _prepare_bias_vector(bias_pt, runtime_vocab_size, device)

        ref_weight_accum = torch.zeros(runtime_vocab_size, dtype=torch.float64, device=device)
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
                    r, u = _accumulate_batch_relative(
                        items=batch_items,
                        tokenizer=tokenizer,
                        model=model,
                        pad_token_id=pad_token_id,
                        device=device,
                        reference_set_mode=reference_set_mode,
                        top_k=top_k,
                        top_p=top_p,
                        position_chunk=position_chunk,
                        ref_weight_accum=ref_weight_accum,
                    )
                    rollouts_used += r
                    used_positions += u
                    return
                except Exception as exc:
                    if not _is_cuda_oom_error(exc):
                        raise
                    if len(batch_items) <= 1:
                        raise RuntimeError(
                            f"[relative_intervention_score worker {worker_index}] CUDA OOM even at batch_size=1 on {device}"
                        ) from exc
                    prev = len(batch_items)
                    new_size = max(1, len(batch_items) // 2)
                    active_batch_size = min(active_batch_size, new_size)
                    min_batch_size_used = min(min_batch_size_used, active_batch_size)
                    log.warning(
                        "[relative_intervention_score worker %d] CUDA OOM at batch_size=%d on %s; retrying with batch_size=%d",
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
                        "[relative_intervention_score worker %d] progress: rows=%d/%d (%.1f%%), rollouts_used=%d, "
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
            ref_weight=ref_weight_accum.detach().cpu().numpy().astype(np.float64, copy=False),
            count=np.asarray([used_positions], dtype=np.int64),
            n_rollouts=np.asarray([rollouts_used], dtype=np.int64),
            used_positions=np.asarray([used_positions], dtype=np.int64),
        )
        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            "[relative_intervention_score worker %d] done: rows=%d/%d, rollouts_used=%d, used_positions=%d, "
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


def _run_score_relative(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []

    worker_output_files = [p.with_suffix(".relscore.npz") for p in shard_paths]
    for i, device in enumerate(devices):
        p = ctx.Process(
            target=_worker_score_relative,
            kwargs={
                "worker_index": i,
                "shard_path": str(shard_paths[i]),
                "device": device,
                "model_name": resolved["model_name"],
                "trust_remote_code": bool(resolved["trust_remote_code"]),
                "bias_pt": str(resolved["bias_pt"]),
                "batch_size": int(resolved["batch_size"]),
                "sampled_positions": int(resolved["num_sampled_positions"]),
                "reference_set_mode": str(resolved["reference_set_mode"]),
                "top_k": int(resolved["top_k"]),
                "top_p": float(resolved["top_p"]),
                "position_chunk": int(resolved["position_chunk"]),
                "seed": int(resolved["seed"]),
                "dtype_name": str(resolved["dtype_name"]),
                "model_backend": str(resolved["model_backend"]),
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
            raise RuntimeError(f"relative-intervention-score worker failed: {msg}")
        rows_processed += int(msg["rows_processed"])
        rows_skipped_empty += int(msg["rows_skipped_empty"])
        rollouts_used += int(msg["rollouts_used"])
        used_positions += int(msg["used_positions"])
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"relative-intervention-score worker returned invalid vocab_size: {msg}")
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
            "relative-intervention-score aggregation: completed_workers=%d/%d rows=%d rollouts_used=%d used_positions=%d",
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


def _aggregate_relative(
    *,
    vocab_size: int,
    worker_output_files: list[Path],
) -> tuple[np.ndarray, int, int, int]:
    ref_weight = np.zeros((vocab_size,), dtype=np.float64)
    count = 0
    total_rollouts = 0
    total_positions = 0
    for worker_npz in worker_output_files:
        with np.load(worker_npz) as data:
            worker_ref = data["ref_weight"].astype(np.float64, copy=False)
            if worker_ref.shape[0] != vocab_size:
                raise RuntimeError(
                    f"Worker ref_weight vector length {worker_ref.shape[0]} != vocab_size {vocab_size}"
                )
            ref_weight += worker_ref
            count += int(data["count"][0])
            total_rollouts += int(data["n_rollouts"][0])
            total_positions += int(data["used_positions"][0])
    return ref_weight, count, total_rollouts, total_positions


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

    with tempfile.TemporaryDirectory(prefix="relative_intervention_score_shards_") as td:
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
        scored = _run_score_relative(
            shard_paths=shard_paths,
            resolved=resolved,
            devices=devices,
            per_worker_rows=per_worker_rows,
        )
        worker_output_files = [Path(p) for p in scored["worker_output_files"]]

        runtime_vocab_size = int(scored.get("vocab_size", 0))
        if runtime_vocab_size <= 0:
            raise RuntimeError(f"Invalid runtime vocab size from workers: {runtime_vocab_size}")
        ref_weight_sum, count_positions, total_rollouts, total_positions = _aggregate_relative(
            vocab_size=runtime_vocab_size,
            worker_output_files=worker_output_files,
        )

    if total_rollouts <= 0:
        raise ValueError("No rollouts contributed any sampled positions (N = 0).")
    if total_rollouts != scored["rollouts_used"]:
        raise RuntimeError(
            f"Rollout count mismatch: aggregated {total_rollouts} != reported {scored['rollouts_used']}"
        )
    if count_positions != total_positions:
        raise RuntimeError(
            f"Count aggregation mismatch: count={count_positions} sum_sampled_positions={total_positions}"
        )
    if count_positions <= 0:
        raise ValueError("No sampled positions contributed to the reference distribution (count = 0).")

    phi_function = str(resolved["phi_function"])
    phi_gamma = float(resolved["phi_gamma"])

    # Averaged competitor distribution: ref_weight(a) = (1/sum_i |T_i|) * sum_{i,t} nu_{i,t}(a).
    ref_weight_np = (ref_weight_sum / float(count_positions)).astype(np.float64, copy=False)

    # Load delta_hat aligned to the runtime vocab for the final pairwise transform.
    delta_full, bias_raw_length, bias_padded = _prepare_bias_vector(
        str(resolved["bias_pt"]), runtime_vocab_size, device=None
    )
    delta_t = delta_full.detach().cpu().to(torch.float64)
    ref_weight_t = torch.from_numpy(np.ascontiguousarray(ref_weight_np)).to(torch.float64)

    # S_phi(y) = sum_a ref_weight(a) * phi(delta_hat(y) - delta_hat(a)).
    score_t = _phi_score(delta_t, ref_weight_t, phi_function, phi_gamma, chunk=int(resolved["position_chunk"]))
    s_score = score_t.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(s_score).all():
        raise RuntimeError("relative-intervention-score vector contains non-finite values.")

    output_tensor = torch.from_numpy(np.ascontiguousarray(s_score)).to(torch.float32)
    torch.save(output_tensor, output_pt)

    # c_rel = <ref_weight, delta_hat>; only the identity phi reduces to delta - c_rel.
    c_rel_value: float | None = float(torch.dot(ref_weight_t, delta_t).item()) if phi_function == "identity" else None
    reference_weight_sum = float(ref_weight_t.sum().item())
    num_nonzero_reference_tokens = int((ref_weight_np != 0).sum())
    score_num_positive = int((s_score > 0).sum())
    score_num_negative = int((s_score < 0).sum())
    score_num_zero = int((s_score == 0).sum())

    metadata = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl": str(input_jsonl),
        "bias_pt": str(resolved["bias_pt"]),
        "output_pt": str(output_pt),
        "split_yaml_path": split_yaml_path,
        "rows_total": int(shard_meta["rows_seen_before_filter"]),
        "rows_retained": int(shard_meta["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(shard_meta["rows_filtered_by_valid_split"]),
        "total_sampled_positions": int(total_positions),
        "c_rel": c_rel_value,
        "phi_function": phi_function,
        "phi_gamma": phi_gamma,
        "reference_weight_sum": reference_weight_sum,
        "num_nonzero_reference_tokens": num_nonzero_reference_tokens,
        "reference_set_mode": str(resolved["reference_set_mode"]),
        "top_k": int(resolved["top_k"]),
        "top_p": float(resolved["top_p"]),
        "model_name": str(resolved["model_name"]),
        "dtype": str(resolved["dtype_name"]),
        "devices": list(devices),
        "seed": int(resolved["seed"]),
        "max_rows": int(resolved["max_rows"]),
        "num_sampled_positions": int(resolved["num_sampled_positions"]),
        # Extra diagnostics (parity with bias-advantage / logprob-shift).
        "trust_remote_code": bool(resolved["trust_remote_code"]),
        "position_chunk": int(resolved["position_chunk"]),
        "batch_size_per_worker": int(resolved["batch_size"]),
        "min_effective_batch_size_per_worker_used": int(scored.get("min_batch_size_used", resolved["batch_size"])),
        "progress_log_every_rows": int(resolved["progress_log_every"]),
        "vocab_size": int(runtime_vocab_size),
        "bias_raw_length": int(bias_raw_length),
        "bias_zero_padded": bool(bias_padded),
        "num_rollouts_n": int(total_rollouts),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "rows_processed": int(scored["rows_processed"]),
        "rows_skipped_empty_trajectory": int(scored["rows_skipped_empty"]),
        "count_positions": int(count_positions),
        "score_min": float(np.min(s_score)),
        "score_max": float(np.max(s_score)),
        "score_mean": float(np.mean(s_score)),
        "score_num_positive": score_num_positive,
        "score_num_negative": score_num_negative,
        "score_num_zero": score_num_zero,
        # Back-compat aliases for the original identity-only score fields.
        "s_rel_min": float(np.min(s_score)),
        "s_rel_max": float(np.max(s_score)),
        "s_rel_mean": float(np.mean(s_score)),
        "value_domain": "relative_intervention_score",
        "formula": (
            "S_phi(y) = sum_a ref_weight(a) * phi(delta_hat(y) - delta_hat(a)), where "
            "ref_weight(a) = (1 / sum_i |T_i|) * sum_{i,t} nu_{i,t}(a) over the reference set "
            "K_{i,t} (full_vocab|top_k|nucleus) and phi in {identity, sign, tanh}"
        ),
        "runtime_sec": float(time.time() - started),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved relative-intervention-score vector to %s", output_pt)
    log.info("Saved metadata to %s", metadata_path)
    log.info(
        "N (rollouts) = %d, sum_sampled_positions = %d, phi=%s, c_rel = %s",
        total_rollouts,
        total_positions,
        phi_function,
        ("%.6g" % c_rel_value) if c_rel_value is not None else "n/a",
    )

    print(f"output: {output_pt}")
    print(f"metadata: {metadata_path}")
    print(f"num_rollouts_n: {total_rollouts}")
    print(f"total_sampled_positions: {total_positions}")
    print(f"phi_function: {phi_function}")
    print(f"c_rel: {c_rel_value}")


if __name__ == "__main__":
    main()
