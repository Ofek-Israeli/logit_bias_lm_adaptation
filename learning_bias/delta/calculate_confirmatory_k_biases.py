#!/usr/bin/env python3
r"""Compute closed-form k-smoothed logit-bias vectors from confirmatory artifacts.

For every token y in the vocabulary, this target produces two bias values:

  bias_k1(y) = log(k1 + zhat(y))
  bias_k2(y) = log(k2 + zhat(y))

where:

  zhat(y)   = (1 / P_total) * sum_n A[n, y]
            = sum_n w_n * Abar[n, y]
  sigma2(y) = (1 / (1 - sum_n w_n^2)) * sum_n w_n^2 * (Abar[n, y] - zhat(y))^2

  A     = diag(v) @ M
  Abar  = A / P_n          (row-wise division)
  w_n   = P_n / P_total

k1 is the closed-form weighted estimator over a well-supported token subset:

  k1 = ( [m * c]^T (sigma2 / zhat^3) ) / ( [m * c]^T (1 / zhat^2) )

k2 minimizes (over k > 0):

  L(k) = sum_{y in V_+} c(y) * [ log(1 + k/zhat(y))^2 + sigma2(y) / (k + zhat(y))^2 ]

using golden-section search with robust bracket expansion. ratio reports the
fraction of well-supported tokens where k1 / zhat(y) < RATIO_DELTA.

Saved .pt outputs are 1D float32 tensors directly accepted by
eval-closed-form-cp as bias vectors.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    _coerce_bool,
    _extract_gen_ids,
    _normalize_variant,
    _problem_key_from_row,
)
from config_loader import (  # noqa: E402
    get_designation,
    get_int,
    get_str,
    load_config,
    require_split_yaml_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "calculate_confirmatory_k_biases"

# Tolerance for clamping tiny negative sigma2 caused by floating-point roundoff.
SIGMA2_NEGATIVE_TOLERANCE = 1e-12
# Golden ratio constant used by golden-section search.
_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0
DEBUG_K_REFERENCE = 0.05248


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute closed-form k-smoothed logit-bias vectors from confirmatory artifacts."
    )
    parser.add_argument("--p-ns-json", default=None, help="Path to p_ns.json (P_n / P_total / rows_seen_after_filter).")
    parser.add_argument("--token-mass-pt", default=None, help="Path to sparse [N, |V|] M tensor (.pt).")
    parser.add_argument("--row-vector-pt", default=None, help="Path to [N] row vector v(tau) tensor (.pt).")
    parser.add_argument("--split-yaml-path", default=None, help="Path to split YAML defining the validation subset.")
    parser.add_argument("--confirmatory-jsonl", default=None, help="Path to confirmatory JSONL containing rollout rows.")
    parser.add_argument("--validation-split-key", default=None, help="Validation subset key in the split YAML.")
    parser.add_argument("--well-supported-n0", type=int, default=None, help="Threshold N0 for well-supported tokens.")
    parser.add_argument("--z-epsilon", type=float, default=None, help="Strictly positive lower bound on zhat for support.")
    parser.add_argument("--ratio-delta", type=float, default=None, help="Threshold delta in the ratio formula.")
    parser.add_argument("--output-k1-bias-pt", default=None, help="Output .pt path for log(k1 + zhat).")
    parser.add_argument("--output-k2-bias-pt", default=None, help="Output .pt path for log(k2 + zhat).")
    parser.add_argument("--output-metadata-json", default=None, help="Optional metadata JSON output path.")
    parser.add_argument("--validation-sample-seed", type=int, default=None, help="Deterministic validation sampling seed.")
    parser.add_argument("--extra-token-mask-pt", default=None, help="Optional boolean/0-1 mask tensor of shape [|V|].")
    parser.add_argument(
        "--sampled-positions-per-rollout",
        type=int,
        default=None,
        help="Per-validation-row sampled positions cap (s); per-row count is min(s, len(token_ids)).",
    )
    parser.add_argument("--k2-golden-tol", type=float, default=None, help="Relative tolerance for golden-section search.")
    parser.add_argument("--k2-golden-max-iters", type=int, default=None, help="Max iterations for golden-section search.")
    parser.add_argument(
        "--k2-initial-upper",
        default=None,
        help="Optional explicit initial upper bracket for k2 (empty = auto).",
    )
    parser.add_argument(
        "--k2-max-bracket-expansions",
        type=int,
        default=None,
        help="Max geometric expansions when bracketing k2.",
    )
    parser.add_argument(
        "--compute-dtype",
        default=None,
        choices=["float32", "float64"],
        help="Compute dtype for reductions.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help='Device for sparse reductions (e.g., "cpu" or "cuda:0").',
    )
    parser.add_argument(
        "--debug-variance-scale",
        default=None,
        help="Enable verbose zhat/sigma2/k scale diagnostics (true/false).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def _resolve_compute_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported COMPUTE_DTYPE: {name!r}; expected 'float32' or 'float64'.")


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    p_ns_json = args.p_ns_json or get_str(cfg, "K_BIASES_P_NS_JSON_PATH", "")
    token_mass_pt = args.token_mass_pt or get_str(cfg, "K_BIASES_TOKEN_MASS_PT_PATH", "")
    row_vector_pt = args.row_vector_pt or get_str(cfg, "K_BIASES_ROW_VECTOR_PT_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "K_BIASES_SPLIT_YAML_PATH", "")
    confirmatory_jsonl = args.confirmatory_jsonl or get_str(cfg, "K_BIASES_CONFIRMATORY_JSONL_PATH", "")
    validation_split_key = (
        args.validation_split_key
        or get_str(cfg, "K_BIASES_VALIDATION_SPLIT_KEY", "valid")
        or "valid"
    )
    output_k1_bias_pt = args.output_k1_bias_pt or get_str(cfg, "K_BIASES_OUTPUT_K1_BIAS_PT_PATH", "")
    output_k2_bias_pt = args.output_k2_bias_pt or get_str(cfg, "K_BIASES_OUTPUT_K2_BIAS_PT_PATH", "")
    output_metadata_json = args.output_metadata_json or get_str(cfg, "K_BIASES_OUTPUT_METADATA_JSON_PATH", "")
    extra_token_mask_pt = args.extra_token_mask_pt or get_str(cfg, "K_BIASES_EXTRA_TOKEN_MASK_PT_PATH", "")

    well_supported_n0 = (
        int(args.well_supported_n0)
        if args.well_supported_n0 is not None
        else get_int(cfg, "K_BIASES_WELL_SUPPORTED_N0", 0)
    )
    z_epsilon = (
        float(args.z_epsilon)
        if args.z_epsilon is not None
        else float(get_str(cfg, "K_BIASES_Z_EPSILON", "1e-12") or "1e-12")
    )
    ratio_delta = (
        float(args.ratio_delta)
        if args.ratio_delta is not None
        else float(get_str(cfg, "K_BIASES_RATIO_DELTA", "0.1") or "0.1")
    )
    validation_sample_seed = (
        int(args.validation_sample_seed)
        if args.validation_sample_seed is not None
        else get_int(cfg, "K_BIASES_VALIDATION_SAMPLE_SEED", 42)
    )
    sampled_positions_per_rollout = (
        int(args.sampled_positions_per_rollout)
        if args.sampled_positions_per_rollout is not None
        else get_int(cfg, "K_BIASES_SAMPLED_POSITIONS_PER_ROLLOUT", 128)
    )

    k2_golden_tol = (
        float(args.k2_golden_tol)
        if args.k2_golden_tol is not None
        else float(get_str(cfg, "K_BIASES_K2_GOLDEN_TOL", "1e-8") or "1e-8")
    )
    k2_golden_max_iters = (
        int(args.k2_golden_max_iters)
        if args.k2_golden_max_iters is not None
        else get_int(cfg, "K_BIASES_K2_GOLDEN_MAX_ITERS", 200)
    )
    k2_initial_upper_raw = args.k2_initial_upper if args.k2_initial_upper is not None else get_str(
        cfg, "K_BIASES_K2_INITIAL_UPPER", ""
    )
    k2_initial_upper = float(k2_initial_upper_raw) if str(k2_initial_upper_raw).strip() else None
    k2_max_bracket_expansions = (
        int(args.k2_max_bracket_expansions)
        if args.k2_max_bracket_expansions is not None
        else get_int(cfg, "K_BIASES_K2_MAX_BRACKET_EXPANSIONS", 60)
    )

    compute_dtype_name = args.compute_dtype or get_str(cfg, "K_BIASES_COMPUTE_DTYPE", "float64") or "float64"
    device = (args.device or get_str(cfg, "K_BIASES_DEVICE", "cpu") or "cpu").strip()
    if args.debug_variance_scale is not None:
        debug_variance_scale = _coerce_bool(args.debug_variance_scale)
    else:
        debug_variance_scale = _coerce_bool(cfg.get("K_BIASES_DEBUG_VARIANCE_SCALE", "n"))

    if not p_ns_json:
        raise ValueError("Missing P_NS_JSON_PATH (use --p-ns-json or K_BIASES_P_NS_JSON_PATH in config).")
    if not token_mass_pt:
        raise ValueError("Missing TOKEN_MASS_PT_PATH (use --token-mass-pt or K_BIASES_TOKEN_MASS_PT_PATH in config).")
    if not row_vector_pt:
        raise ValueError("Missing ROW_VECTOR_PT_PATH (use --row-vector-pt or K_BIASES_ROW_VECTOR_PT_PATH in config).")
    if not confirmatory_jsonl:
        raise ValueError(
            "Missing CONFIRMATORY_JSONL_PATH (use --confirmatory-jsonl or K_BIASES_CONFIRMATORY_JSONL_PATH in config)."
        )
    if not output_k1_bias_pt:
        raise ValueError(
            "Missing OUTPUT_K1_BIAS_PT_PATH (use --output-k1-bias-pt or K_BIASES_OUTPUT_K1_BIAS_PT_PATH in config)."
        )
    if not output_k2_bias_pt:
        raise ValueError(
            "Missing OUTPUT_K2_BIAS_PT_PATH (use --output-k2-bias-pt or K_BIASES_OUTPUT_K2_BIAS_PT_PATH in config)."
        )

    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)

    if well_supported_n0 <= 0:
        raise ValueError(f"WELL_SUPPORTED_N0 must be > 0, got {well_supported_n0}.")
    if not math.isfinite(z_epsilon) or z_epsilon <= 0.0:
        raise ValueError(f"Z_EPSILON must be a finite positive float, got {z_epsilon}.")
    if not math.isfinite(ratio_delta):
        raise ValueError(f"RATIO_DELTA must be finite, got {ratio_delta}.")
    if sampled_positions_per_rollout <= 0:
        raise ValueError(
            f"SAMPLED_POSITIONS_PER_ROLLOUT must be > 0, got {sampled_positions_per_rollout}."
        )
    if k2_golden_tol <= 0.0:
        raise ValueError(f"K2_GOLDEN_TOL must be > 0, got {k2_golden_tol}.")
    if k2_golden_max_iters <= 0:
        raise ValueError(f"K2_GOLDEN_MAX_ITERS must be > 0, got {k2_golden_max_iters}.")
    if k2_max_bracket_expansions <= 0:
        raise ValueError(f"K2_MAX_BRACKET_EXPANSIONS must be > 0, got {k2_max_bracket_expansions}.")
    if k2_initial_upper is not None and (not math.isfinite(k2_initial_upper) or k2_initial_upper <= 0.0):
        raise ValueError(f"K2_INITIAL_UPPER must be a positive finite float when set, got {k2_initial_upper}.")

    return {
        "p_ns_json": str(Path(p_ns_json).expanduser().resolve()),
        "token_mass_pt": str(Path(token_mass_pt).expanduser().resolve()),
        "row_vector_pt": str(Path(row_vector_pt).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "confirmatory_jsonl": str(Path(confirmatory_jsonl).expanduser().resolve()),
        "validation_split_key": str(validation_split_key),
        "well_supported_n0": int(well_supported_n0),
        "z_epsilon": float(z_epsilon),
        "ratio_delta": float(ratio_delta),
        "output_k1_bias_pt": str(Path(output_k1_bias_pt).expanduser().resolve()),
        "output_k2_bias_pt": str(Path(output_k2_bias_pt).expanduser().resolve()),
        "output_metadata_json": (
            str(Path(output_metadata_json).expanduser().resolve()) if output_metadata_json else ""
        ),
        "extra_token_mask_pt": (
            str(Path(extra_token_mask_pt).expanduser().resolve()) if extra_token_mask_pt else ""
        ),
        "validation_sample_seed": int(validation_sample_seed),
        "sampled_positions_per_rollout": int(sampled_positions_per_rollout),
        "k2_golden_tol": float(k2_golden_tol),
        "k2_golden_max_iters": int(k2_golden_max_iters),
        "k2_initial_upper": k2_initial_upper,
        "k2_max_bracket_expansions": int(k2_max_bracket_expansions),
        "compute_dtype_name": str(compute_dtype_name),
        "compute_dtype": _resolve_compute_dtype(compute_dtype_name),
        "device": str(device),
        "debug_variance_scale": bool(debug_variance_scale),
    }


# ---------------------------------------------------------------------------
# Input loaders
# ---------------------------------------------------------------------------


def _load_p_ns_json(path: Path) -> tuple[int, np.ndarray, float, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"P_NS_JSON_PATH not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"P_NS_JSON_PATH must contain a JSON object, got {type(payload).__name__}.")

    # Accept the canonical keys (rows_seen_after_filter / P_n / P_total) as well
    # as the lower-case variants emitted by compute_p_ns_from_confirmatory_dataset.
    missing: list[str] = []
    if "rows_seen_after_filter" in payload:
        n_value = payload["rows_seen_after_filter"]
    else:
        missing.append("rows_seen_after_filter")
        n_value = None

    if "P_n" in payload:
        p_n_value = payload["P_n"]
    elif "p_n" in payload:
        p_n_value = payload["p_n"]
    else:
        missing.append("P_n")
        p_n_value = None

    if "P_total" in payload:
        p_total_value = payload["P_total"]
    elif "p_total" in payload:
        p_total_value = payload["p_total"]
    else:
        missing.append("P_total")
        p_total_value = None

    if missing:
        raise ValueError(
            f"P_NS_JSON_PATH is missing required keys {missing} (path: {path}). Available keys: {list(payload.keys())}"
        )

    try:
        n = int(n_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rows_seen_after_filter must be int, got {n_value!r} in {path}.") from exc
    if n <= 0:
        raise ValueError(f"rows_seen_after_filter must be > 0, got {n}.")

    p_n_array = np.asarray(p_n_value, dtype=np.float64)
    if p_n_array.ndim != 1:
        raise ValueError(f"P_n must be a 1D list/array, got shape={p_n_array.shape} in {path}.")
    if int(p_n_array.shape[0]) != n:
        raise ValueError(
            f"len(P_n)={int(p_n_array.shape[0])} does not match rows_seen_after_filter={n} in {path}."
        )

    p_total = float(p_total_value)
    if not math.isfinite(p_total) or p_total <= 0.0:
        raise ValueError(f"P_total must be a positive finite number, got {p_total} in {path}.")

    sum_p_n = float(p_n_array.sum())
    # Allow a tiny tolerance because p_total may be loaded as float; compute_p_ns writes an int.
    tolerance = max(1e-6, 1e-9 * max(1.0, abs(p_total)))
    if abs(sum_p_n - p_total) > tolerance:
        raise ValueError(
            f"P_total ({p_total}) does not match sum(P_n) ({sum_p_n}) within tolerance {tolerance} in {path}."
        )

    if not np.all(p_n_array > 0.0):
        bad = int(np.argmin(p_n_array))
        raise ValueError(
            f"All P_n entries must be strictly positive. Found P_n[{bad}]={float(p_n_array[bad])} in {path}."
        )
    if not np.all(np.isfinite(p_n_array)):
        raise ValueError(f"P_n contains non-finite values in {path}.")

    return n, p_n_array, p_total, payload


def _load_pt_object(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f".pt file not found: {path}")
    return torch.load(str(path), map_location="cpu", weights_only=False)


def _extract_tensor_from_pt(obj: Any, *, source_path: Path) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        candidates = [v for v in obj.values() if isinstance(v, torch.Tensor)]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"Expected exactly one tensor in dict at {source_path}, found {len(candidates)}. Keys: {list(obj.keys())}"
        )
    raise TypeError(f"Unsupported .pt object type at {source_path}: {type(obj)!r}")


def _load_sparse_matrix_pt(path: Path, *, expected_rows: int) -> torch.Tensor:
    """Load a [N, |V|] sparse matrix and return a coalesced COO tensor."""

    obj = _load_pt_object(path)
    tensor = _extract_tensor_from_pt(obj, source_path=path)
    if tensor.ndim != 2:
        raise ValueError(f"Token-mass matrix must be 2D, got shape={tuple(tensor.shape)} (path: {path}).")
    if int(tensor.shape[0]) != int(expected_rows):
        raise ValueError(
            f"Token-mass matrix row count ({int(tensor.shape[0])}) does not match P_n length ({int(expected_rows)}) "
            f"(path: {path})."
        )

    if tensor.layout == torch.sparse_csr:
        coo = tensor.to_sparse_coo()
    elif tensor.layout == torch.sparse_coo:
        coo = tensor
    elif tensor.layout == torch.strided:
        # Avoid silently consuming a huge dense matrix; densify only tiny tensors.
        n_rows = int(tensor.shape[0])
        n_cols = int(tensor.shape[1])
        if n_rows * n_cols > 10_000_000:
            raise ValueError(
                f"Dense [N, |V|] matrix is too large to safely convert to sparse "
                f"(shape={n_rows}x{n_cols}, path: {path}). "
                "Provide a sparse CSR/COO tensor instead."
            )
        coo = tensor.to_sparse_coo()
    else:
        raise ValueError(
            f"Unsupported token-mass matrix layout {tensor.layout} at {path}; expected sparse_csr, sparse_coo, or strided."
        )

    coo = coo.coalesce()
    if not bool(torch.isfinite(coo.values()).all()):
        raise ValueError(f"Token-mass matrix contains non-finite values (path: {path}).")
    return coo


def _load_row_vector_pt(path: Path, *, expected_length: int) -> torch.Tensor:
    obj = _load_pt_object(path)
    tensor = _extract_tensor_from_pt(obj, source_path=path)
    if tensor.ndim != 1:
        raise ValueError(f"Row vector must be 1D, got shape={tuple(tensor.shape)} (path: {path}).")
    if int(tensor.shape[0]) != int(expected_length):
        raise ValueError(
            f"Row vector length ({int(tensor.shape[0])}) does not match P_n length ({int(expected_length)}) "
            f"(path: {path})."
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Row vector contains non-finite values (path: {path}).")
    return tensor


def _load_extra_token_mask_pt(path: Path | None, *, vocab_size: int) -> np.ndarray | None:
    if path is None:
        return None
    obj = _load_pt_object(path)
    tensor = _extract_tensor_from_pt(obj, source_path=path)
    if tensor.ndim != 1:
        raise ValueError(f"Extra token mask must be 1D, got shape={tuple(tensor.shape)} (path: {path}).")
    if int(tensor.shape[0]) != int(vocab_size):
        raise ValueError(
            f"Extra token mask length ({int(tensor.shape[0])}) does not match vocab_size ({int(vocab_size)}) "
            f"(path: {path})."
        )
    if tensor.dtype == torch.bool:
        arr = tensor.cpu().numpy().astype(bool)
    else:
        np_tensor = tensor.cpu().numpy()
        unique = np.unique(np_tensor)
        for val in unique:
            if val not in (0, 1):
                raise ValueError(
                    f"Extra token mask must be boolean or 0/1, but contains value {val!r} (path: {path})."
                )
        arr = np_tensor.astype(bool)
    return arr


# ---------------------------------------------------------------------------
# Sparse-safe math: zhat and sigma2
# ---------------------------------------------------------------------------


def compute_zhat_and_sigma2_sparse(
    *,
    m_coo: torch.Tensor,
    v: torch.Tensor,
    p_n: torch.Tensor,
    p_total: float,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute zhat and sigma2 without materializing dense A/Abar/Sigma."""

    if m_coo.layout != torch.sparse_coo:
        raise ValueError(f"Expected coalesced COO matrix, got layout={m_coo.layout}.")
    if not m_coo.is_coalesced():
        raise ValueError("Sparse COO matrix must be coalesced before reductions.")
    if v.ndim != 1 or p_n.ndim != 1:
        raise ValueError("Expected 1D row vectors for v and P_n.")
    n = int(m_coo.shape[0])
    vocab_size = int(m_coo.shape[1])
    if int(v.shape[0]) != n or int(p_n.shape[0]) != n:
        raise ValueError(
            f"Vector shapes must equal matrix row count ({n}); got v.shape={tuple(v.shape)}, P_n.shape={tuple(p_n.shape)}."
        )

    indices = m_coo.indices()
    if indices.numel() == 0:
        raise ValueError("Sparse token-mass matrix has zero nonzero entries.")
    rows = indices[0].to(torch.long)
    cols = indices[1].to(torch.long)
    vals = m_coo.values().to(compute_dtype)
    v_c = v.to(compute_dtype)
    p_n_c = p_n.to(compute_dtype)
    p_total_c = torch.tensor(float(p_total), dtype=compute_dtype, device=v_c.device)

    a_vals = vals * v_c[rows]
    b_vals = a_vals / p_n_c[rows]
    w = p_n_c / p_total_c

    zhat = torch.zeros((vocab_size,), dtype=compute_dtype, device=v_c.device)
    zhat.index_add_(0, cols, a_vals / p_total_c)

    w_sq_row = (w * w)[rows]
    term1 = torch.zeros((vocab_size,), dtype=compute_dtype, device=v_c.device)
    term1.index_add_(0, cols, w_sq_row * (b_vals * b_vals))
    term2 = torch.zeros((vocab_size,), dtype=compute_dtype, device=v_c.device)
    term2.index_add_(0, cols, w_sq_row * b_vals)

    sum_w2 = float(torch.dot(w, w).item())
    denom = 1.0 - sum_w2
    if denom <= 0.0:
        raise ValueError(
            f"Variance estimator denominator (1 - sum(w^2)) = {denom} must be > 0. "
            "This typically means P is dominated by a few rows."
        )

    sigma2 = (term1 - 2.0 * zhat * term2 + (zhat * zhat) * float(sum_w2)) / float(denom)

    if not bool(torch.isfinite(zhat).all()):
        raise RuntimeError("zhat contains non-finite values.")
    if not bool(torch.isfinite(sigma2).all()):
        raise RuntimeError("sigma2 contains non-finite values.")

    min_sigma2 = float(sigma2.min().item())
    if min_sigma2 < -SIGMA2_NEGATIVE_TOLERANCE:
        raise RuntimeError(
            f"sigma2 contains materially negative entries (min={min_sigma2:.3e} < "
            f"-{SIGMA2_NEGATIVE_TOLERANCE:.0e}); refusing to clamp."
        )
    if min_sigma2 < 0.0:
        sigma2 = torch.clamp(sigma2, min=0.0)

    return zhat, sigma2, sum_w2


# ---------------------------------------------------------------------------
# Validation token counts c(y)
# ---------------------------------------------------------------------------


def _load_validation_problem_keys(
    *, split_yaml_path: str, requested_key: str
) -> tuple[set[tuple[str, str | None, int]], str]:
    """Parse split YAML and return the requested subset, with fallback to 'validation'."""

    from dataset_subset import parse_split_yaml

    splits = parse_split_yaml(split_yaml_path)
    if requested_key in splits:
        selected_key = requested_key
    elif requested_key == "valid" and "validation" in splits:
        selected_key = "validation"
    elif requested_key == "validation" and "valid" in splits:
        selected_key = "valid"
    else:
        raise ValueError(
            f"Split YAML at {split_yaml_path!r} does not define subset {requested_key!r}. "
            f"Available subsets: {sorted(splits.keys())}"
        )

    keys: set[tuple[str, str | None, int]] = set()
    for hf_split, variant, index in splits[selected_key]:
        keys.add((str(hf_split).strip(), _normalize_variant(variant), int(index)))
    if not keys:
        raise ValueError(
            f"Validation subset {selected_key!r} in {split_yaml_path!r} is empty; cannot compute c(y)."
        )
    return keys, selected_key


def _sample_positions_for_validation(
    *, num_tokens: int, take: int, seed: int, row_index: int
) -> list[int]:
    if num_tokens <= 0:
        return []
    take = min(int(take), int(num_tokens))
    if take <= 0:
        return []
    if take == num_tokens:
        return list(range(num_tokens))
    row_seed = (int(seed) * 1_000_003 + int(row_index) * 97_409) & 0xFFFFFFFF
    rng = random.Random(row_seed)
    return rng.sample(range(num_tokens), take)


def compute_validation_token_counts(
    *,
    confirmatory_jsonl: Path,
    validation_problem_keys: set[tuple[str, str | None, int]],
    vocab_size: int,
    sampled_positions_per_rollout: int,
    validation_sample_seed: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Iterate the confirmatory JSONL, collect c(y) over validation rollouts."""

    counts = np.zeros((vocab_size,), dtype=np.int64)
    rows_seen = 0
    validation_rows_used = 0
    sampled_positions_total = 0

    with confirmatory_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {confirmatory_jsonl}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at line {line_no} in {confirmatory_jsonl}")

            rows_seen += 1
            problem_key = _problem_key_from_row(obj=obj, line_no=line_no, input_jsonl=confirmatory_jsonl)
            if problem_key not in validation_problem_keys:
                continue

            gen_ids = _extract_gen_ids(obj, row_index=validation_rows_used, vocab_size=vocab_size)
            if not gen_ids:
                validation_rows_used += 1
                continue

            sample_count = min(int(sampled_positions_per_rollout), len(gen_ids))
            if sample_count <= 0:
                validation_rows_used += 1
                continue
            positions = _sample_positions_for_validation(
                num_tokens=len(gen_ids),
                take=sample_count,
                seed=validation_sample_seed,
                row_index=validation_rows_used,
            )
            for pos in positions:
                tok_id = int(gen_ids[pos])
                counts[tok_id] += 1
            sampled_positions_total += int(sample_count)
            validation_rows_used += 1

    if validation_rows_used == 0:
        raise ValueError(
            "No validation rows were found in the confirmatory JSONL. "
            f"Check that {confirmatory_jsonl} contains rows whose (hf_split, variant, problem_index) "
            "match the validation subset of the split YAML."
        )
    if sampled_positions_total == 0:
        raise ValueError(
            "Validation rows were found but no token positions were sampled "
            "(generated_token_ids may be empty for all matched rows)."
        )

    stats = {
        "rows_seen": int(rows_seen),
        "validation_rows_used": int(validation_rows_used),
        "sampled_positions_total": int(sampled_positions_total),
    }
    return counts, stats


# ---------------------------------------------------------------------------
# k1 / ratio / k2
# ---------------------------------------------------------------------------


def compute_k1_and_ratio(
    *,
    zhat: torch.Tensor,
    sigma2: torch.Tensor,
    counts: np.ndarray,
    n0: int,
    z_epsilon: float,
    ratio_delta: float,
    extra_mask: np.ndarray | None,
) -> tuple[float, float, np.ndarray, dict[str, int]]:
    """Build the support mask, compute k1 and ratio.

    Returns (k1, ratio, mask, mask_diagnostics).
    """

    vocab_size = int(zhat.shape[0])
    if int(sigma2.shape[0]) != vocab_size:
        raise ValueError("zhat and sigma2 must have equal length.")
    if counts.shape[0] != vocab_size:
        raise ValueError("counts must have length equal to vocab_size.")

    zhat_np = zhat.detach().cpu().to(torch.float64).numpy()
    sigma2_np = sigma2.detach().cpu().to(torch.float64).numpy()

    counts_mask = counts >= int(n0)
    z_mask = zhat_np > float(z_epsilon)
    if extra_mask is None:
        extra_mask_arr = np.ones((vocab_size,), dtype=bool)
    else:
        extra_mask_arr = extra_mask.astype(bool, copy=False)

    mask = counts_mask & z_mask & extra_mask_arr
    diagnostics = {
        "counts_threshold_pass": int(counts_mask.sum()),
        "zhat_threshold_pass": int(z_mask.sum()),
        "extra_mask_pass": int(extra_mask_arr.sum()),
        "well_supported_count": int(mask.sum()),
    }
    if diagnostics["well_supported_count"] == 0:
        raise ValueError(
            "Well-supported token subset is empty. Mask component counts: "
            f"counts>=N0={diagnostics['counts_threshold_pass']}, "
            f"zhat>Z_EPSILON={diagnostics['zhat_threshold_pass']}, "
            f"extra_mask=true={diagnostics['extra_mask_pass']}."
        )

    c_m = counts[mask].astype(np.float64)
    zhat_m = zhat_np[mask]
    sigma2_m = sigma2_np[mask]

    numerator = float(np.sum(c_m * sigma2_m / (zhat_m ** 3)))
    denominator = float(np.sum(c_m / (zhat_m ** 2)))
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ValueError(
            f"k1 denominator (sum c/zhat^2) must be > 0 and finite, got {denominator}."
        )
    k1 = numerator / denominator
    if not math.isfinite(k1):
        raise ValueError(f"k1 is not finite (numerator={numerator}, denominator={denominator}).")
    if k1 <= 0.0:
        raise ValueError(
            f"k1 must be > 0, got {k1}. This indicates sigma2 over the well-supported subset "
            "is non-positive on average."
        )

    ratio_hits = float(np.mean((k1 / zhat_m) < float(ratio_delta)))

    return float(k1), float(ratio_hits), mask, diagnostics


def _k2_objective(
    *,
    k: float,
    c_m: np.ndarray,
    zhat_m: np.ndarray,
    sigma2_m: np.ndarray,
) -> float:
    if not math.isfinite(k):
        return math.inf
    log_term = np.log1p(k / zhat_m)
    var_term = sigma2_m / ((k + zhat_m) ** 2)
    return float(np.sum(c_m * (log_term * log_term + var_term)))


def _safe_finite_quantiles(arr: np.ndarray, quantiles: dict[str, float]) -> dict[str, float | None]:
    finite = np.asarray(arr, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {k: None for k in quantiles}
    return {k: float(np.quantile(finite, q)) for k, q in quantiles.items()}


def _safe_min(arr: np.ndarray) -> float | None:
    finite = np.asarray(arr, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(np.min(finite))


def _safe_max(arr: np.ndarray) -> float | None:
    finite = np.asarray(arr, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(np.max(finite))


def _safe_median(arr: np.ndarray) -> float | None:
    finite = np.asarray(arr, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


def _relative_error(actual: float, reference: float) -> float:
    denom = max(abs(reference), 1e-300)
    return abs(actual - reference) / denom


def debug_variance_scale(
    *,
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    p_n: np.ndarray,
    p_total: float,
    v: np.ndarray,
    zhat: np.ndarray,
    sigma2: np.ndarray,
    mask: np.ndarray,
    counts: np.ndarray,
    sum_w2: float,
    k1: float,
    k2: float,
    k_val_reference: float = DEBUG_K_REFERENCE,
    sampled_columns: int = 64,
) -> dict[str, Any]:
    """Compute and print variance-scale diagnostics for supported tokens."""

    support_cols = np.flatnonzero(mask)
    support_count = int(support_cols.size)
    if support_count <= 0:
        raise ValueError("Cannot debug variance scale when support mask is empty.")

    zhat_m = zhat[mask].astype(np.float64, copy=False)
    sigma2_m = sigma2[mask].astype(np.float64, copy=False)
    c_m = counts[mask].astype(np.float64, copy=False)

    sqrt_sigma2_m = np.sqrt(np.clip(sigma2_m, a_min=0.0, a_max=None))
    sigma2_over_zhat2_m = np.divide(
        sigma2_m,
        np.square(zhat_m),
        out=np.full_like(sigma2_m, np.nan),
        where=zhat_m > 0.0,
    )
    sqrt_sigma2_over_zhat_m = np.divide(
        sqrt_sigma2_m,
        zhat_m,
        out=np.full_like(sqrt_sigma2_m, np.nan),
        where=zhat_m > 0.0,
    )

    zhat_quant = _safe_finite_quantiles(
        zhat_m,
        {"p01": 0.01, "p05": 0.05, "median": 0.5, "p95": 0.95, "p99": 0.99},
    )
    sigma2_quant = _safe_finite_quantiles(
        sigma2_m,
        {"p01": 0.01, "p05": 0.05, "median": 0.5, "p95": 0.95, "p99": 0.99},
    )
    sigma2_over_zhat2_quant = _safe_finite_quantiles(
        sigma2_over_zhat2_m,
        {"min": 0.0, "p05": 0.05, "median": 0.5, "p95": 0.95, "max": 1.0},
    )
    sqrt_sigma2_over_zhat_quant = _safe_finite_quantiles(
        sqrt_sigma2_over_zhat_m,
        {"min": 0.0, "median": 0.5, "max": 1.0},
    )

    objective_k1 = _k2_objective(k=k1, c_m=c_m, zhat_m=zhat_m, sigma2_m=sigma2_m)
    objective_k2 = _k2_objective(k=k2, c_m=c_m, zhat_m=zhat_m, sigma2_m=sigma2_m)
    objective_k_val = _k2_objective(
        k=float(k_val_reference),
        c_m=c_m,
        zhat_m=zhat_m,
        sigma2_m=sigma2_m,
    )
    objective_ratio_kval_to_k2 = (
        float(objective_k_val / objective_k2) if objective_k2 > 0.0 and math.isfinite(objective_k2) else None
    )

    finite_diff_objectives: dict[str, float] = {}
    for k_candidate in (k2 / 10.0, k2 / 3.0, k2, k2 * 3.0, k2 * 10.0, float(k_val_reference)):
        finite_diff_objectives[f"{k_candidate:.12g}"] = _k2_objective(
            k=float(k_candidate),
            c_m=c_m,
            zhat_m=zhat_m,
            sigma2_m=sigma2_m,
        )

    k1_over_zhat_median = float(k1 / np.median(zhat_m))
    k2_over_zhat_median = float(k2 / np.median(zhat_m))
    k_val_over_zhat_median = float(float(k_val_reference) / np.median(zhat_m))

    w = p_n.astype(np.float64, copy=False) / float(p_total)
    w2 = np.square(w)
    denom = 1.0 - float(sum_w2)
    if denom <= 0.0:
        raise ValueError(f"Invalid variance denominator in diagnostics: 1-sum_w2={denom}.")

    sampled_count = min(int(sampled_columns), support_count)
    rng = np.random.default_rng(0)
    sampled_token_cols = support_cols[rng.choice(support_count, size=sampled_count, replace=False)]
    sampled_token_cols = np.asarray(sampled_token_cols, dtype=np.int64)

    a_vals = vals.astype(np.float64, copy=False) * v[rows].astype(np.float64, copy=False)
    b_vals = np.divide(
        a_vals,
        p_n[rows].astype(np.float64, copy=False),
        out=np.zeros_like(a_vals, dtype=np.float64),
        where=p_n[rows] > 0.0,
    )

    in_sample = np.isin(cols, sampled_token_cols)
    rows_sel = rows[in_sample].astype(np.int64, copy=False)
    cols_sel = cols[in_sample].astype(np.int64, copy=False)
    b_sel = b_vals[in_sample].astype(np.float64, copy=False)

    zhat_rel_errors: list[float] = []
    sigma2_rel_errors: list[float] = []
    ratio_impl_over_unweighted: list[float] = []
    ratio_impl_over_weighted_pop: list[float] = []
    ratio_impl_over_mean_est_eq: list[float] = []

    n_rows = int(p_n.shape[0])
    for token_col in sampled_token_cols:
        b_dense = np.zeros((n_rows,), dtype=np.float64)
        token_mask = cols_sel == int(token_col)
        token_rows = rows_sel[token_mask]
        token_b = b_sel[token_mask]
        if token_rows.size:
            np.add.at(b_dense, token_rows, token_b)

        zhat_direct = float(np.dot(w, b_dense))
        sigma2_direct = float(np.dot(w2, np.square(b_dense - zhat[int(token_col)])) / denom)
        zhat_rel_errors.append(_relative_error(float(zhat[int(token_col)]), zhat_direct))
        sigma2_rel_errors.append(_relative_error(float(sigma2[int(token_col)]), sigma2_direct))

        alt_unweighted = float(np.var(b_dense, ddof=1)) if n_rows > 1 else float("nan")
        alt_weighted_pop = float(np.dot(w, np.square(b_dense - zhat_direct)))
        alt_mean_est_eq = alt_unweighted / float(n_rows) if math.isfinite(alt_unweighted) else float("nan")
        impl = float(sigma2[int(token_col)])

        ratio_impl_over_unweighted.append(impl / alt_unweighted if alt_unweighted > 0.0 else float("nan"))
        ratio_impl_over_weighted_pop.append(impl / alt_weighted_pop if alt_weighted_pop > 0.0 else float("nan"))
        ratio_impl_over_mean_est_eq.append(impl / alt_mean_est_eq if alt_mean_est_eq > 0.0 else float("nan"))

    zhat_rel_errors_np = np.asarray(zhat_rel_errors, dtype=np.float64)
    sigma2_rel_errors_np = np.asarray(sigma2_rel_errors, dtype=np.float64)

    diagnostics: dict[str, Any] = {
        "debug_variance_scale": True,
        "support_count": int(support_count),
        "P_total": float(p_total),
        "sum_w2": float(sum_w2),
        "effective_n_from_weights": (float(1.0 / sum_w2) if sum_w2 > 0.0 else None),
        "zhat_min": _safe_min(zhat_m),
        "zhat_p01": zhat_quant["p01"],
        "zhat_p05": zhat_quant["p05"],
        "zhat_median": zhat_quant["median"],
        "zhat_p95": zhat_quant["p95"],
        "zhat_p99": zhat_quant["p99"],
        "zhat_max": _safe_max(zhat_m),
        "sigma2_min": _safe_min(sigma2_m),
        "sigma2_p01": sigma2_quant["p01"],
        "sigma2_p05": sigma2_quant["p05"],
        "sigma2_median": sigma2_quant["median"],
        "sigma2_p95": sigma2_quant["p95"],
        "sigma2_p99": sigma2_quant["p99"],
        "sigma2_max": _safe_max(sigma2_m),
        "sqrt_sigma2_min": _safe_min(sqrt_sigma2_m),
        "sqrt_sigma2_median": _safe_median(sqrt_sigma2_m),
        "sqrt_sigma2_max": _safe_max(sqrt_sigma2_m),
        "sigma2_over_zhat2_min": sigma2_over_zhat2_quant["min"],
        "sigma2_over_zhat2_p05": sigma2_over_zhat2_quant["p05"],
        "sigma2_over_zhat2_median": sigma2_over_zhat2_quant["median"],
        "sigma2_over_zhat2_p95": sigma2_over_zhat2_quant["p95"],
        "sigma2_over_zhat2_max": sigma2_over_zhat2_quant["max"],
        "sqrt_sigma2_over_zhat_min": sqrt_sigma2_over_zhat_quant["min"],
        "sqrt_sigma2_over_zhat_median": sqrt_sigma2_over_zhat_quant["median"],
        "sqrt_sigma2_over_zhat_max": sqrt_sigma2_over_zhat_quant["max"],
        "k1": float(k1),
        "k2": float(k2),
        "k1_over_zhat_median": float(k1_over_zhat_median),
        "k2_over_zhat_median": float(k2_over_zhat_median),
        "k_val_reference": float(k_val_reference),
        "k_val_over_zhat_median": float(k_val_over_zhat_median),
        "objective_k1": float(objective_k1),
        "objective_k2": float(objective_k2),
        "objective_k_val_reference": float(objective_k_val),
        "objective_ratio_kval_to_k2": objective_ratio_kval_to_k2,
        "zhat_weighted_mean_relative_error_max": _safe_max(zhat_rel_errors_np),
        "zhat_weighted_mean_relative_error_median": _safe_median(zhat_rel_errors_np),
        "sigma2_direct_relative_error_max": _safe_max(sigma2_rel_errors_np),
        "sigma2_direct_relative_error_median": _safe_median(sigma2_rel_errors_np),
        "implemented_sigma2_over_alt_unweighted_var_B_median": _safe_median(np.asarray(ratio_impl_over_unweighted)),
        "implemented_sigma2_over_alt_weighted_population_var_B_median": _safe_median(
            np.asarray(ratio_impl_over_weighted_pop)
        ),
        "implemented_sigma2_over_alt_mean_estimator_var_equal_weights_median": _safe_median(
            np.asarray(ratio_impl_over_mean_est_eq)
        ),
        "finite_difference_objectives": finite_diff_objectives,
        "sampled_identity_columns": int(sampled_count),
    }

    print(f"support_count={diagnostics['support_count']}")
    print(f"P_total={diagnostics['P_total']}")
    print(f"sum_w2={diagnostics['sum_w2']:.12g}")
    print(f"effective_n_from_weights={diagnostics['effective_n_from_weights']}")
    print(f"zhat_min={diagnostics['zhat_min']}")
    print(f"zhat_p01={diagnostics['zhat_p01']}")
    print(f"zhat_p05={diagnostics['zhat_p05']}")
    print(f"zhat_median={diagnostics['zhat_median']}")
    print(f"zhat_p95={diagnostics['zhat_p95']}")
    print(f"zhat_p99={diagnostics['zhat_p99']}")
    print(f"zhat_max={diagnostics['zhat_max']}")
    print(f"sigma2_min={diagnostics['sigma2_min']}")
    print(f"sigma2_p01={diagnostics['sigma2_p01']}")
    print(f"sigma2_p05={diagnostics['sigma2_p05']}")
    print(f"sigma2_median={diagnostics['sigma2_median']}")
    print(f"sigma2_p95={diagnostics['sigma2_p95']}")
    print(f"sigma2_p99={diagnostics['sigma2_p99']}")
    print(f"sigma2_max={diagnostics['sigma2_max']}")
    print(f"sqrt_sigma2_min={diagnostics['sqrt_sigma2_min']}")
    print(f"sqrt_sigma2_median={diagnostics['sqrt_sigma2_median']}")
    print(f"sqrt_sigma2_max={diagnostics['sqrt_sigma2_max']}")
    print(f"sigma2_over_zhat2_min={diagnostics['sigma2_over_zhat2_min']}")
    print(f"sigma2_over_zhat2_p05={diagnostics['sigma2_over_zhat2_p05']}")
    print(f"sigma2_over_zhat2_median={diagnostics['sigma2_over_zhat2_median']}")
    print(f"sigma2_over_zhat2_p95={diagnostics['sigma2_over_zhat2_p95']}")
    print(f"sigma2_over_zhat2_max={diagnostics['sigma2_over_zhat2_max']}")
    print(f"sqrt_sigma2_over_zhat_min={diagnostics['sqrt_sigma2_over_zhat_min']}")
    print(f"sqrt_sigma2_over_zhat_median={diagnostics['sqrt_sigma2_over_zhat_median']}")
    print(f"sqrt_sigma2_over_zhat_max={diagnostics['sqrt_sigma2_over_zhat_max']}")
    print(f"k1={diagnostics['k1']}")
    print(f"k2={diagnostics['k2']}")
    print(f"k1_over_zhat_median={diagnostics['k1_over_zhat_median']}")
    print(f"k2_over_zhat_median={diagnostics['k2_over_zhat_median']}")
    print(f"k_val_reference={diagnostics['k_val_reference']}")
    print(f"k_val_over_zhat_median={diagnostics['k_val_over_zhat_median']}")
    print(f"objective(k1)={diagnostics['objective_k1']}")
    print(f"objective(k2)={diagnostics['objective_k2']}")
    print(f"objective(k_val=0.05248)={diagnostics['objective_k_val_reference']}")
    print(f"objective_ratio_kval_to_k2={diagnostics['objective_ratio_kval_to_k2']}")
    print(f"zhat_weighted_mean_relative_error_max={diagnostics['zhat_weighted_mean_relative_error_max']}")
    print(f"zhat_weighted_mean_relative_error_median={diagnostics['zhat_weighted_mean_relative_error_median']}")
    print(f"sigma2_direct_relative_error_max={diagnostics['sigma2_direct_relative_error_max']}")
    print(f"sigma2_direct_relative_error_median={diagnostics['sigma2_direct_relative_error_median']}")
    print(
        "implemented_sigma2_over_alt_unweighted_var_B_median="
        f"{diagnostics['implemented_sigma2_over_alt_unweighted_var_B_median']}"
    )
    print(
        "implemented_sigma2_over_alt_weighted_population_var_B_median="
        f"{diagnostics['implemented_sigma2_over_alt_weighted_population_var_B_median']}"
    )
    print(
        "implemented_sigma2_over_alt_mean_estimator_var_equal_weights_median="
        f"{diagnostics['implemented_sigma2_over_alt_mean_estimator_var_equal_weights_median']}"
    )
    for k_label, obj_val in diagnostics["finite_difference_objectives"].items():
        print(f"objective(k={k_label})={obj_val}")

    diagnostics["zhat_quantiles_support"] = {
        "min": diagnostics["zhat_min"],
        "p01": diagnostics["zhat_p01"],
        "p05": diagnostics["zhat_p05"],
        "median": diagnostics["zhat_median"],
        "p95": diagnostics["zhat_p95"],
        "p99": diagnostics["zhat_p99"],
        "max": diagnostics["zhat_max"],
    }
    diagnostics["sigma2_quantiles_support"] = {
        "min": diagnostics["sigma2_min"],
        "p01": diagnostics["sigma2_p01"],
        "p05": diagnostics["sigma2_p05"],
        "median": diagnostics["sigma2_median"],
        "p95": diagnostics["sigma2_p95"],
        "p99": diagnostics["sigma2_p99"],
        "max": diagnostics["sigma2_max"],
    }
    diagnostics["sigma2_over_zhat2_quantiles_support"] = {
        "min": diagnostics["sigma2_over_zhat2_min"],
        "p05": diagnostics["sigma2_over_zhat2_p05"],
        "median": diagnostics["sigma2_over_zhat2_median"],
        "p95": diagnostics["sigma2_over_zhat2_p95"],
        "max": diagnostics["sigma2_over_zhat2_max"],
    }
    diagnostics["sqrt_sigma2_over_zhat_quantiles_support"] = {
        "min": diagnostics["sqrt_sigma2_over_zhat_min"],
        "median": diagnostics["sqrt_sigma2_over_zhat_median"],
        "max": diagnostics["sqrt_sigma2_over_zhat_max"],
    }
    return diagnostics


def solve_k2_golden_section(
    *,
    counts: np.ndarray,
    zhat: torch.Tensor,
    sigma2: torch.Tensor,
    mask: np.ndarray,
    k1: float,
    k2_initial_upper: float | None,
    k2_max_bracket_expansions: int,
    k2_golden_tol: float,
    k2_golden_max_iters: int,
) -> tuple[float, dict[str, Any]]:
    zhat_np = zhat.detach().cpu().to(torch.float64).numpy()
    sigma2_np = sigma2.detach().cpu().to(torch.float64).numpy()
    c_m = counts[mask].astype(np.float64)
    zhat_m = zhat_np[mask]
    sigma2_m = sigma2_np[mask]

    def f(k: float) -> float:
        return _k2_objective(k=k, c_m=c_m, zhat_m=zhat_m, sigma2_m=sigma2_m)

    lo = 0.0
    if k2_initial_upper is not None:
        upper = float(k2_initial_upper)
    else:
        median_zhat = float(np.median(zhat_m))
        upper = max(float(k1), median_zhat, 1e-12)
        upper = max(upper, 1e-12)

    f_lo = f(lo)
    f_upper = f(upper)
    expansions = 0
    while expansions < int(k2_max_bracket_expansions) and f_upper < f_lo:
        upper *= 2.0
        f_upper = f(upper)
        expansions += 1
    if expansions >= int(k2_max_bracket_expansions) and f_upper < f_lo:
        raise ValueError(
            f"Failed to bracket k2 minimum; the objective is still decreasing at k={upper:.6e} after "
            f"{expansions} geometric expansions. Consider increasing K2_MAX_BRACKET_EXPANSIONS "
            "or providing K2_INITIAL_UPPER."
        )

    a, b = float(lo), float(upper)
    phi = _GOLDEN_RATIO
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    f_c = f(c)
    f_d = f(d)
    iters = 0
    for iters in range(1, int(k2_golden_max_iters) + 1):
        midpoint = 0.5 * (a + b)
        if (b - a) <= float(k2_golden_tol) * max(1.0, abs(midpoint)):
            break
        if f_c < f_d:
            b = d
            d = c
            f_d = f_c
            c = b - phi * (b - a)
            f_c = f(c)
        else:
            a = c
            c = d
            f_c = f_d
            d = a + phi * (b - a)
            f_d = f(d)

    k2 = 0.5 * (a + b)
    if not math.isfinite(k2) or k2 <= 0.0:
        raise ValueError(f"k2 is not a positive finite value, got {k2}.")

    stats = {
        "bracket_lo": float(lo),
        "bracket_initial_upper": (
            float(k2_initial_upper) if k2_initial_upper is not None else float(upper)
        ),
        "bracket_final_upper": float(b),
        "bracket_expansions": int(expansions),
        "iterations": int(iters),
        "objective_at_k2": float(f(k2)),
    }
    return float(k2), stats


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------


def _save_bias_pt(*, value: float, zhat: torch.Tensor, output_path: Path, label: str) -> None:
    bias = torch.log(torch.tensor(float(value), dtype=torch.float64) + zhat.to(torch.float64))
    if not bool(torch.isfinite(bias).all()):
        raise ValueError(f"Computed {label} bias contains non-finite entries; refusing to save.")
    if bias.ndim != 1:
        raise ValueError(f"Computed {label} bias must be 1D, got shape={tuple(bias.shape)}.")
    bias_f32 = bias.to(torch.float32).contiguous().cpu()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bias_f32, str(output_path))


def _git_commit_or_none() -> str | None:
    import subprocess

    here = Path(__file__).resolve().parent
    try:
        out = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
    except Exception:  # pragma: no cover - git absent or not a repo
        return None
    return out.decode("ascii", errors="replace").strip() or None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    started = time.time()
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}

    resolved = _resolve_run_args(args, cfg)

    p_ns_path = Path(resolved["p_ns_json"])
    token_mass_path = Path(resolved["token_mass_pt"])
    row_vector_path = Path(resolved["row_vector_pt"])
    confirmatory_jsonl_path = Path(resolved["confirmatory_jsonl"])
    split_yaml_path = str(resolved["split_yaml_path"])
    output_k1_path = Path(resolved["output_k1_bias_pt"])
    output_k2_path = Path(resolved["output_k2_bias_pt"])
    output_metadata_path = (
        Path(resolved["output_metadata_json"]) if resolved["output_metadata_json"] else None
    )
    extra_mask_path = (
        Path(resolved["extra_token_mask_pt"]) if resolved["extra_token_mask_pt"] else None
    )
    compute_dtype: torch.dtype = resolved["compute_dtype"]
    device = torch.device(resolved["device"])

    if not confirmatory_jsonl_path.is_file():
        raise FileNotFoundError(f"CONFIRMATORY_JSONL_PATH not found: {confirmatory_jsonl_path}")

    log.info("Loading p_ns from %s", p_ns_path)
    n, p_n_np, p_total, _p_ns_payload = _load_p_ns_json(p_ns_path)

    log.info("Loading sparse token-mass matrix from %s", token_mass_path)
    m_coo = _load_sparse_matrix_pt(token_mass_path, expected_rows=n).to(device)
    vocab_size = int(m_coo.shape[1])

    log.info("Loading row vector v from %s", row_vector_path)
    v_tensor = _load_row_vector_pt(row_vector_path, expected_length=n).to(device)

    p_n_tensor = torch.from_numpy(p_n_np).to(device=device, dtype=compute_dtype)

    extra_mask_np = _load_extra_token_mask_pt(extra_mask_path, vocab_size=vocab_size)

    log.info("Computing zhat and sigma2 (compute_dtype=%s, device=%s)", compute_dtype, device)
    zhat, sigma2, sum_w2 = compute_zhat_and_sigma2_sparse(
        m_coo=m_coo,
        v=v_tensor,
        p_n=p_n_tensor,
        p_total=float(p_total),
        compute_dtype=compute_dtype,
    )

    log.info("Loading validation split %r from %s", resolved["validation_split_key"], split_yaml_path)
    validation_problem_keys, validation_split_key_used = _load_validation_problem_keys(
        split_yaml_path=split_yaml_path,
        requested_key=str(resolved["validation_split_key"]),
    )
    log.info("Loaded %d validation problem keys", len(validation_problem_keys))

    log.info("Computing validation token counts c(y) from %s", confirmatory_jsonl_path)
    counts, validation_stats = compute_validation_token_counts(
        confirmatory_jsonl=confirmatory_jsonl_path,
        validation_problem_keys=validation_problem_keys,
        vocab_size=vocab_size,
        sampled_positions_per_rollout=int(resolved["sampled_positions_per_rollout"]),
        validation_sample_seed=int(resolved["validation_sample_seed"]),
    )

    log.info("Computing k1 and ratio")
    k1, ratio, mask, mask_diagnostics = compute_k1_and_ratio(
        zhat=zhat,
        sigma2=sigma2,
        counts=counts,
        n0=int(resolved["well_supported_n0"]),
        z_epsilon=float(resolved["z_epsilon"]),
        ratio_delta=float(resolved["ratio_delta"]),
        extra_mask=extra_mask_np,
    )

    log.info("Solving k2 via golden-section search")
    k2, k2_stats = solve_k2_golden_section(
        counts=counts,
        zhat=zhat,
        sigma2=sigma2,
        mask=mask,
        k1=float(k1),
        k2_initial_upper=resolved["k2_initial_upper"],
        k2_max_bracket_expansions=int(resolved["k2_max_bracket_expansions"]),
        k2_golden_tol=float(resolved["k2_golden_tol"]),
        k2_golden_max_iters=int(resolved["k2_golden_max_iters"]),
    )

    _save_bias_pt(value=k1, zhat=zhat, output_path=output_k1_path, label="k1")
    _save_bias_pt(value=k2, zhat=zhat, output_path=output_k2_path, label="k2")

    zhat_np = zhat.detach().cpu().to(torch.float64).numpy()
    sigma2_np = sigma2.detach().cpu().to(torch.float64).numpy()
    zhat_masked = zhat_np[mask]
    sigma2_masked = sigma2_np[mask]
    variance_debug: dict[str, Any] | None = None
    if bool(resolved["debug_variance_scale"]):
        m_coo_cpu = m_coo.coalesce().cpu()
        indices_cpu = m_coo_cpu.indices()
        variance_debug = debug_variance_scale(
            rows=indices_cpu[0].numpy().astype(np.int64, copy=False),
            cols=indices_cpu[1].numpy().astype(np.int64, copy=False),
            vals=m_coo_cpu.values().to(torch.float64).numpy(),
            p_n=p_n_np.astype(np.float64, copy=False),
            p_total=float(p_total),
            v=v_tensor.detach().cpu().to(torch.float64).numpy(),
            zhat=zhat_np,
            sigma2=sigma2_np,
            mask=mask.astype(bool, copy=False),
            counts=counts.astype(np.int64, copy=False),
            sum_w2=float(sum_w2),
            k1=float(k1),
            k2=float(k2),
            k_val_reference=DEBUG_K_REFERENCE,
        )

    print(f"k1={k1:.12g}")
    print(f"ratio={ratio:.12g}")
    print(f"k2={k2:.12g}")
    print(f"N={n}")
    print(f"P_total={p_total}")
    print(f"vocab_size={vocab_size}")
    print(f"sum_w2={sum_w2:.12g}")
    print(f"validation_rows_used={validation_stats['validation_rows_used']}")
    print(f"sampled_validation_positions={validation_stats['sampled_positions_total']}")
    print(f"well_supported_tokens={mask_diagnostics['well_supported_count']}")
    print(f"zhat_masked_min={float(np.min(zhat_masked)):.6g}")
    print(f"zhat_masked_median={float(np.median(zhat_masked)):.6g}")
    print(f"zhat_masked_max={float(np.max(zhat_masked)):.6g}")
    print(f"sigma2_masked_min={float(np.min(sigma2_masked)):.6g}")
    print(f"sigma2_masked_median={float(np.median(sigma2_masked)):.6g}")
    print(f"sigma2_masked_max={float(np.max(sigma2_masked)):.6g}")
    print(f"output_k1_bias_pt={output_k1_path}")
    print(f"output_k2_bias_pt={output_k2_path}")

    if output_metadata_path is not None:
        output_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata: dict[str, Any] = {
            "designation": EXPECTED_DESIGNATION,
            "p_ns_json_path": str(p_ns_path),
            "token_mass_pt_path": str(token_mass_path),
            "row_vector_pt_path": str(row_vector_path),
            "split_yaml_path": str(split_yaml_path),
            "confirmatory_jsonl_path": str(confirmatory_jsonl_path),
            "validation_split_key_requested": str(resolved["validation_split_key"]),
            "validation_split_key_used": str(validation_split_key_used),
            "extra_token_mask_pt_path": str(extra_mask_path) if extra_mask_path is not None else "",
            "output_k1_bias_pt_path": str(output_k1_path),
            "output_k2_bias_pt_path": str(output_k2_path),
            "output_metadata_json_path": str(output_metadata_path),
            "N": int(n),
            "P_total": float(p_total),
            "vocab_size": int(vocab_size),
            "sum_w2": float(sum_w2),
            "well_supported_n0": int(resolved["well_supported_n0"]),
            "z_epsilon": float(resolved["z_epsilon"]),
            "ratio_delta": float(resolved["ratio_delta"]),
            "validation_sample_seed": int(resolved["validation_sample_seed"]),
            "sampled_positions_per_rollout": int(resolved["sampled_positions_per_rollout"]),
            "rows_seen_in_confirmatory_jsonl": int(validation_stats["rows_seen"]),
            "validation_rows_used": int(validation_stats["validation_rows_used"]),
            "sampled_validation_positions": int(validation_stats["sampled_positions_total"]),
            "validation_problem_keys_count": int(len(validation_problem_keys)),
            "mask_counts_pass": int(mask_diagnostics["counts_threshold_pass"]),
            "mask_zhat_pass": int(mask_diagnostics["zhat_threshold_pass"]),
            "mask_extra_pass": int(mask_diagnostics["extra_mask_pass"]),
            "well_supported_token_count": int(mask_diagnostics["well_supported_count"]),
            "k1": float(k1),
            "ratio": float(ratio),
            "k2": float(k2),
            "k2_golden_tol": float(resolved["k2_golden_tol"]),
            "k2_golden_max_iters": int(resolved["k2_golden_max_iters"]),
            "k2_initial_upper_config": (
                float(resolved["k2_initial_upper"]) if resolved["k2_initial_upper"] is not None else None
            ),
            "k2_max_bracket_expansions": int(resolved["k2_max_bracket_expansions"]),
            "k2_bracket_lo": float(k2_stats["bracket_lo"]),
            "k2_bracket_initial_upper": float(k2_stats["bracket_initial_upper"]),
            "k2_bracket_final_upper": float(k2_stats["bracket_final_upper"]),
            "k2_bracket_expansions": int(k2_stats["bracket_expansions"]),
            "k2_iterations": int(k2_stats["iterations"]),
            "k2_objective_at_minimum": float(k2_stats["objective_at_k2"]),
            "compute_dtype": str(resolved["compute_dtype_name"]),
            "device": str(resolved["device"]),
            "zhat_masked_min": float(np.min(zhat_masked)),
            "zhat_masked_median": float(np.median(zhat_masked)),
            "zhat_masked_max": float(np.max(zhat_masked)),
            "sigma2_masked_min": float(np.min(sigma2_masked)),
            "sigma2_masked_median": float(np.median(sigma2_masked)),
            "sigma2_masked_max": float(np.max(sigma2_masked)),
            "runtime_sec": float(time.time() - started),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if bool(resolved["debug_variance_scale"]):
            metadata.update(
                {
                    "debug_variance_scale": True,
                    "zhat_quantiles_support": (
                        variance_debug.get("zhat_quantiles_support") if variance_debug else {}
                    ),
                    "sigma2_quantiles_support": (
                        variance_debug.get("sigma2_quantiles_support") if variance_debug else {}
                    ),
                    "sigma2_over_zhat2_quantiles_support": (
                        variance_debug.get("sigma2_over_zhat2_quantiles_support") if variance_debug else {}
                    ),
                    "sqrt_sigma2_over_zhat_quantiles_support": (
                        variance_debug.get("sqrt_sigma2_over_zhat_quantiles_support") if variance_debug else {}
                    ),
                    "k1_over_zhat_median": (
                        variance_debug.get("k1_over_zhat_median") if variance_debug else None
                    ),
                    "k2_over_zhat_median": (
                        variance_debug.get("k2_over_zhat_median") if variance_debug else None
                    ),
                    "k_val_reference": DEBUG_K_REFERENCE,
                    "k_val_over_zhat_median": (
                        variance_debug.get("k_val_over_zhat_median") if variance_debug else None
                    ),
                    "objective_k1": variance_debug.get("objective_k1") if variance_debug else None,
                    "objective_k2": variance_debug.get("objective_k2") if variance_debug else None,
                    "objective_k_val_reference": (
                        variance_debug.get("objective_k_val_reference") if variance_debug else None
                    ),
                    "objective_ratio_kval_to_k2": (
                        variance_debug.get("objective_ratio_kval_to_k2") if variance_debug else None
                    ),
                    "zhat_weighted_mean_relative_error_max": (
                        variance_debug.get("zhat_weighted_mean_relative_error_max") if variance_debug else None
                    ),
                    "sigma2_direct_relative_error_max": (
                        variance_debug.get("sigma2_direct_relative_error_max") if variance_debug else None
                    ),
                }
            )
        commit = _git_commit_or_none()
        if commit is not None:
            metadata["git_commit"] = commit
        with output_metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        log.info("Saved metadata JSON to %s", output_metadata_path)
        print(f"output_metadata_json={output_metadata_path}")

    log.info("Saved log(k1 + zhat) bias to %s", output_k1_path)
    log.info("Saved log(k2 + zhat) bias to %s", output_k2_path)


if __name__ == "__main__":
    main()
