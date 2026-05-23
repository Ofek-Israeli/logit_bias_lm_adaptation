#!/usr/bin/env python3
r"""Compute closed-form bias vector ``ln(K + z @ M)`` from a confirmatory dataset.

On the YAML ``train`` subset of the provided confirmatory dataset, excluding
rows that also belong to YAML ``valid`` (``N`` rows):

  base_i = 1 + (T / (length_i * lambda)) * 1[correct_i]
  z_i    = base_i ** (1 / tau)                          (component-wise)
  delta  = ln(K + z @ M)                                (component-wise)

where:
  - ``length_i`` is the number of generated tokens for row ``i``.
  - ``1[correct_i]`` is 1 if the row is marked correct, else 0.
  - ``T``, ``lambda``, ``tau``, ``K`` are scalar hyperparameters.
  - ``M`` is the input row-token mass matrix with shape ``[N, V]`` (dense or
    sparse CSR ``.pt``). ``V`` is the vocabulary size.

The output is a 1D ``torch.Tensor`` of shape ``[V]`` saved as ``.pt`` and is
directly accepted by ``eval-closed-form-cp`` as a checkpoint vector.

Row selection: retain only rows whose problem key is in YAML ``train`` and not
in YAML ``valid``. This mirrors the matrix-producing pipeline behavior that
excludes validation rows. The retained order must match the row order of ``M``
(i.e., the provided matrix must be built with the same filter).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, os.path.dirname(__file__))
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    _extract_gen_ids,
    _parse_reward,
    _problem_key_from_row,
)
from config_loader import (  # noqa: E402
    get_designation,
    get_float,
    get_int,
    get_str,
    load_config,
    require_split_yaml_path,
)
from transform_vector_matrix_with_tau import (  # noqa: E402
    _compute_weighted_product,
    _load_tensor,
    _output_metadata_path,
    _parse_devices,
    _resolve_dtype,
    _validate_inputs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "calculate_bias_with_combined_reward_vector"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute closed-form bias vector ln(K + z @ M) where "
            "z_i = (1 + T / (length_i * lambda) * 1[correct_i])^(1/tau)."
        )
    )
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument(
        "--split-yaml-path",
        default=None,
        help="Split YAML path; rows are retained from YAML 'train' with explicit exclusion of YAML 'valid'.",
    )
    parser.add_argument("--matrix-pt", default=None, help="Path to [N, V] mass matrix (.pt).")
    parser.add_argument("--output-pt", default=None, help="Output .pt path for [V] bias vector.")
    parser.add_argument("--t-constant", type=int, default=None, help="Constant T in the z formula.")
    parser.add_argument(
        "--lambda",
        dest="lambda_",
        type=float,
        default=None,
        help="Lambda denominator term (must be > 0).",
    )
    parser.add_argument("--tau", type=float, default=None, help="Tau (must be > 0).")
    parser.add_argument("--k", type=float, default=None, help="Additive scalar K inside ln(K + z @ M).")
    parser.add_argument(
        "--devices",
        default=None,
        help='Comma-separated devices for the matmul (e.g. "cuda:0,cuda:1").',
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "float64"],
        help="Compute/output dtype.",
    )
    parser.add_argument(
        "--chunk-cols",
        type=int,
        default=None,
        help="Column chunk size for dense matmul (0 = full).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=None,
        help="Positive floor for clamping the pre-log term.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap before filtering (0 = all).",
    )
    return parser.parse_args()


def _load_train_minus_valid_problem_keys(split_yaml_path: str) -> set[tuple[str, str | None, int]]:
    from dataset_subset import parse_split_yaml

    splits = parse_split_yaml(split_yaml_path)
    if "train" not in splits:
        raise ValueError(f"Split YAML must define a 'train' subset: {split_yaml_path}")
    if "valid" not in splits:
        raise ValueError(f"Split YAML must define a 'valid' subset: {split_yaml_path}")

    train_keys: set[tuple[str, str | None, int]] = set()
    for hf_split, variant, index in splits["train"]:
        variant_norm = None if variant is None else str(variant).strip() or None
        train_keys.add((str(hf_split).strip(), variant_norm, int(index)))
    valid_keys: set[tuple[str, str | None, int]] = set()
    for hf_split, variant, index in splits["valid"]:
        variant_norm = None if variant is None else str(variant).strip() or None
        valid_keys.add((str(hf_split).strip(), variant_norm, int(index)))
    return train_keys - valid_keys


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "COMBINED_BIAS_INPUT_JSONL_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "COMBINED_BIAS_SPLIT_YAML_PATH", "")
    matrix_pt = args.matrix_pt or get_str(cfg, "COMBINED_BIAS_MATRIX_PT_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "COMBINED_BIAS_OUTPUT_PT_PATH", "")
    t_constant = int(args.t_constant) if args.t_constant is not None else get_int(cfg, "COMBINED_BIAS_T", 0)
    lambda_val = (
        float(args.lambda_)
        if args.lambda_ is not None
        else get_float(cfg, "COMBINED_BIAS_LAMBDA", 1.0)
    )
    tau = float(args.tau) if args.tau is not None else get_float(cfg, "COMBINED_BIAS_TAU", 1.0)
    k = float(args.k) if args.k is not None else get_float(cfg, "COMBINED_BIAS_K", 0.0)
    dtype_name = args.dtype or get_str(cfg, "COMBINED_BIAS_DTYPE", "float32") or "float32"
    chunk_cols = (
        int(args.chunk_cols)
        if args.chunk_cols is not None
        else get_int(cfg, "COMBINED_BIAS_CHUNK_COLS", 0)
    )
    eps = float(args.eps) if args.eps is not None else get_float(cfg, "COMBINED_BIAS_EPS", 1e-12)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "COMBINED_BIAS_MAX_ROWS", 0)
    cfg_devices_raw = get_str(cfg, "COMBINED_BIAS_DEVICES", "").strip() if cfg else ""
    devices_raw = args.devices if args.devices is not None else cfg_devices_raw

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or COMBINED_BIAS_INPUT_JSONL_PATH).")
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not matrix_pt:
        raise ValueError("Missing matrix path (use --matrix-pt or COMBINED_BIAS_MATRIX_PT_PATH).")
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or COMBINED_BIAS_OUTPUT_PT_PATH).")
    if t_constant < 0:
        raise ValueError(f"T must be >= 0, got {t_constant}.")
    if lambda_val <= 0.0:
        raise ValueError(f"--lambda must be > 0, got {lambda_val}.")
    if tau <= 0.0:
        raise ValueError(f"--tau must be > 0, got {tau}.")
    if eps <= 0.0:
        raise ValueError(f"--eps must be > 0, got {eps}.")
    if chunk_cols < 0:
        raise ValueError(f"--chunk-cols must be >= 0, got {chunk_cols}.")
    if max_rows < 0:
        raise ValueError(f"--max-rows must be >= 0, got {max_rows}.")
    if dtype_name not in {"float32", "float64"}:
        raise ValueError(f"--dtype must be float32 or float64, got {dtype_name!r}.")

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "matrix_pt": str(Path(matrix_pt).expanduser().resolve()),
        "output_pt": str(Path(output_pt).expanduser().resolve()),
        "t_constant": int(t_constant),
        "lambda_val": float(lambda_val),
        "tau": float(tau),
        "k": float(k),
        "dtype_name": str(dtype_name),
        "chunk_cols": int(chunk_cols),
        "eps": float(eps),
        "max_rows": int(max_rows),
        "devices_raw": str(devices_raw or ""),
    }


def _build_z_vector(
    *,
    input_jsonl: Path,
    train_problem_keys: set[tuple[str, str | None, int]],
    t_constant: int,
    lambda_val: float,
    tau: float,
    max_rows: int,
) -> tuple[torch.Tensor, dict[str, int]]:
    rows_seen_before_filter = 0
    rows_kept_train = 0
    rows_filtered_out = 0
    rows_correct = 0
    rows_zero_length_correct = 0
    z_values: list[float] = []

    inv_tau = 1.0 / float(tau)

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
            if problem_key not in train_problem_keys:
                rows_filtered_out += 1
                continue

            row_index = rows_kept_train
            gen_ids = _extract_gen_ids(obj, row_index=row_index)
            length_i = int(len(gen_ids))
            correctness = float(_parse_reward(obj, row_index=row_index))
            is_correct = correctness > 0.0
            if is_correct:
                rows_correct += 1
                if length_i <= 0:
                    rows_zero_length_correct += 1
                    raise ValueError(
                        f"Row marked correct but has length(y)=0 at row_index={row_index}; "
                        "the formula's correctness term would divide by zero."
                    )
                base = 1.0 + float(t_constant) / (float(length_i) * float(lambda_val))
            else:
                base = 1.0
            z_values.append(base ** inv_tau)
            rows_kept_train += 1

    if rows_kept_train == 0:
        raise RuntimeError(
            f"No rows in {input_jsonl} matched the YAML 'train' subset; "
            "check COMBINED_BIAS_SPLIT_YAML_PATH and confirmatory row keys."
        )

    z = torch.tensor(z_values, dtype=torch.float64)
    counts = {
        "rows_seen_before_filter": int(rows_seen_before_filter),
        "rows_kept_train": int(rows_kept_train),
        "rows_filtered_out_not_train": int(rows_filtered_out),
        "rows_correct": int(rows_correct),
        "rows_zero_length_correct": int(rows_zero_length_correct),
    }
    return z, counts


def main() -> None:
    started = time.time()
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}

    resolved = _resolve_run_args(args, cfg)
    input_jsonl = Path(resolved["input_jsonl"])
    split_yaml_path = str(resolved["split_yaml_path"])
    matrix_path = Path(resolved["matrix_pt"])
    output_path = Path(resolved["output_pt"])
    metadata_path = _output_metadata_path(output_path)
    t_constant = int(resolved["t_constant"])
    lambda_val = float(resolved["lambda_val"])
    tau = float(resolved["tau"])
    k = float(resolved["k"])
    dtype_name = str(resolved["dtype_name"])
    chunk_cols = int(resolved["chunk_cols"])
    eps = float(resolved["eps"])
    max_rows = int(resolved["max_rows"])
    devices = _parse_devices(resolved["devices_raw"])
    dtype = _resolve_dtype(dtype_name)

    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {input_jsonl}")
    if not matrix_path.is_file():
        raise FileNotFoundError(f"Matrix .pt file not found: {matrix_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    train_problem_keys = _load_train_minus_valid_problem_keys(split_yaml_path)
    log.info(
        "Train-minus-valid filter active: split_yaml=%s retained_train_problem_keys=%d",
        split_yaml_path,
        len(train_problem_keys),
    )

    z_f64, counts = _build_z_vector(
        input_jsonl=input_jsonl,
        train_problem_keys=train_problem_keys,
        t_constant=t_constant,
        lambda_val=lambda_val,
        tau=tau,
        max_rows=max_rows,
    )
    log.info(
        "Built z vector: rows_kept_train=%d rows_correct=%d rows_filtered_out=%d",
        counts["rows_kept_train"],
        counts["rows_correct"],
        counts["rows_filtered_out_not_train"],
    )

    matrix = _load_tensor(matrix_path).detach().to("cpu")
    z_compute = z_f64.to(dtype=dtype)
    _validate_inputs(z_compute, matrix)
    log.info(
        "Loaded inputs: z_shape=%s matrix_shape=%s matrix_layout=%s devices=%s",
        tuple(z_compute.shape),
        tuple(matrix.shape),
        matrix.layout,
        devices,
    )

    product, per_device_stats = _compute_weighted_product(
        z_compute,
        matrix,
        devices=devices,
        dtype=dtype,
        chunk_cols=chunk_cols,
    )
    inside = product.to(torch.float64) + float(k)
    num_inside_non_positive = int((inside <= 0.0).sum().item())
    inside_clamped = torch.clamp(inside, min=eps)
    output = torch.log(inside_clamped).to(dtype)
    if not bool(torch.isfinite(output).all()):
        raise ValueError("Output contains non-finite values.")

    torch.save(output, output_path)

    metadata: dict[str, Any] = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl_path": str(input_jsonl),
        "split_yaml_path": split_yaml_path,
        "matrix_pt_path": str(matrix_path),
        "output_pt_path": str(output_path),
        "t_constant": int(t_constant),
        "lambda": float(lambda_val),
        "tau": float(tau),
        "k": float(k),
        "eps": float(eps),
        "dtype": str(dtype).replace("torch.", ""),
        "chunk_cols": int(chunk_cols),
        "max_rows": int(max_rows),
        "devices": devices,
        "rows_seen_before_filter": int(counts["rows_seen_before_filter"]),
        "rows_kept_train": int(counts["rows_kept_train"]),
        "rows_filtered_out_not_train": int(counts["rows_filtered_out_not_train"]),
        "rows_correct": int(counts["rows_correct"]),
        "rows_zero_length_correct": int(counts["rows_zero_length_correct"]),
        "train_problem_keys_count": int(len(train_problem_keys)),
        "z_shape": [int(x) for x in z_compute.shape],
        "matrix_shape": [int(x) for x in matrix.shape],
        "matrix_layout": str(matrix.layout),
        "output_shape": [int(x) for x in output.shape],
        "z_min": float(z_f64.min().item()) if z_f64.numel() > 0 else None,
        "z_max": float(z_f64.max().item()) if z_f64.numel() > 0 else None,
        "z_mean": float(z_f64.mean().item()) if z_f64.numel() > 0 else None,
        "output_min": float(output.min().item()) if output.numel() > 0 else None,
        "output_max": float(output.max().item()) if output.numel() > 0 else None,
        "num_inside_non_positive_clamped": int(num_inside_non_positive),
        "runtime_sec": float(time.time() - started),
        "per_device_stats": per_device_stats,
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved combined-reward bias vector to %s", output_path)
    log.info("Saved metadata to %s", metadata_path)
    print(f"output: {output_path}")
    print(f"metadata: {metadata_path}")
    print(f"retained_train_rows: {z_compute.shape[0]}")
    print(f"output_dim: {output.shape[0]}")


if __name__ == "__main__":
    main()
