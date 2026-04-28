#!/usr/bin/env python3
"""Compute log(k + (vector^(1/tau)) @ matrix) with optional multi-GPU execution.

Math contract:
  scaled = vector ** (1 / tau)                 (component-wise)
  product = scaled @ matrix                    (left matmul)
  output = log(k + product)                    (component-wise)

Supports:
  - matrix as dense tensor [N, M]
  - matrix as sparse CSR tensor [N, M]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute log((vector^(1/tau)) @ matrix) using one or more GPUs."
    )
    parser.add_argument("--vector-pt", required=True, help="Path to 1D vector tensor (.pt).")
    parser.add_argument("--matrix-pt", required=True, help="Path to [N,M] matrix tensor (.pt), dense or sparse CSR.")
    parser.add_argument("--tau", type=float, required=True, help="Tau parameter (> 0).")
    parser.add_argument("--k", type=float, default=0.0, help="Additive scalar inside log: log(k + product).")
    parser.add_argument("--output-pt", required=True, help="Output path for result vector [M].")
    parser.add_argument(
        "--devices",
        default="",
        help='Comma-separated devices (e.g. "cuda:0,cuda:1"). Empty defaults to all visible CUDA devices.',
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float64"],
        help="Compute/output dtype for arithmetic and saved output.",
    )
    parser.add_argument(
        "--chunk-cols",
        type=int,
        default=0,
        help="Column chunk size for dense matrix multiply (0 = full columns per matmul).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-12,
        help="Positive floor for clamping vector and pre-log product values.",
    )
    parser.add_argument(
        "--verify-single-gpu",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also compute single-device result and report parity against multi-device result.",
    )
    return parser.parse_args()


def _load_tensor(path: Path) -> torch.Tensor:
    obj: Any = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        candidates = [v for v in obj.values() if isinstance(v, torch.Tensor)]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"Expected exactly one tensor in dict, found {len(candidates)}. Keys: {list(obj.keys())}"
        )
    raise TypeError(f"Unsupported .pt object type at {path}: {type(obj)}")


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _parse_devices(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if raw:
        devices = [d.strip() for d in raw.split(",") if d.strip()]
        if not devices:
            raise ValueError("--devices was provided but no valid devices were parsed.")
        return devices
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def _resolve_dtype(name: str) -> torch.dtype:
    if name == "float64":
        return torch.float64
    return torch.float32


def _left_multiply_vector_with_sparse_csr(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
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


def _dense_left_multiply(v: torch.Tensor, m: torch.Tensor, chunk_cols: int) -> torch.Tensor:
    if m.ndim != 2:
        raise ValueError(f"Dense matrix must be rank-2, got shape={tuple(m.shape)}.")
    if chunk_cols <= 0 or chunk_cols >= int(m.shape[1]):
        return torch.matmul(v, m)
    out = torch.empty((m.shape[1],), device=v.device, dtype=m.dtype)
    for start in range(0, int(m.shape[1]), int(chunk_cols)):
        end = min(start + int(chunk_cols), int(m.shape[1]))
        out[start:end] = torch.matmul(v, m[:, start:end])
    return out


def _slice_sparse_csr_rows(matrix: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Return sparse CSR row-slice matrix[start:end, :] as a new CSR tensor."""
    if matrix.layout != torch.sparse_csr:
        raise ValueError(f"Expected sparse CSR matrix, got layout={matrix.layout}.")
    if not (0 <= start <= end <= int(matrix.shape[0])):
        raise ValueError(f"Invalid sparse CSR row slice [{start}:{end}] for shape {tuple(matrix.shape)}.")

    crow = matrix.crow_indices()
    cols = matrix.col_indices()
    vals = matrix.values()
    nnz_start = int(crow[start].item())
    nnz_end = int(crow[end].item())
    sub_crow = crow[start : end + 1].clone() - nnz_start
    sub_cols = cols[nnz_start:nnz_end].clone()
    sub_vals = vals[nnz_start:nnz_end].clone()
    return torch.sparse_csr_tensor(
        sub_crow,
        sub_cols,
        sub_vals,
        size=(end - start, int(matrix.shape[1])),
        dtype=matrix.dtype,
        device=matrix.device,
    )


def _compute_partial_product(
    v_slice: torch.Tensor,
    m_slice: torch.Tensor,
    *,
    device: str,
    dtype: torch.dtype,
    chunk_cols: int,
) -> torch.Tensor:
    v_dev = v_slice.to(device=device, dtype=dtype, non_blocking=True)
    m_dev = m_slice.to(device=device, dtype=dtype, non_blocking=True)
    if m_dev.layout == torch.sparse_csr:
        return _left_multiply_vector_with_sparse_csr(v_dev, m_dev)
    return _dense_left_multiply(v_dev, m_dev, chunk_cols)


def _compute_weighted_product(
    scaled: torch.Tensor,
    matrix: torch.Tensor,
    *,
    devices: list[str],
    dtype: torch.dtype,
    chunk_cols: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    n_rows = int(matrix.shape[0])
    n_cols = int(matrix.shape[1])
    if n_rows != int(scaled.shape[0]):
        raise ValueError(f"Shape mismatch: vector has {scaled.shape[0]} rows, matrix has {n_rows} rows.")

    if len(devices) == 1:
        partial = _compute_partial_product(
            scaled,
            matrix,
            device=devices[0],
            dtype=dtype,
            chunk_cols=chunk_cols,
        )
        stats = [
            {
                "device": devices[0],
                "rows_assigned": int(n_rows),
                "rows_start": 0,
                "rows_end_exclusive": int(n_rows),
            }
        ]
        return partial.to("cpu"), stats

    if not all(d.startswith("cuda:") for d in devices):
        raise ValueError(f"Multi-device mode requires CUDA devices only, got: {devices}")

    # Row sharding keeps sparse-CSR support efficient and memory-safe.
    boundaries: list[tuple[int, int]] = []
    for i in range(len(devices)):
        start = (n_rows * i) // len(devices)
        end = (n_rows * (i + 1)) // len(devices)
        if end > start:
            boundaries.append((start, end))

    streams: list[torch.cuda.Stream] = []
    partials: list[torch.Tensor] = []
    stats: list[dict[str, Any]] = []
    for idx, (start, end) in enumerate(boundaries):
        dev = devices[idx]
        v_slice = scaled[start:end].contiguous()
        if matrix.layout == torch.sparse_csr:
            m_slice = _slice_sparse_csr_rows(matrix, start, end)
        else:
            m_slice = matrix[start:end]
        stream = torch.cuda.Stream(device=dev)
        streams.append(stream)
        with torch.cuda.device(dev), torch.cuda.stream(stream):
            part = _compute_partial_product(
                v_slice,
                m_slice,
                device=dev,
                dtype=dtype,
                chunk_cols=chunk_cols,
            )
            partials.append(part)
        stats.append(
            {
                "device": dev,
                "rows_assigned": int(end - start),
                "rows_start": int(start),
                "rows_end_exclusive": int(end),
            }
        )

    for stream in streams:
        stream.synchronize()
    out = torch.zeros((n_cols,), dtype=dtype)
    for part in partials:
        out += part.to("cpu", dtype=dtype)
    return out, stats


def _validate_inputs(vector: torch.Tensor, matrix: torch.Tensor) -> None:
    if vector.ndim != 1:
        raise ValueError(f"vector must be 1D, got shape={tuple(vector.shape)}")
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be rank-2, got shape={tuple(matrix.shape)}")
    if int(vector.shape[0]) != int(matrix.shape[0]):
        raise ValueError(
            f"vector length ({vector.shape[0]}) must equal matrix rows ({matrix.shape[0]})."
        )
    if matrix.layout not in {torch.strided, torch.sparse_csr}:
        raise ValueError(
            f"matrix layout must be dense (strided) or sparse_csr, got {matrix.layout}."
        )


def main() -> None:
    started = time.time()
    args = _parse_args()
    tau = float(args.tau)
    k = float(args.k)
    eps = float(args.eps)
    if tau <= 0.0:
        raise ValueError(f"--tau must be > 0, got {tau}")
    if eps <= 0.0:
        raise ValueError(f"--eps must be > 0, got {eps}")
    if int(args.chunk_cols) < 0:
        raise ValueError(f"--chunk-cols must be >= 0, got {args.chunk_cols}")

    devices = _parse_devices(args.devices)
    dtype = _resolve_dtype(args.dtype)
    vector_path = Path(args.vector_pt).expanduser().resolve()
    matrix_path = Path(args.matrix_pt).expanduser().resolve()
    output_path = Path(args.output_pt).expanduser().resolve()
    metadata_path = _output_metadata_path(output_path)

    vector = _load_tensor(vector_path).detach().to("cpu")
    matrix = _load_tensor(matrix_path).detach().to("cpu")
    _validate_inputs(vector, matrix)
    log.info(
        "Loaded inputs: vector_shape=%s matrix_shape=%s matrix_layout=%s devices=%s",
        tuple(vector.shape),
        tuple(matrix.shape),
        matrix.layout,
        devices,
    )

    vector64 = vector.to(torch.float64)
    vec_non_positive = vector64 <= 0.0
    num_vector_non_positive = int(vec_non_positive.sum().item())
    clamped_vector = torch.clamp(vector64, min=eps)
    scaled = torch.exp(torch.log(clamped_vector) / tau).to(dtype)

    product, per_device_stats = _compute_weighted_product(
        scaled,
        matrix,
        devices=devices,
        dtype=dtype,
        chunk_cols=int(args.chunk_cols),
    )
    inside = product.to(torch.float64) + k
    inside_clamped = torch.clamp(inside, min=eps)
    num_inside_non_positive = int((inside <= 0.0).sum().item())
    output = torch.log(inside_clamped).to(dtype)
    if not bool(torch.isfinite(output).all()):
        raise ValueError("Output contains non-finite values.")

    verify_stats: dict[str, float] | None = None
    if bool(args.verify_single_gpu):
        ref_product, _ = _compute_weighted_product(
            scaled,
            matrix,
            devices=[devices[0]],
            dtype=dtype,
            chunk_cols=int(args.chunk_cols),
        )
        ref_output = torch.log(torch.clamp(ref_product.to(torch.float64), min=eps)).to(dtype)
        max_abs = float(torch.max(torch.abs(output - ref_output)).item())
        denom = torch.clamp(torch.abs(ref_output), min=float(torch.finfo(dtype).eps))
        max_rel = float(torch.max(torch.abs(output - ref_output) / denom).item())
        verify_stats = {"max_abs_diff_vs_single": max_abs, "max_rel_diff_vs_single": max_rel}
        log.info(
            "Single-device parity: max_abs=%.6g max_rel=%.6g",
            max_abs,
            max_rel,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)

    metadata: dict[str, Any] = {
        "designation": "transform_vector_matrix_with_tau",
        "vector_pt_path": str(vector_path),
        "matrix_pt_path": str(matrix_path),
        "output_pt_path": str(output_path),
        "tau": float(tau),
        "k": float(k),
        "eps": float(eps),
        "devices": devices,
        "dtype": str(dtype).replace("torch.", ""),
        "chunk_cols": int(args.chunk_cols),
        "vector_shape": [int(x) for x in vector.shape],
        "matrix_shape": [int(x) for x in matrix.shape],
        "matrix_layout": str(matrix.layout),
        "output_shape": [int(x) for x in output.shape],
        "num_vector_non_positive_clamped": int(num_vector_non_positive),
        "num_inside_non_positive_clamped": int(num_inside_non_positive),
        "output_min": float(output.min().item()),
        "output_max": float(output.max().item()),
        "runtime_sec": float(time.time() - started),
        "per_device_stats": per_device_stats,
    }
    if verify_stats is not None:
        metadata.update(verify_stats)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved output vector to %s", output_path)
    log.info("Saved metadata to %s", metadata_path)
    print(f"output: {output_path}")
    print(f"metadata: {metadata_path}")
    print(f"devices: {','.join(devices)}")


if __name__ == "__main__":
    main()
