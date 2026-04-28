#!/usr/bin/env python3
"""Compute Laplacian-smoothed bias from vector/matrix inputs.

Math contract:
  scaled = v ** (1 / tau)
  z = scaled @ M
  delta_raw = log(eps + z)
  delta_raw = delta_raw - mean(delta_raw)

  W = M^T M
  W = (W + W^T) / 2
  L = D - W

  Solve:
    (C + lambda * L) delta_smooth = C * delta_raw

  Center:
    delta_smooth = delta_smooth - mean(delta_smooth)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CONFIDENCE_MODE_ALL_ONES = "all_ones"
CONFIDENCE_MODE_SQRT_TOKEN_COUNT = "sqrt_token_count"
CONFIDENCE_MODES = [CONFIDENCE_MODE_ALL_ONES, CONFIDENCE_MODE_SQRT_TOKEN_COUNT]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Laplacian-smoothed token bias from vector and matrix.")
    parser.add_argument("--vector-pt", required=True, help="Path to 1D vector tensor (.pt).")
    parser.add_argument("--matrix-pt", required=True, help="Path to [N,M] matrix tensor (.pt), dense or sparse CSR.")
    parser.add_argument("--tau", type=float, required=True, help="Tau parameter (> 0).")
    parser.add_argument("--lambda-smooth", type=float, required=True, help="Laplacian smoothing strength (>= 0).")
    parser.add_argument("--output-pt", required=True, help="Output path for smoothed vector [M].")
    parser.add_argument(
        "--confidence-mode",
        choices=CONFIDENCE_MODES,
        default=CONFIDENCE_MODE_ALL_ONES,
        help="Confidence vector c mode.",
    )
    parser.add_argument(
        "--top-r",
        type=int,
        default=0,
        help="Optional top-r token neighbors kept per row in W (0 disables pruning).",
    )
    parser.add_argument("--eps", type=float, default=1e-8, help="Positive floor for log input and stability.")
    parser.add_argument("--max-iters", type=int, default=500, help="Max conjugate-gradient iterations.")
    parser.add_argument("--rtol", type=float, default=1e-6, help="Relative tolerance for conjugate-gradient.")
    parser.add_argument("--atol", type=float, default=1e-8, help="Absolute tolerance for conjugate-gradient.")
    parser.add_argument(
        "--dtype",
        default="float64",
        choices=["float32", "float64"],
        help="Compute/output dtype.",
    )
    parser.add_argument(
        "--devices",
        default="",
        help='Comma-separated devices (e.g. "cuda:0,cuda:1"). Multi-GPU CG is used when >1 CUDA device is provided.',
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


def _resolve_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    return torch.float64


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


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _validate_inputs(vector: torch.Tensor, matrix: torch.Tensor) -> None:
    if vector.ndim != 1:
        raise ValueError(f"vector must be 1D, got shape={tuple(vector.shape)}")
    if matrix.ndim != 2:
        raise ValueError(f"matrix must be rank-2, got shape={tuple(matrix.shape)}")
    if int(vector.shape[0]) != int(matrix.shape[0]):
        raise ValueError(
            f"vector length ({vector.shape[0]}) must equal matrix rows ({matrix.shape[0]})."
        )
    if matrix.layout not in {torch.strided, torch.sparse_csr, torch.sparse_coo}:
        raise ValueError(
            f"matrix layout must be dense (strided), sparse_csr, or sparse_coo, got {matrix.layout}."
        )


def _left_multiply_vector(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    if m.layout == torch.strided:
        return torch.matmul(v, m)
    m_coo = m if m.layout == torch.sparse_coo else m.to_sparse_coo()
    return torch.sparse.mm(m_coo.transpose(0, 1), v.unsqueeze(1)).squeeze(1)


def _build_similarity(m: torch.Tensor) -> torch.Tensor:
    if m.layout == torch.strided:
        return torch.matmul(m.transpose(0, 1), m)
    m_coo = m if m.layout == torch.sparse_coo else m.to_sparse_coo()
    w = torch.sparse.mm(m_coo.transpose(0, 1), m_coo)
    return w.coalesce()


def _symmetrize(w: torch.Tensor) -> torch.Tensor:
    if w.layout == torch.strided:
        return 0.5 * (w + w.transpose(0, 1))
    w_coo = w if w.layout == torch.sparse_coo else w.to_sparse_coo()
    ws = (w_coo + w_coo.transpose(0, 1)).coalesce()
    vals = ws.values() * 0.5
    return torch.sparse_coo_tensor(ws.indices(), vals, ws.shape, device=ws.device, dtype=ws.dtype).coalesce()


def _prune_top_r_sparse(w: torch.Tensor, top_r: int) -> torch.Tensor:
    if top_r <= 0:
        return w.coalesce()
    w = w.coalesce()
    idx = w.indices()
    vals = w.values()
    rows = idx[0]
    cols = idx[1]
    kept: list[torch.Tensor] = []
    for row in torch.unique(rows):
        mask = rows == row
        row_cols = cols[mask]
        row_vals = vals[mask]
        if row_vals.numel() <= top_r:
            kept.append(torch.nonzero(mask, as_tuple=False).squeeze(1))
            continue
        choose = torch.topk(torch.abs(row_vals), k=int(top_r), largest=True, sorted=False).indices
        original = torch.nonzero(mask, as_tuple=False).squeeze(1)[choose]
        kept.append(original)
    if not kept:
        return w
    keep_idx = torch.cat(kept)
    new_idx = idx[:, keep_idx]
    new_vals = vals[keep_idx]
    return torch.sparse_coo_tensor(new_idx, new_vals, w.shape, dtype=w.dtype, device=w.device).coalesce()


def _prune_top_r_dense(w: torch.Tensor, top_r: int) -> torch.Tensor:
    if top_r <= 0 or top_r >= int(w.shape[1]):
        return w
    out = torch.zeros_like(w)
    vals, cols = torch.topk(torch.abs(w), k=int(top_r), dim=1, largest=True, sorted=False)
    row_ids = torch.arange(w.shape[0], device=w.device).unsqueeze(1).expand_as(cols)
    out[row_ids, cols] = w[row_ids, cols]
    # Preserve explicit diagonal entries.
    diag_ids = torch.arange(w.shape[0], device=w.device)
    out[diag_ids, diag_ids] = w[diag_ids, diag_ids]
    _ = vals
    return out


def _confidence_from_matrix(m: torch.Tensor, mode: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    vocab = int(m.shape[1])
    if mode == CONFIDENCE_MODE_ALL_ONES:
        return torch.ones((vocab,), dtype=dtype, device=device)
    if m.layout == torch.strided:
        counts = (m != 0).sum(dim=0).to(dtype=dtype, device=device)
    else:
        m_coo = m if m.layout == torch.sparse_coo else m.to_sparse_coo()
        cols = m_coo.indices()[1].to(torch.long)
        counts = torch.bincount(cols, minlength=vocab).to(dtype=dtype, device=device)
    return torch.sqrt(counts)


def _matvec_w(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if w.layout == torch.strided:
        return torch.matmul(w, x)
    w_coo = w if w.layout == torch.sparse_coo else w.to_sparse_coo()
    return torch.sparse.mm(w_coo, x.unsqueeze(1)).squeeze(1)


def _slice_sparse_rows_coo(w: torch.Tensor, start: int, end: int) -> torch.Tensor:
    w_coo = w if w.layout == torch.sparse_coo else w.to_sparse_coo()
    w_coo = w_coo.coalesce()
    idx = w_coo.indices()
    vals = w_coo.values()
    rows = idx[0]
    cols = idx[1]
    mask = (rows >= int(start)) & (rows < int(end))
    if int(mask.sum().item()) == 0:
        empty_idx = torch.zeros((2, 0), dtype=torch.long, device=w_coo.device)
        empty_vals = torch.zeros((0,), dtype=w_coo.dtype, device=w_coo.device)
        return torch.sparse_coo_tensor(
            empty_idx,
            empty_vals,
            (int(end - start), int(w.shape[1])),
            dtype=w_coo.dtype,
            device=w_coo.device,
        ).coalesce()
    local_rows = rows[mask] - int(start)
    new_idx = torch.stack((local_rows, cols[mask]), dim=0)
    new_vals = vals[mask]
    return torch.sparse_coo_tensor(
        new_idx,
        new_vals,
        (int(end - start), int(w.shape[1])),
        dtype=w_coo.dtype,
        device=w_coo.device,
    ).coalesce()


def _split_row_bounds(n_rows: int, parts: int) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    for i in range(parts):
        start = (int(n_rows) * i) // int(parts)
        end = (int(n_rows) * (i + 1)) // int(parts)
        if end > start:
            bounds.append((start, end))
    return bounds


def _degree_from_w(w: torch.Tensor) -> torch.Tensor:
    if w.layout == torch.strided:
        return w.sum(dim=1)
    w_coo = w if w.layout == torch.sparse_coo else w.to_sparse_coo()
    rows = w_coo.indices()[0].to(torch.long)
    vals = w_coo.values()
    out = torch.zeros((w.shape[0],), dtype=w.dtype, device=w.device)
    out.index_add_(0, rows, vals)
    return out


def _conjugate_gradient(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    x0: torch.Tensor | None = None,
    *,
    max_iters: int,
    rtol: float,
    atol: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    p = r.clone()
    rr_old = torch.dot(r, r)
    b_norm = float(torch.linalg.norm(b).item())
    tol = max(float(atol), float(rtol) * max(b_norm, 1.0))
    res_norm = float(torch.sqrt(torch.clamp(rr_old, min=0.0)).item())
    if res_norm <= tol:
        return x, {"iterations": 0, "converged": True, "final_residual_l2": res_norm, "tolerance_l2": tol}

    converged = False
    iters = 0
    for iters in range(1, int(max_iters) + 1):
        ap = matvec(p)
        denom = torch.dot(p, ap)
        if float(torch.abs(denom).item()) <= 1e-30:
            break
        alpha = rr_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        rr_new = torch.dot(r, r)
        res_norm = float(torch.sqrt(torch.clamp(rr_new, min=0.0)).item())
        if res_norm <= tol:
            converged = True
            rr_old = rr_new
            break
        beta = rr_new / rr_old
        p = r + beta * p
        rr_old = rr_new
    return x, {
        "iterations": int(iters),
        "converged": bool(converged),
        "final_residual_l2": float(res_norm),
        "tolerance_l2": float(tol),
    }


def _solve_laplacian_smoothed(
    *,
    delta_raw: torch.Tensor,
    w: torch.Tensor,
    c: torch.Tensor,
    lambda_smooth: float,
    max_iters: int,
    rtol: float,
    atol: float,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    degree = _degree_from_w(w).to(delta_raw.dtype)
    rhs = c * delta_raw

    lambda_tensor = torch.tensor(float(lambda_smooth), dtype=delta_raw.dtype, device=delta_raw.device)

    def matvec(x: torch.Tensor) -> torch.Tensor:
        wx = _matvec_w(w, x)
        lap_x = degree * x - wx
        return (c * x) + (lambda_tensor * lap_x)

    sol, stats = _conjugate_gradient(matvec, rhs, max_iters=max_iters, rtol=rtol, atol=atol)
    stats = {
        **stats,
        "backend": "single_device",
    }
    return sol, stats, degree


def _solve_laplacian_smoothed_multi_gpu(
    *,
    delta_raw: torch.Tensor,
    w: torch.Tensor,
    c: torch.Tensor,
    lambda_smooth: float,
    max_iters: int,
    rtol: float,
    atol: float,
    devices: list[str],
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
    if not devices:
        raise ValueError("devices cannot be empty for multi-GPU solve.")
    if len(devices) <= 1:
        return _solve_laplacian_smoothed(
            delta_raw=delta_raw,
            w=w,
            c=c,
            lambda_smooth=lambda_smooth,
            max_iters=max_iters,
            rtol=rtol,
            atol=atol,
        )
    if not all(d.startswith("cuda:") for d in devices):
        raise ValueError(f"Multi-GPU solve requires CUDA-only device list, got: {devices}")

    n = int(delta_raw.shape[0])
    bounds = _split_row_bounds(n_rows=n, parts=len(devices))
    if len(bounds) <= 1:
        return _solve_laplacian_smoothed(
            delta_raw=delta_raw,
            w=w,
            c=c,
            lambda_smooth=lambda_smooth,
            max_iters=max_iters,
            rtol=rtol,
            atol=atol,
        )

    degree = _degree_from_w(w).to(delta_raw.dtype)
    rhs = (c * delta_raw).detach().to("cpu")
    c_cpu = c.detach().to("cpu")
    degree_cpu = degree.detach().to("cpu")
    w_cpu = w.detach().to("cpu")

    shard_states: list[dict[str, Any]] = []
    for shard_idx, (start, end) in enumerate(bounds):
        dev = devices[shard_idx]
        if w_cpu.layout == torch.strided:
            w_shard = w_cpu[start:end, :].contiguous()
            w_shard_dev = w_shard.to(device=dev, dtype=delta_raw.dtype)
            w_nnz = int((w_shard != 0).sum().item())
        else:
            w_shard = _slice_sparse_rows_coo(w_cpu, start, end)
            w_shard_dev = w_shard.to(device=dev, dtype=delta_raw.dtype)
            w_nnz = int(w_shard._nnz())
        c_slice = c_cpu[start:end].to(device=dev, dtype=delta_raw.dtype)
        degree_slice = degree_cpu[start:end].to(device=dev, dtype=delta_raw.dtype)
        shard_states.append(
            {
                "device": dev,
                "rows_start": int(start),
                "rows_end_exclusive": int(end),
                "rows_assigned": int(end - start),
                "w_nnz": int(w_nnz),
                "w_shard": w_shard_dev,
                "c_slice": c_slice,
                "degree_slice": degree_slice,
                "matvec_calls": 0,
                "matvec_time_sec": 0.0,
            }
        )

    lambda_tensor = torch.tensor(float(lambda_smooth), dtype=delta_raw.dtype)
    total_matvec_calls = 0
    total_matvec_time_sec = 0.0

    def matvec_multi(x_cpu: torch.Tensor) -> torch.Tensor:
        nonlocal total_matvec_calls
        nonlocal total_matvec_time_sec
        out_cpu = torch.empty_like(x_cpu)
        call_started = time.perf_counter()
        for shard in shard_states:
            local_started = time.perf_counter()
            dev = shard["device"]
            start = int(shard["rows_start"])
            end = int(shard["rows_end_exclusive"])
            x_dev = x_cpu.to(device=dev, dtype=delta_raw.dtype, non_blocking=False)
            wx_slice = _matvec_w(shard["w_shard"], x_dev)
            x_local = x_dev[start:end]
            out_slice = (shard["c_slice"] * x_local) + (
                lambda_tensor.to(device=dev) * (shard["degree_slice"] * x_local - wx_slice)
            )
            out_cpu[start:end] = out_slice.to("cpu")
            elapsed = float(time.perf_counter() - local_started)
            shard["matvec_calls"] = int(shard["matvec_calls"]) + 1
            shard["matvec_time_sec"] = float(shard["matvec_time_sec"]) + elapsed
        total_matvec_calls += 1
        total_matvec_time_sec += float(time.perf_counter() - call_started)
        return out_cpu

    sol_cpu, cg_stats = _conjugate_gradient(
        matvec_multi,
        rhs,
        max_iters=max_iters,
        rtol=rtol,
        atol=atol,
    )
    solve_stats: dict[str, Any] = {
        **cg_stats,
        "backend": "multi_gpu_row_sharded",
        "matvec_calls": int(total_matvec_calls),
        "matvec_time_sec": float(total_matvec_time_sec),
        "per_device_stats": [
            {
                "device": str(s["device"]),
                "rows_start": int(s["rows_start"]),
                "rows_end_exclusive": int(s["rows_end_exclusive"]),
                "rows_assigned": int(s["rows_assigned"]),
                "w_nnz": int(s["w_nnz"]),
                "matvec_calls": int(s["matvec_calls"]),
                "matvec_time_sec": float(s["matvec_time_sec"]),
            }
            for s in shard_states
        ],
    }
    return sol_cpu.to(delta_raw.device), solve_stats, degree


def main() -> None:
    started = time.time()
    args = _parse_args()

    tau = float(args.tau)
    lambda_smooth = float(args.lambda_smooth)
    eps = float(args.eps)
    top_r = int(args.top_r)
    max_iters = int(args.max_iters)
    rtol = float(args.rtol)
    atol = float(args.atol)
    if tau <= 0.0:
        raise ValueError(f"--tau must be > 0, got {tau}")
    if lambda_smooth < 0.0:
        raise ValueError(f"--lambda-smooth must be >= 0, got {lambda_smooth}")
    if eps <= 0.0:
        raise ValueError(f"--eps must be > 0, got {eps}")
    if top_r < 0:
        raise ValueError(f"--top-r must be >= 0, got {top_r}")
    if max_iters <= 0:
        raise ValueError(f"--max-iters must be > 0, got {max_iters}")
    if rtol < 0.0 or atol < 0.0:
        raise ValueError("--rtol and --atol must be non-negative.")

    dtype = _resolve_dtype(args.dtype)
    devices = _parse_devices(args.devices)
    run_device = torch.device(devices[0])
    use_multi_gpu_solve = len(devices) > 1 and all(d.startswith("cuda:") for d in devices)
    if use_multi_gpu_solve:
        log.info("Using multi-GPU row-sharded CG solve across devices=%s", devices)
    elif len(devices) > 1:
        log.info("Non-CUDA mixed devices detected; falling back to first device solve on %s", run_device)

    vector_path = Path(args.vector_pt).expanduser().resolve()
    matrix_path = Path(args.matrix_pt).expanduser().resolve()
    output_path = Path(args.output_pt).expanduser().resolve()
    metadata_path = _output_metadata_path(output_path)

    vector = _load_tensor(vector_path).detach().to("cpu")
    matrix = _load_tensor(matrix_path).detach().to("cpu")
    _validate_inputs(vector, matrix)

    vector = vector.to(dtype=dtype, device=run_device)
    matrix = matrix.to(device=run_device, dtype=dtype)

    clamped_vec = torch.clamp(vector, min=eps)
    num_vector_non_positive = int((vector <= 0).sum().item())
    scaled = torch.exp(torch.log(clamped_vec) / tau)
    z = _left_multiply_vector(scaled, matrix)
    log_input = torch.clamp(eps + z, min=eps)
    num_prelog_non_positive = int(((eps + z) <= 0).sum().item())
    delta_raw = torch.log(log_input)
    delta_raw = delta_raw - delta_raw.mean()
    if not bool(torch.isfinite(delta_raw).all()):
        raise ValueError("delta_raw contains non-finite values.")

    w = _build_similarity(matrix)
    w = _symmetrize(w)
    if top_r > 0:
        if w.layout == torch.strided:
            w = _prune_top_r_dense(w, top_r=top_r)
        else:
            w = _prune_top_r_sparse(w if w.layout == torch.sparse_coo else w.to_sparse_coo(), top_r=top_r)
        w = _symmetrize(w)
    c = _confidence_from_matrix(matrix, mode=str(args.confidence_mode), dtype=dtype, device=run_device)

    if use_multi_gpu_solve:
        delta_smooth, solve_stats, degree = _solve_laplacian_smoothed_multi_gpu(
            delta_raw=delta_raw,
            w=w,
            c=c,
            lambda_smooth=lambda_smooth,
            max_iters=max_iters,
            rtol=rtol,
            atol=atol,
            devices=devices,
        )
    else:
        delta_smooth, solve_stats, degree = _solve_laplacian_smoothed(
            delta_raw=delta_raw,
            w=w,
            c=c,
            lambda_smooth=lambda_smooth,
            max_iters=max_iters,
            rtol=rtol,
            atol=atol,
        )
    delta_smooth = delta_smooth - delta_smooth.mean()
    if not bool(torch.isfinite(delta_smooth).all()):
        raise ValueError("delta_smooth contains non-finite values.")

    output = delta_smooth.to(torch.float32).detach().to("cpu")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)

    if w.layout == torch.strided:
        w_nnz = int((w != 0).sum().item())
        w_layout = "torch.strided"
    else:
        w_nnz = int(w._nnz())
        w_layout = "torch.sparse_coo"

    metadata: dict[str, Any] = {
        "designation": "transform_laplacian_smoothing",
        "vector_pt_path": str(vector_path),
        "matrix_pt_path": str(matrix_path),
        "output_pt_path": str(output_path),
        "tau": float(tau),
        "lambda_smooth": float(lambda_smooth),
        "eps": float(eps),
        "top_r": int(top_r),
        "confidence_mode": str(args.confidence_mode),
        "devices": devices,
        "run_device": str(run_device),
        "multi_gpu_solve_enabled": bool(use_multi_gpu_solve),
        "dtype": str(dtype).replace("torch.", ""),
        "vector_shape": [int(x) for x in vector.shape],
        "matrix_shape": [int(x) for x in matrix.shape],
        "matrix_layout": str(matrix.layout),
        "w_layout": w_layout,
        "w_nnz": int(w_nnz),
        "num_vector_non_positive_clamped": int(num_vector_non_positive),
        "num_prelog_non_positive_clamped": int(num_prelog_non_positive),
        "degree_min": float(degree.min().item()),
        "degree_max": float(degree.max().item()),
        "delta_raw_min": float(delta_raw.min().item()),
        "delta_raw_max": float(delta_raw.max().item()),
        "output_shape": [int(x) for x in output.shape],
        "output_min": float(output.min().item()),
        "output_max": float(output.max().item()),
        "solver": {
            "name": "conjugate_gradient",
            "max_iters": int(max_iters),
            "rtol": float(rtol),
            "atol": float(atol),
            **solve_stats,
        },
        "runtime_sec": float(time.time() - started),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved output vector to %s", output_path)
    log.info("Saved metadata to %s", metadata_path)
    print(f"output: {output_path}")
    print(f"metadata: {metadata_path}")
    print(f"device: {run_device}")
    print(f"multi_gpu_solve_enabled: {use_multi_gpu_solve}")


if __name__ == "__main__":
    main()
