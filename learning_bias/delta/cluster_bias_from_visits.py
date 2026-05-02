#!/usr/bin/env python3
"""Compute visit-count-weighted average token bias for each cluster."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClusterStats:
    cluster_id: int
    weighted_average_bias: float | None
    total_token_visit_count: int
    contributing_token_count: int


@dataclass(frozen=True)
class AggregationDiagnostics:
    rows_read: int
    rows_used: int
    skipped_non_positive_visit_count: int
    skipped_negative_token_id: int
    skipped_missing_cluster_mapping: int
    skipped_missing_bias_value: int
    skipped_invalid_cluster_id: int
    skipped_non_finite_bias: int
    effective_cluster_count: int


def load_token_visit_counts(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"token visit counts file not found: {p}")
    with np.load(p) as data:
        if "token_ids" not in data or "visit_counts" not in data:
            raise ValueError(f"{p} must contain 'token_ids' and 'visit_counts' arrays")
        token_ids = np.asarray(data["token_ids"])
        visit_counts = np.asarray(data["visit_counts"])
    if token_ids.ndim != 1 or visit_counts.ndim != 1:
        raise ValueError("token_ids and visit_counts must both be 1D arrays")
    if token_ids.shape[0] != visit_counts.shape[0]:
        raise ValueError(
            f"shape mismatch: token_ids has {token_ids.shape[0]} rows, "
            f"visit_counts has {visit_counts.shape[0]}"
        )
    if token_ids.dtype.kind not in {"i", "u"}:
        raise TypeError(f"token_ids must be integer dtype, got {token_ids.dtype}")
    if visit_counts.dtype.kind not in {"i", "u"}:
        raise TypeError(f"visit_counts must be integer dtype, got {visit_counts.dtype}")
    return token_ids.astype(np.int64, copy=False), visit_counts.astype(np.int64, copy=False)


def load_token_to_cluster(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"token-to-cluster file not found: {p}")
    token_to_cluster = np.load(p)
    if token_to_cluster.ndim != 1:
        raise ValueError(f"token_to_cluster must be a 1D array, got shape={token_to_cluster.shape}")
    if token_to_cluster.dtype.kind not in {"i", "u"}:
        raise TypeError(f"token_to_cluster must be integer dtype, got {token_to_cluster.dtype}")
    return token_to_cluster.astype(np.int64, copy=False)


def _extract_bias_vector_from_dict(payload: dict[str, Any]) -> np.ndarray:
    preferred = ("delta", "delta_logz", "logz", "bias")
    for key in preferred:
        value = payload.get(key)
        if torch.is_tensor(value):
            arr = value.detach().cpu().numpy()
            if arr.ndim == 1:
                return arr.astype(np.float64, copy=False)
        elif isinstance(value, np.ndarray) and value.ndim == 1:
            return value.astype(np.float64, copy=False)
    one_d_tensors: list[tuple[str, np.ndarray]] = []
    for key, value in payload.items():
        if torch.is_tensor(value):
            arr = value.detach().cpu().numpy()
            if arr.ndim == 1:
                one_d_tensors.append((str(key), arr))
        elif isinstance(value, np.ndarray) and value.ndim == 1:
            one_d_tensors.append((str(key), value))
    if len(one_d_tensors) == 1:
        key, arr = one_d_tensors[0]
        log.warning("Falling back to 1D checkpoint field %r as bias vector.", key)
        return arr.astype(np.float64, copy=False)
    keys = sorted(str(k) for k in payload.keys())
    raise ValueError(
        "Could not infer a 1D bias vector from bias checkpoint dict. "
        f"Tried keys {preferred}; available keys={keys}"
    )


def load_bias_vector(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"bias checkpoint not found: {p}")
    payload = torch.load(str(p), map_location="cpu", weights_only=False)
    if torch.is_tensor(payload):
        arr = payload.detach().cpu().numpy()
        if arr.ndim != 1:
            raise ValueError(f"bias tensor must be 1D, got shape={arr.shape}")
        return arr.astype(np.float64, copy=False)
    if isinstance(payload, dict):
        return _extract_bias_vector_from_dict(payload)
    raise TypeError(f"Unsupported bias checkpoint type: {type(payload)!r}")


def compute_cluster_weighted_bias(
    *,
    token_ids: np.ndarray,
    visit_counts: np.ndarray,
    token_to_cluster: np.ndarray,
    bias_values: np.ndarray,
    include_empty_clusters: bool = True,
    strict: bool = False,
) -> tuple[list[ClusterStats], AggregationDiagnostics]:
    if token_ids.ndim != 1 or visit_counts.ndim != 1:
        raise ValueError("token_ids and visit_counts must be 1D")
    if token_ids.shape[0] != visit_counts.shape[0]:
        raise ValueError("token_ids and visit_counts must have the same length")
    if token_to_cluster.ndim != 1:
        raise ValueError("token_to_cluster must be 1D")
    if bias_values.ndim != 1:
        raise ValueError("bias_values must be 1D")
    if token_to_cluster.shape[0] == 0:
        raise ValueError("token_to_cluster is empty")

    n_rows = int(token_ids.shape[0])
    non_positive_mask = visit_counts <= 0
    negative_token_mask = token_ids < 0

    if strict and np.any(non_positive_mask):
        raise ValueError("visit_counts contains non-positive rows and strict mode is enabled")
    if strict and np.any(negative_token_mask):
        raise ValueError("token_ids contains negative values and strict mode is enabled")

    base_valid = (~non_positive_mask) & (~negative_token_mask)
    valid_token_ids = token_ids[base_valid]
    valid_visit_counts = visit_counts[base_valid]

    missing_cluster_mask = valid_token_ids >= token_to_cluster.shape[0]
    missing_bias_mask = valid_token_ids >= bias_values.shape[0]

    if strict and np.any(missing_cluster_mask):
        raise ValueError("token_ids contains ids outside token_to_cluster range in strict mode")
    if strict and np.any(missing_bias_mask):
        raise ValueError("token_ids contains ids outside bias_values range in strict mode")

    in_range_mask = (~missing_cluster_mask) & (~missing_bias_mask)
    valid_token_ids = valid_token_ids[in_range_mask]
    valid_visit_counts = valid_visit_counts[in_range_mask]
    cluster_ids = token_to_cluster[valid_token_ids]

    invalid_cluster_mask = cluster_ids < 0
    if strict and np.any(invalid_cluster_mask):
        raise ValueError("token_to_cluster contains negative cluster ids for visited tokens in strict mode")
    valid_token_ids = valid_token_ids[~invalid_cluster_mask]
    valid_visit_counts = valid_visit_counts[~invalid_cluster_mask]
    cluster_ids = cluster_ids[~invalid_cluster_mask]
    token_bias = bias_values[valid_token_ids]

    non_finite_bias_mask = ~np.isfinite(token_bias)
    if strict and np.any(non_finite_bias_mask):
        raise ValueError("bias contains non-finite values for visited tokens in strict mode")
    valid_token_ids = valid_token_ids[~non_finite_bias_mask]
    valid_visit_counts = valid_visit_counts[~non_finite_bias_mask]
    cluster_ids = cluster_ids[~non_finite_bias_mask]
    token_bias = token_bias[~non_finite_bias_mask]

    max_cluster = int(np.max(token_to_cluster))
    num_clusters = max_cluster + 1
    if num_clusters <= 0:
        raise ValueError("No non-negative cluster ids found in token_to_cluster")

    weighted_sums = np.bincount(
        cluster_ids,
        weights=(token_bias * valid_visit_counts.astype(np.float64, copy=False)),
        minlength=num_clusters,
    ).astype(np.float64, copy=False)
    total_counts = np.bincount(
        cluster_ids,
        weights=valid_visit_counts.astype(np.float64, copy=False),
        minlength=num_clusters,
    ).astype(np.float64, copy=False)
    if valid_token_ids.size:
        unique_pairs = np.unique(np.stack((cluster_ids, valid_token_ids), axis=1), axis=0)
        contrib_counts = np.bincount(unique_pairs[:, 0], minlength=num_clusters).astype(np.int64, copy=False)
    else:
        contrib_counts = np.zeros((num_clusters,), dtype=np.int64)

    stats: list[ClusterStats] = []
    for cluster_id in range(num_clusters):
        total = int(total_counts[cluster_id])
        contrib = int(contrib_counts[cluster_id])
        if total <= 0:
            if include_empty_clusters:
                stats.append(
                    ClusterStats(
                        cluster_id=cluster_id,
                        weighted_average_bias=None,
                        total_token_visit_count=0,
                        contributing_token_count=0,
                    )
                )
            continue
        stats.append(
            ClusterStats(
                cluster_id=cluster_id,
                weighted_average_bias=float(weighted_sums[cluster_id] / float(total_counts[cluster_id])),
                total_token_visit_count=total,
                contributing_token_count=contrib,
            )
        )

    diagnostics = AggregationDiagnostics(
        rows_read=n_rows,
        rows_used=int(valid_token_ids.shape[0]),
        skipped_non_positive_visit_count=int(np.sum(non_positive_mask)),
        skipped_negative_token_id=int(np.sum(negative_token_mask)),
        skipped_missing_cluster_mapping=int(np.sum(missing_cluster_mask)),
        skipped_missing_bias_value=int(np.sum(missing_bias_mask)),
        skipped_invalid_cluster_id=int(np.sum(invalid_cluster_mask)),
        skipped_non_finite_bias=int(np.sum(non_finite_bias_mask)),
        effective_cluster_count=int(sum(1 for s in stats if s.total_token_visit_count > 0)),
    )
    return stats, diagnostics


def _stats_as_rows(cluster_stats: list[ClusterStats]) -> list[dict[str, Any]]:
    return [asdict(item) for item in cluster_stats]


def write_cluster_stats_json(
    *,
    output_path: str | Path,
    cluster_stats: list[ClusterStats],
    diagnostics: AggregationDiagnostics,
) -> None:
    payload = {
        "clusters": _stats_as_rows(cluster_stats),
        "diagnostics": asdict(diagnostics),
    }
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_cluster_stats_csv(*, output_path: str | Path, cluster_stats: list[ClusterStats]) -> None:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cluster_id",
                "weighted_average_bias",
                "total_token_visit_count",
                "contributing_token_count",
            ],
        )
        writer.writeheader()
        for row in _stats_as_rows(cluster_stats):
            writer.writerow(row)


def build_cluster_bias_vector(
    *,
    cluster_stats: list[ClusterStats],
    num_clusters: int,
    empty_cluster_fill_value: float,
) -> np.ndarray:
    if num_clusters <= 0:
        raise ValueError("num_clusters must be > 0")
    cluster_bias = np.full((num_clusters,), float(empty_cluster_fill_value), dtype=np.float64)
    for item in cluster_stats:
        cid = int(item.cluster_id)
        if cid < 0 or cid >= num_clusters:
            raise ValueError(f"cluster_stats contains out-of-range cluster_id={cid} for num_clusters={num_clusters}")
        if item.weighted_average_bias is not None:
            cluster_bias[cid] = float(item.weighted_average_bias)
    return cluster_bias


def materialize_token_bias_from_clusters(token_to_cluster: np.ndarray, cluster_bias: np.ndarray) -> np.ndarray:
    if token_to_cluster.ndim != 1:
        raise ValueError("token_to_cluster must be 1D")
    if cluster_bias.ndim != 1:
        raise ValueError("cluster_bias must be 1D")
    if token_to_cluster.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if int(np.min(token_to_cluster)) < 0:
        raise ValueError("token_to_cluster contains negative cluster ids")
    if int(np.max(token_to_cluster)) >= cluster_bias.shape[0]:
        raise ValueError("cluster_bias is too small for token_to_cluster mapping")
    return cluster_bias[token_to_cluster].astype(np.float32, copy=False)


def write_eval_closed_form_checkpoint(
    *,
    output_path: str | Path,
    token_bias: np.ndarray,
    cluster_bias: np.ndarray,
    diagnostics: AggregationDiagnostics,
) -> None:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    delta = torch.from_numpy(token_bias.astype(np.float32, copy=False))
    payload = {
        "delta": delta,
        "delta_logz": delta.clone(),
        "metadata": {
            "value_domain": "delta",
            "q_enable": True,
            "logz_enable": True,
            "source": "cluster_bias_from_visits",
            "num_clusters": int(cluster_bias.shape[0]),
            "diagnostics": asdict(diagnostics),
        },
    }
    torch.save(payload, p)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute visit-count-weighted average bias for each token cluster."
    )
    parser.add_argument("--token-visit-counts", required=True, help="Path to *.token_visit_counts.npz")
    parser.add_argument("--token-to-cluster", required=True, help="Path to token_to_cluster.npy")
    parser.add_argument("--bias-pt", required=True, help="Path to bias.pt (tensor or dict checkpoint)")
    parser.add_argument("--output-json", default="", help="Optional output JSON path")
    parser.add_argument("--output-csv", default="", help="Optional output CSV path")
    parser.add_argument(
        "--output-bias-pt",
        default="",
        help="Optional output .pt checkpoint path compatible with eval-closed-form-cp",
    )
    parser.add_argument(
        "--empty-cluster-fill-value",
        type=float,
        default=0.0,
        help="Bias value assigned to clusters with zero effective visit count when writing output-bias-pt",
    )
    parser.add_argument(
        "--omit-empty-clusters",
        action="store_true",
        help="Do not emit clusters that have zero effective visit counts",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on invalid rows instead of skipping with diagnostics",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    token_ids, visit_counts = load_token_visit_counts(args.token_visit_counts)
    token_to_cluster = load_token_to_cluster(args.token_to_cluster)
    bias_values = load_bias_vector(args.bias_pt)

    cluster_stats, diagnostics = compute_cluster_weighted_bias(
        token_ids=token_ids,
        visit_counts=visit_counts,
        token_to_cluster=token_to_cluster,
        bias_values=bias_values,
        include_empty_clusters=not bool(args.omit_empty_clusters),
        strict=bool(args.strict),
    )
    if args.output_json:
        write_cluster_stats_json(
            output_path=args.output_json,
            cluster_stats=cluster_stats,
            diagnostics=diagnostics,
        )
        log.info("Wrote cluster bias stats JSON to %s", args.output_json)
    if args.output_csv:
        write_cluster_stats_csv(output_path=args.output_csv, cluster_stats=cluster_stats)
        log.info("Wrote cluster bias stats CSV to %s", args.output_csv)
    if args.output_bias_pt:
        num_clusters = int(np.max(token_to_cluster)) + 1 if token_to_cluster.size else 0
        cluster_bias = build_cluster_bias_vector(
            cluster_stats=cluster_stats,
            num_clusters=num_clusters,
            empty_cluster_fill_value=float(args.empty_cluster_fill_value),
        )
        token_bias = materialize_token_bias_from_clusters(token_to_cluster, cluster_bias)
        write_eval_closed_form_checkpoint(
            output_path=args.output_bias_pt,
            token_bias=token_bias,
            cluster_bias=cluster_bias,
            diagnostics=diagnostics,
        )
        log.info("Wrote eval-closed-form-cp-compatible bias checkpoint to %s", args.output_bias_pt)

    summary = {
        "clusters": _stats_as_rows(cluster_stats),
        "diagnostics": asdict(diagnostics),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
