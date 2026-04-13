#!/usr/bin/env python3
"""Cluster LLM vocabulary embeddings with KMeans.

This script is separate from build_clusters.py (which clusters sentence
embeddings from generated corpus strings). Here we directly cluster the model's
token embedding matrix and emit token_id -> cluster_id artifacts.
"""

from __future__ import annotations

import csv
import math
import json
import logging
import os
import sys
import sysconfig
import site
import tempfile
import time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_int,
    get_int_list,
    get_str,
    load_config,
    require_designation,
    require_split_yaml_path,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from pca_embeddings import extract_embeddings, fit_pca, l2_normalize_rows, reduce_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

METRIC_WCSS = "wcss"
METRIC_SILHOUETTE = "silhouette"
METRIC_CH = "calinski_harabasz"
METRIC_PRIORITY = [METRIC_SILHOUETTE, METRIC_CH, METRIC_WCSS]
METRIC_LABELS = {
    METRIC_WCSS: "WCSS (lower better)",
    METRIC_SILHOUETTE: "Silhouette (higher better)",
    METRIC_CH: "Calinski-Harabasz (higher better)",
}


def _prepend_rapids_ld_library_path() -> None:
    """Put pip-shipped libcuml and nvidia-* libs on LD_LIBRARY_PATH (RAPIDS via pip)."""
    roots: set[str] = set(site.getsitepackages())
    roots.add(sysconfig.get_path("platlib"))
    roots.add(sysconfig.get_path("purelib"))
    user = site.getusersitepackages()
    if user:
        roots.add(user)
    subdirs = (
        "libcuml/lib64",
        "libcuml/lib",
        "nvidia/nvjitlink/lib",
        "nvidia/cusparse/lib",
        "nvidia/cuda_runtime/lib",
    )
    entries: list[str] = []
    seen: set[str] = set()
    for root in sorted(roots):
        base = Path(root)
        for rel in subdirs:
            p = base / rel
            if p.is_dir():
                s = str(p.resolve())
                if s not in seen:
                    seen.add(s)
                    entries.append(s)
    if not entries:
        return
    prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(entries + ([prev] if prev else []))


def _build_k_list(cfg: dict[str, str]) -> list[int]:
    listed = get_int_list(cfg, "CLUSTER_VOCAB_K_LIST")
    if listed:
        ks = sorted(set(listed))
    else:
        k_min = get_int(cfg, "CLUSTER_VOCAB_K_MIN", 0)
        k_max = get_int(cfg, "CLUSTER_VOCAB_K_MAX", 0)
        k_step = get_int(cfg, "CLUSTER_VOCAB_K_STEP", 32)
        if k_min > 0 and k_max >= k_min:
            if k_step <= 0:
                raise ValueError("CLUSTER_VOCAB_K_STEP must be > 0")
            ks = list(range(k_min, k_max + 1, k_step))
        else:
            ks = [get_int(cfg, "CLUSTER_VOCAB_K", 256)]

    for k in ks:
        if k < 2:
            raise ValueError(f"Invalid K={k}; must be >= 2")
    return ks


def _fit_and_score(
    embeddings: np.ndarray,
    k: int,
    seed: int,
    silhouette_sample_size: int,
    enabled_metrics: set[str],
) -> tuple[KMeans, np.ndarray, dict[str, float]]:
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(embeddings).astype(np.int32)

    scores: dict[str, float] = {"k": float(k)}
    if METRIC_WCSS in enabled_metrics:
        scores[METRIC_WCSS] = float(km.inertia_)
    if METRIC_SILHOUETTE in enabled_metrics:
        if silhouette_sample_size > 0:
            scores[METRIC_SILHOUETTE] = float(
                silhouette_score(
                    embeddings,
                    labels,
                    sample_size=min(silhouette_sample_size, embeddings.shape[0]),
                    random_state=seed,
                )
            )
        else:
            scores[METRIC_SILHOUETTE] = float(silhouette_score(embeddings, labels))
    if METRIC_CH in enabled_metrics:
        scores[METRIC_CH] = float(calinski_harabasz_score(embeddings, labels))
    return km, labels, scores


def _parse_gpu_ids(raw: str) -> list[int]:
    ids: list[int] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        ids.append(int(item))
    if not ids:
        raise ValueError("CLUSTER_VOCAB_GPU_IDS must provide at least one GPU id in cuML mode")
    return ids


def _score_labels_cpu(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int,
    silhouette_sample_size: int,
    enabled_metrics: set[str],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    if METRIC_SILHOUETTE in enabled_metrics:
        if silhouette_sample_size > 0:
            scores[METRIC_SILHOUETTE] = float(
                silhouette_score(
                    embeddings,
                    labels,
                    sample_size=min(silhouette_sample_size, embeddings.shape[0]),
                    random_state=seed,
                )
            )
        else:
            scores[METRIC_SILHOUETTE] = float(silhouette_score(embeddings, labels))
    if METRIC_CH in enabled_metrics:
        scores[METRIC_CH] = float(calinski_harabasz_score(embeddings, labels))
    return scores


def _cuml_worker_fit(
    features_path: str,
    k: int,
    gpu_id: int,
    seed: int,
    silhouette_sample_size: int,
    use_gpu_metrics: bool,
    enabled_metrics: list[str],
    with_labels: bool = False,
) -> dict[str, object]:
    start = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    try:
        import cupy as cp
        from cuml.cluster import KMeans as CuKMeans
    except Exception as exc:
        raise RuntimeError(
            "cuML backend requested but cupy/cuml imports failed. Install RAPIDS + CuPy matching your CUDA."
        ) from exc

    features = np.load(features_path, mmap_mode="r")
    x_cpu = np.asarray(features, dtype=np.float32)
    x_gpu = cp.asarray(x_cpu)

    km = CuKMeans(n_clusters=k, random_state=seed, n_init=10)
    labels_gpu = km.fit_predict(x_gpu)
    labels = cp.asnumpy(labels_gpu).astype(np.int32)
    inertia = float(km.inertia_)

    enabled = set(enabled_metrics)
    score_parts: dict[str, float] = {}
    if METRIC_WCSS in enabled:
        score_parts[METRIC_WCSS] = inertia

    # Metrics default to CPU path for parity with sklearn behavior.
    if use_gpu_metrics and (METRIC_SILHOUETTE in enabled or METRIC_CH in enabled):
        try:
            from cuml.metrics.cluster import calinski_harabasz_score as cuml_calinski_harabasz_score
            from cuml.metrics.cluster import silhouette_score as cuml_silhouette_score

            if METRIC_SILHOUETTE in enabled:
                if silhouette_sample_size > 0 and silhouette_sample_size < x_gpu.shape[0]:
                    rng = np.random.default_rng(seed)
                    idx = rng.choice(x_gpu.shape[0], size=silhouette_sample_size, replace=False)
                    idx_gpu = cp.asarray(idx)
                    score_parts[METRIC_SILHOUETTE] = float(cuml_silhouette_score(x_gpu[idx_gpu], labels_gpu[idx_gpu]))
                else:
                    score_parts[METRIC_SILHOUETTE] = float(cuml_silhouette_score(x_gpu, labels_gpu))
            if METRIC_CH in enabled:
                score_parts[METRIC_CH] = float(cuml_calinski_harabasz_score(x_gpu, labels_gpu))
        except Exception as exc:
            log.warning(
                "GPU metric computation failed for K=%s on GPU %s (%s). Falling back to sklearn CPU metrics.",
                k,
                gpu_id,
                exc,
            )
            score_parts.update(_score_labels_cpu(x_cpu, labels, seed, silhouette_sample_size, enabled))
    else:
        score_parts.update(_score_labels_cpu(x_cpu, labels, seed, silhouette_sample_size, enabled))

    elapsed = time.perf_counter() - start
    scores = {
        "k": float(k),
        **score_parts,
        "runtime_sec": float(elapsed),
        "gpu_id": float(gpu_id),
    }
    payload: dict[str, object] = {
        "scores": scores
    }
    if with_labels:
        centers = cp.asnumpy(km.cluster_centers_).astype(np.float32)
        payload["labels"] = labels
        payload["model"] = {
            "backend": "cuml",
            "n_clusters": int(k),
            "random_state": int(seed),
            "gpu_id": int(gpu_id),
            "cluster_centers": centers,
            "inertia": inertia,
        }
    return payload


def _run_cuml_k_sweep(
    features: np.ndarray,
    ks: list[int],
    gpu_ids: list[int],
    workers: int,
    seed: int,
    silhouette_sample_size: int,
    use_gpu_metrics: bool,
    enabled_metrics: list[str],
    out_dir: Path,
    plot_enable: bool,
) -> list[dict[str, float]]:
    with tempfile.NamedTemporaryFile(prefix="vocab_features_", suffix=".npy", delete=False) as tmp:
        features_path = tmp.name
    try:
        np.save(features_path, np.asarray(features, dtype=np.float32))
        assignments: list[tuple[int, int]] = [(k, gpu_ids[idx % len(gpu_ids)]) for idx, k in enumerate(ks)]
        results_by_k: dict[int, dict[str, float]] = {}

        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            future_map = {
                pool.submit(
                    _cuml_worker_fit,
                    features_path,
                    k,
                    gpu_id,
                    seed,
                    silhouette_sample_size,
                    use_gpu_metrics,
                    enabled_metrics,
                    False,
                ): (k, gpu_id)
                for (k, gpu_id) in assignments
            }
            for fut in as_completed(future_map):
                k, gpu_id = future_map[fut]
                result = fut.result()
                scores = result["scores"]
                assert isinstance(scores, dict)
                score_dict = {str(k2): float(v) for k2, v in scores.items()}
                results_by_k[k] = score_dict
                ordered_metrics = [results_by_k[key] for key in sorted(results_by_k)]
                _write_metrics(ordered_metrics, out_dir, enabled_metrics)
                if plot_enable:
                    _plot_metrics(ordered_metrics, out_dir, enabled_metrics)
                log.info("K=%s (GPU=%s): %s", k, gpu_id, _format_metric_log_line(score_dict, enabled_metrics))
        return [results_by_k[key] for key in sorted(results_by_k)]
    finally:
        if os.path.exists(features_path):
            os.remove(features_path)


def _fit_cuml_chosen_k(
    features: np.ndarray,
    chosen_k: int,
    gpu_id: int,
    seed: int,
    silhouette_sample_size: int,
    use_gpu_metrics: bool,
    enabled_metrics: list[str],
) -> tuple[dict[str, object], np.ndarray, dict[str, float]]:
    with tempfile.NamedTemporaryFile(prefix="vocab_features_", suffix=".npy", delete=False) as tmp:
        features_path = tmp.name
    try:
        np.save(features_path, np.asarray(features, dtype=np.float32))
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            fut = pool.submit(
                _cuml_worker_fit,
                features_path,
                chosen_k,
                gpu_id,
                seed,
                silhouette_sample_size,
                use_gpu_metrics,
                enabled_metrics,
                True,
            )
            result = fut.result()
        model = result["model"]
        labels = result["labels"]
        scores = result["scores"]
        assert isinstance(model, dict)
        assert isinstance(labels, np.ndarray)
        assert isinstance(scores, dict)
        score_dict = {str(k2): float(v) for k2, v in scores.items()}
        return model, labels, score_dict
    finally:
        if os.path.exists(features_path):
            os.remove(features_path)


def _choose_k(metrics: list[dict[str, float]], enabled_metrics: list[str], override_k: int = 0) -> int:
    ks = [int(m["k"]) for m in metrics]
    if override_k > 0:
        if override_k not in ks:
            raise ValueError(f"CLUSTER_VOCAB_CHOSEN_K={override_k} was not evaluated; Ks={ks}")
        return override_k

    ranking_metrics = [m for m in METRIC_PRIORITY if m in enabled_metrics]
    if not ranking_metrics:
        raise ValueError("At least one CLUSTER_VOCAB_METRIC_* option must be enabled")

    best = sorted(
        metrics,
        key=lambda row: _k_sort_key(row, ranking_metrics),
        reverse=True,
    )[0]
    return int(best["k"])


def _k_sort_key(row: dict[str, float], ranking_metrics: list[str]) -> tuple[float, ...]:
    key: list[float] = []
    for metric in ranking_metrics:
        value = float(row[metric])
        if metric == METRIC_WCSS:
            key.append(-value)
        else:
            key.append(value)
    key.append(-float(row["k"]))
    return tuple(key)


def _write_metrics(metrics: list[dict[str, float]], out_dir: Path, enabled_metrics: list[str]) -> None:
    jsonl_path = out_dir / "k_sweep_metrics.jsonl"
    with open(jsonl_path, "w") as f:
        for row in metrics:
            f.write(json.dumps(row) + "\n")

    csv_path = out_dir / "k_sweep_metrics.csv"
    fieldnames = ["k", *enabled_metrics]
    if any("runtime_sec" in row for row in metrics):
        fieldnames.append("runtime_sec")
    if any("gpu_id" in row for row in metrics):
        fieldnames.append("gpu_id")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def _plot_metrics(metrics: list[dict[str, float]], out_dir: Path, enabled_metrics: list[str]) -> None:
    if not enabled_metrics:
        return
    ks = [int(m["k"]) for m in metrics]
    fig, axes = plt.subplots(len(enabled_metrics), 1, figsize=(8, 3.2 * len(enabled_metrics)), sharex=True)
    if len(enabled_metrics) == 1:
        axes = [axes]

    for idx, metric in enumerate(enabled_metrics):
        vals = [m[metric] for m in metrics]
        axes[idx].plot(ks, vals, marker="o")
        axes[idx].set_ylabel(METRIC_LABELS.get(metric, metric))
        axes[idx].grid(True, alpha=0.3)
    axes[-1].set_xlabel("K")

    fig.tight_layout()
    fig.savefig(out_dir / "k_sweep_scores.png", dpi=180)
    plt.close(fig)


def _write_metric_docs(out_dir: Path, enabled_metrics: list[str], k_selection_priority: list[str]) -> None:
    lines = ["# KMeans Sweep Metrics", "", "Enabled metrics:"]
    if METRIC_WCSS in enabled_metrics:
        lines.append("- WCSS (within-cluster sum of squares): lower is tighter clusters.")
    if METRIC_SILHOUETTE in enabled_metrics:
        lines.append("- Silhouette score: higher means better separation and cohesion.")
    if METRIC_CH in enabled_metrics:
        lines.append("- Calinski-Harabasz score: higher usually indicates better defined clusters.")
    lines.extend(
        [
            "",
            "Auto K-selection priority:",
            f"- {', '.join(k_selection_priority)}, then lower K as tie-break.",
            "",
            "Notes:",
            "- WCSS usually decreases as K grows, so it is best used with another metric.",
        ]
    )
    doc = "\n".join(lines) + "\n"
    with open(out_dir / "kmeans_metric_notes.md", "w") as f:
        f.write(doc)


def _enabled_metric_names(cfg: dict[str, str]) -> list[str]:
    enabled: list[str] = []
    if get_bool(cfg, "CLUSTER_VOCAB_METRIC_WCSS", True):
        enabled.append(METRIC_WCSS)
    if get_bool(cfg, "CLUSTER_VOCAB_METRIC_SILHOUETTE", True):
        enabled.append(METRIC_SILHOUETTE)
    if get_bool(cfg, "CLUSTER_VOCAB_METRIC_CALINSKI_HARABASZ", True):
        enabled.append(METRIC_CH)
    if not enabled:
        raise ValueError("At least one of CLUSTER_VOCAB_METRIC_WCSS/SILHOUETTE/CALINSKI_HARABASZ must be enabled")
    return enabled


def _selection_priority(enabled_metrics: list[str]) -> list[str]:
    return [m for m in METRIC_PRIORITY if m in enabled_metrics]


def _format_metric_log_line(scores: dict[str, float], enabled_metrics: list[str]) -> str:
    parts = [f"{name}={scores[name]:.6f}" if name != METRIC_WCSS else f"{name}={scores[name]:.3f}" for name in enabled_metrics if name in scores]
    if "runtime_sec" in scores:
        parts.append(f"runtime_sec={scores['runtime_sec']:.2f}")
    if "gpu_id" in scores:
        parts.append(f"gpu_id={int(scores['gpu_id'])}")
    return ", ".join(parts)


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "build-vocab-clusters")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))

    output_root = get_str(cfg, "CLUSTER_VOCAB_OUTPUT_DIR", "")
    if not output_root:
        output_root = get_str(cfg, "OUTPUT_DIR", "outputs") + "/clusters_vocab"

    embed_source = get_str(cfg, "CLUSTER_VOCAB_EMBED_SOURCE", "input_embedding")
    normalize = get_bool(cfg, "CLUSTER_VOCAB_NORMALIZE", True)
    pca_enable = get_bool(cfg, "CLUSTER_VOCAB_PCA_ENABLE", False)
    pca_dim = get_int(cfg, "CLUSTER_VOCAB_PCA_DIM", 256)
    pca_whiten = get_bool(cfg, "CLUSTER_VOCAB_PCA_WHITEN", False)
    seed = get_int(cfg, "CLUSTER_VOCAB_SEED", 42)
    chosen_k_override = get_int(cfg, "CLUSTER_VOCAB_CHOSEN_K", 0)
    plot_enable = get_bool(cfg, "CLUSTER_VOCAB_PLOT_ENABLE", True)
    silhouette_sample_size = get_int(cfg, "CLUSTER_VOCAB_METRIC_SAMPLE_SIZE", 10000)
    backend = "cuml" if get_bool(cfg, "CLUSTER_VOCAB_BACKEND_CUML", False) else "sklearn"
    gpu_ids_raw = get_str(cfg, "CLUSTER_VOCAB_GPU_IDS", "0,1,2,3")
    workers_cfg = get_int(cfg, "CLUSTER_VOCAB_WORKERS", 0)
    use_gpu_metrics = get_bool(cfg, "CLUSTER_VOCAB_USE_GPU_METRICS", False)
    model_device_map = get_str(cfg, "CLUSTER_VOCAB_MODEL_DEVICE_MAP", "").strip()
    enabled_metrics = _enabled_metric_names(cfg)
    selection_priority = _selection_priority(enabled_metrics)
    ks = _build_k_list(cfg)

    if backend == "cuml":
        _prepend_rapids_ld_library_path()
        try:
            import cupy  # noqa: F401
            import cuml  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "CLUSTER_VOCAB_BACKEND_CUML is enabled but cupy/cuml are unavailable. "
                "Install RAPIDS + CuPy versions that match your CUDA toolkit."
            ) from exc

    np.random.seed(seed)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_root) / f"clusters_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    log.info(
        "Loading embeddings from model=%s, source=%s, device=%s, backend=%s, metrics=%s",
        model_name,
        embed_source,
        device,
        backend,
        enabled_metrics,
    )
    embeddings = extract_embeddings(
        model_name=model_name,
        device=device,
        trust_remote_code=trust_remote,
        source=embed_source,
        model_device_map=model_device_map or None,
    ).astype(np.float32)

    vocab_size, input_dim = embeddings.shape
    if normalize:
        embeddings = l2_normalize_rows(embeddings)

    pca_model = None
    features = embeddings
    if pca_enable:
        if pca_dim <= 1 or pca_dim > input_dim:
            raise ValueError(f"Invalid CLUSTER_VOCAB_PCA_DIM={pca_dim}; expected in [2, {input_dim}]")
        pca_model = fit_pca(embeddings, pca_dim, pca_whiten, seed)
        features = reduce_embeddings(pca_model, embeddings).astype(np.float32)
        log.info(f"PCA enabled: {input_dim} -> {features.shape[1]}")

    if max(ks) >= vocab_size:
        raise ValueError(f"Max K={max(ks)} must be < vocab_size={vocab_size}")

    metrics: list[dict[str, float]] = []
    chosen_model: object | None = None
    token_to_cluster: np.ndarray | None = None
    chosen_scores: dict[str, float] | None = None
    _write_metric_docs(out_dir, enabled_metrics, selection_priority)
    if backend == "cuml":
        gpu_ids = _parse_gpu_ids(gpu_ids_raw)
        workers = workers_cfg if workers_cfg > 0 else len(gpu_ids)
        workers = max(1, min(workers, len(ks)))
        log.info("cuML backend enabled: gpu_ids=%s workers=%s", gpu_ids, workers)
        metrics = _run_cuml_k_sweep(
            features=features,
            ks=ks,
            gpu_ids=gpu_ids,
            workers=workers,
            seed=seed,
            silhouette_sample_size=silhouette_sample_size,
            use_gpu_metrics=use_gpu_metrics,
            enabled_metrics=enabled_metrics,
            out_dir=out_dir,
            plot_enable=plot_enable,
        )
    else:
        retained_single: tuple[KMeans, np.ndarray] | None = None
        for k in ks:
            log.info(f"Running KMeans for K={k}")
            km, labels, scores = _fit_and_score(features, k, seed, silhouette_sample_size, set(enabled_metrics))
            metrics.append(scores)
            if len(ks) == 1:
                retained_single = (km, labels)
            log.info("K=%s: %s", k, _format_metric_log_line(scores, enabled_metrics))
            # Update sweep artifacts incrementally so users can monitor progress live.
            _write_metrics(metrics, out_dir, enabled_metrics)
            if plot_enable:
                _plot_metrics(metrics, out_dir, enabled_metrics)

    chosen_k = _choose_k(metrics, enabled_metrics, chosen_k_override)
    log.info(f"Chosen K={chosen_k}")

    if backend == "cuml":
        primary_gpu = _parse_gpu_ids(gpu_ids_raw)[0]
        chosen_model, token_to_cluster, chosen_scores = _fit_cuml_chosen_k(
            features=features,
            chosen_k=chosen_k,
            gpu_id=primary_gpu,
            seed=seed,
            silhouette_sample_size=silhouette_sample_size,
            use_gpu_metrics=use_gpu_metrics,
            enabled_metrics=enabled_metrics,
        )
    elif retained_single is not None and len(ks) == 1 and chosen_k == ks[0]:
        chosen_model, token_to_cluster = retained_single
    else:
        chosen_model, token_to_cluster, chosen_scores = _fit_and_score(
            features, chosen_k, seed, silhouette_sample_size, set(enabled_metrics)
        )

    token_to_cluster = token_to_cluster.astype(np.int32)
    cluster_counts = np.bincount(token_to_cluster, minlength=chosen_k)

    np.save(str(out_dir / "token_to_cluster.npy"), token_to_cluster)
    with open(out_dir / "token_to_cluster.json", "w") as f:
        json.dump({str(i): int(c) for i, c in enumerate(token_to_cluster)}, f, indent=2)

    assert chosen_model is not None
    assert token_to_cluster is not None
    joblib.dump(chosen_model, str(out_dir / "kmeans_model.pkl"))
    if pca_model is not None:
        joblib.dump(pca_model, str(out_dir / "pca_model.pkl"))

    per_k_runtime_sec = {str(int(m["k"])): float(m["runtime_sec"]) for m in metrics if "runtime_sec" in m}
    per_k_gpu_id = {str(int(m["k"])): int(math.floor(float(m["gpu_id"]))) for m in metrics if "gpu_id" in m}

    save_metadata(
        out_dir / "metadata.json",
        {
            "llm_model": model_name,
            "embedding_source": embed_source,
            "normalize": normalize,
            "pca_enable": pca_enable,
            "pca_dim": pca_dim if pca_enable else 0,
            "pca_whiten": pca_whiten,
            "seed": seed,
            "vocab_size": int(vocab_size),
            "input_dim": int(input_dim),
            "feature_dim": int(features.shape[1]),
            "evaluated_ks": ks,
            "chosen_k": int(chosen_k),
            "chosen_k_override": int(chosen_k_override),
            "backend": backend,
            "gpu_ids": _parse_gpu_ids(gpu_ids_raw) if backend == "cuml" else [],
            "worker_count": int(workers_cfg if workers_cfg > 0 else (len(_parse_gpu_ids(gpu_ids_raw)) if backend == "cuml" else 1)),
            "enabled_metrics": enabled_metrics,
            "k_selection_priority": selection_priority,
            "chosen_k_runtime_sec": float(chosen_scores["runtime_sec"]) if chosen_scores and "runtime_sec" in chosen_scores else 0.0,
            "chosen_k_gpu_id": int(math.floor(float(chosen_scores["gpu_id"]))) if chosen_scores and "gpu_id" in chosen_scores else -1,
            "per_k_runtime_sec": per_k_runtime_sec,
            "per_k_gpu_id": per_k_gpu_id,
            "silhouette_sample_size": int(silhouette_sample_size),
            "cluster_size_min": int(cluster_counts.min()),
            "cluster_size_max": int(cluster_counts.max()),
            "cluster_size_mean": float(cluster_counts.mean()),
            "timestamp": timestamp,
        },
    )

    log.info(f"Saved vocab cluster artifacts to: {out_dir}")
    log.info(f"Set CLUSTER_MAP_PATH to: {out_dir / 'token_to_cluster.npy'}")
    print(str(out_dir.resolve()))


if __name__ == "__main__":
    main()
