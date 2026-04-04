#!/usr/bin/env python3
"""Cluster LLM vocabulary embeddings with KMeans.

This script is separate from build_clusters.py (which clusters sentence
embeddings from generated corpus strings). Here we directly cluster the model's
token embedding matrix and emit token_id -> cluster_id artifacts.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from datetime import datetime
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
)
from pca_embeddings import extract_embeddings, fit_pca, l2_normalize_rows, reduce_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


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
) -> tuple[KMeans, np.ndarray, dict[str, float]]:
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(embeddings).astype(np.int32)

    if silhouette_sample_size > 0:
        sil = float(
            silhouette_score(
                embeddings,
                labels,
                sample_size=min(silhouette_sample_size, embeddings.shape[0]),
                random_state=seed,
            )
        )
    else:
        sil = float(silhouette_score(embeddings, labels))

    ch = float(calinski_harabasz_score(embeddings, labels))
    inertia = float(km.inertia_)
    scores = {
        "k": float(k),
        "wcss": inertia,
        "silhouette": sil,
        "calinski_harabasz": ch,
    }
    return km, labels, scores


def _choose_k(metrics: list[dict[str, float]], override_k: int = 0) -> int:
    ks = [int(m["k"]) for m in metrics]
    if override_k > 0:
        if override_k not in ks:
            raise ValueError(f"CLUSTER_VOCAB_CHOSEN_K={override_k} was not evaluated; Ks={ks}")
        return override_k

    # Auto: best silhouette; tie-break on Calinski-Harabasz; then lower K.
    best = sorted(
        metrics,
        key=lambda m: (m["silhouette"], m["calinski_harabasz"], -m["k"]),
        reverse=True,
    )[0]
    return int(best["k"])


def _write_metrics(metrics: list[dict[str, float]], out_dir: Path) -> None:
    jsonl_path = out_dir / "k_sweep_metrics.jsonl"
    with open(jsonl_path, "w") as f:
        for row in metrics:
            f.write(json.dumps(row) + "\n")

    csv_path = out_dir / "k_sweep_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["k", "wcss", "silhouette", "calinski_harabasz"])
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


def _plot_metrics(metrics: list[dict[str, float]], out_dir: Path) -> None:
    ks = [int(m["k"]) for m in metrics]
    wcss = [m["wcss"] for m in metrics]
    sil = [m["silhouette"] for m in metrics]
    ch = [m["calinski_harabasz"] for m in metrics]

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    axes[0].plot(ks, wcss, marker="o")
    axes[0].set_ylabel("WCSS (lower better)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ks, sil, marker="o")
    axes[1].set_ylabel("Silhouette (higher better)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(ks, ch, marker="o")
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("Calinski-Harabasz (higher better)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "k_sweep_scores.png", dpi=180)
    plt.close(fig)


def _write_metric_docs(out_dir: Path) -> None:
    doc = """# KMeans Sweep Metrics

- WCSS (within-cluster sum of squares): lower is tighter clusters.
- Silhouette score: higher means better separation and cohesion.
- Calinski-Harabasz score: higher usually indicates better defined clusters.

Notes:
- WCSS always decreases as K grows, so it should not be used alone.
- Silhouette and Calinski-Harabasz help compare Ks more fairly.
- Auto-selection in this pipeline uses best Silhouette, then
  Calinski-Harabasz, then lower K as a final tie-break.
"""
    with open(out_dir / "kmeans_metric_notes.md", "w") as f:
        f.write(doc)


def main() -> None:
    cfg = load_config()

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"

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
    ks = _build_k_list(cfg)

    np.random.seed(seed)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_root) / f"clusters_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading embeddings from model={model_name}, source={embed_source}, device={device}")
    embeddings = extract_embeddings(
        model_name=model_name,
        device=device,
        trust_remote_code=trust_remote,
        source=embed_source,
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
    retained_single: tuple[KMeans, np.ndarray] | None = None
    _write_metric_docs(out_dir)
    for k in ks:
        log.info(f"Running KMeans for K={k}")
        km, labels, scores = _fit_and_score(features, k, seed, silhouette_sample_size)
        metrics.append(scores)
        if len(ks) == 1:
            retained_single = (km, labels)
        log.info(
            f"K={k}: wcss={scores['wcss']:.3f}, silhouette={scores['silhouette']:.6f}, "
            f"calinski_harabasz={scores['calinski_harabasz']:.3f}"
        )
        # Update sweep artifacts incrementally so users can monitor progress live.
        _write_metrics(metrics, out_dir)
        if plot_enable:
            _plot_metrics(metrics, out_dir)

    chosen_k = _choose_k(metrics, chosen_k_override)
    log.info(f"Chosen K={chosen_k}")

    if retained_single is not None and len(ks) == 1 and chosen_k == ks[0]:
        chosen_kmeans, token_to_cluster = retained_single
    else:
        chosen_kmeans, token_to_cluster, _ = _fit_and_score(
            features, chosen_k, seed, silhouette_sample_size
        )

    token_to_cluster = token_to_cluster.astype(np.int32)
    cluster_counts = np.bincount(token_to_cluster, minlength=chosen_k)

    np.save(str(out_dir / "token_to_cluster.npy"), token_to_cluster)
    with open(out_dir / "token_to_cluster.json", "w") as f:
        json.dump({str(i): int(c) for i, c in enumerate(token_to_cluster)}, f, indent=2)

    joblib.dump(chosen_kmeans, str(out_dir / "kmeans_model.pkl"))
    if pca_model is not None:
        joblib.dump(pca_model, str(out_dir / "pca_model.pkl"))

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
