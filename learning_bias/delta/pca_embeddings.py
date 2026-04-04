"""PCA over LLM token embeddings using sklearn and joblib."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D array."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, eps, None)


def extract_embeddings(
    model_name: str,
    device: str = "cpu",
    trust_remote_code: bool = True,
    source: str = "input_embedding",
    model_device_map: str | None = None,
) -> np.ndarray:
    """Extract the token embedding matrix from a HuggingFace model.

    Returns shape [vocab_size, embedding_dim] as float32 numpy.
    """
    from transformers import AutoModelForCausalLM

    device_map = model_device_map if model_device_map else device
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float32,
        device_map=device_map,
    )

    if source == "input_embedding":
        weight = model.get_input_embeddings().weight
    elif source == "lm_head":
        weight = model.lm_head.weight
    elif source == "tied_weights":
        weight = model.get_input_embeddings().weight
    else:
        raise ValueError(f"Unknown embedding source: {source}")

    embeddings = weight.detach().cpu().float().numpy()
    del model
    torch.cuda.empty_cache()
    return embeddings


def fit_pca(
    embeddings: np.ndarray,
    n_components: int,
    whiten: bool = False,
    random_state: int = 42,
) -> PCA:
    """Fit PCA on token embeddings."""
    pca = PCA(n_components=n_components, whiten=whiten, random_state=random_state)
    pca.fit(embeddings)
    return pca


def save_pca(pca: PCA, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca, str(path))


def load_pca(path: str | Path) -> PCA:
    return joblib.load(str(path))


def reduce_embeddings(pca: PCA, embeddings: np.ndarray) -> np.ndarray:
    """Apply PCA transform. Returns [vocab_size, k]."""
    return pca.transform(embeddings)


def extract_and_reduce(
    model_name: str,
    pca_enable: bool = True,
    pca_dim: int = 128,
    pca_whiten: bool = False,
    pca_random_state: int = 42,
    device: str = "cpu",
    trust_remote_code: bool = True,
    source: str = "input_embedding",
    model_device_map: str | None = None,
) -> tuple[np.ndarray, PCA | None, np.ndarray]:
    """Extract embeddings and optionally PCA-reduce.

    Returns (reduced_or_raw, pca_or_None, raw_embeddings).
    """
    raw = extract_embeddings(model_name, device, trust_remote_code, source, model_device_map)
    if pca_enable:
        pca = fit_pca(raw, pca_dim, pca_whiten, pca_random_state)
        reduced = reduce_embeddings(pca, raw)
        return reduced, pca, raw
    return raw, None, raw
