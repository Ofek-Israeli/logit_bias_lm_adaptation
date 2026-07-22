"""PCA over LLM token embeddings using sklearn and joblib."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA

from model_load_utils import load_causal_lm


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
    device_map = model_device_map if model_device_map else device
    model = load_causal_lm(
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


def reduce_embeddings(pca: PCA, embeddings: np.ndarray) -> np.ndarray:
    """Apply PCA transform. Returns [vocab_size, k]."""
    return pca.transform(embeddings)
