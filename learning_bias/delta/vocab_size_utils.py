from __future__ import annotations

from typing import Any


def infer_vocab_size_from_model(model: Any) -> int:
    """Return the model input-embedding vocabulary size as a positive integer."""
    emb = model.get_input_embeddings()
    shape = getattr(emb, "weight", None).shape if emb is not None else ()
    if not shape:
        raise ValueError("Model embeddings are missing or malformed; cannot infer vocab size.")
    vocab_size = int(shape[0])
    if vocab_size <= 0:
        raise ValueError(f"Invalid model vocab size inferred from embeddings: {vocab_size}")
    return vocab_size

