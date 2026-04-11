"""vLLM logits processor that adds a learned delta bias vector.

Designed for the pinned vLLM version specified by CONFIG_VLLM_VERSION_PIN.
The processor interface may change across vLLM versions.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch


class DeltaLogitsProcessor:
    """Adds a fixed per-token bias to logits before sampling.

    Compatible with vLLM's logits_processor callback signature:
      __call__(token_ids: List[int], logits: torch.Tensor) -> torch.Tensor
    """

    def __init__(self, delta: torch.Tensor, center: bool = False):
        if delta.dim() != 1:
            raise ValueError(f"Delta must be 1-D, got shape {delta.shape}")
        self.delta = (delta.float() - delta.float().mean()) if center else delta.float()
        self.vocab_size = delta.shape[0]

    def __call__(self, token_ids: List[int], logits: torch.Tensor) -> torch.Tensor:
        d = self.delta.to(logits.device)
        if logits.shape[-1] >= self.vocab_size:
            logits[..., : self.vocab_size] += d
        else:
            logits += d[: logits.shape[-1]]
        return logits

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        model_name: str | None = None,
        tokenizer_vocab_size: int | None = None,
        center: bool = False,
    ) -> "DeltaLogitsProcessor":
        """Load a delta checkpoint and validate vocab alignment."""
        path = Path(checkpoint_path)

        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            tensors = load_file(str(path))
            delta = tensors["delta"]
        elif path.suffix == ".npy":
            delta = torch.from_numpy(np.load(str(path)))
        elif path.suffix == ".pt":
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                metadata = ckpt.get("metadata", {}) if isinstance(ckpt.get("metadata"), dict) else {}
                value_domain = metadata.get("value_domain")
                if value_domain is not None and value_domain != "delta":
                    raise ValueError(
                        f"Checkpoint value_domain={value_domain!r} cannot be applied directly. "
                        "Convert artifact to delta domain first."
                    )
            delta = ckpt["delta"] if isinstance(ckpt, dict) and "delta" in ckpt else ckpt
        else:
            raise ValueError(f"Unknown checkpoint format: {path.suffix}")

        if not isinstance(delta, torch.Tensor):
            delta = torch.tensor(delta)

        if tokenizer_vocab_size is not None and delta.shape[0] != tokenizer_vocab_size:
            raise ValueError(
                f"Vocab size mismatch: checkpoint has {delta.shape[0]}, "
                f"tokenizer has {tokenizer_vocab_size}"
            )

        return cls(delta.float(), center=center)

    @classmethod
    def from_encoder_checkpoint(
        cls,
        checkpoint_path: str | Path,
        pca_path: str | Path,
        model_name: str,
        tokenizer_vocab_size: int | None = None,
        center: bool = False,
    ) -> "DeltaLogitsProcessor":
        """Load an encoder checkpoint, materialize bias, and wrap as processor."""
        import joblib

        from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
        from pca_embeddings import extract_embeddings, reduce_embeddings

        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        pca = joblib.load(str(pca_path))

        raw_emb = extract_embeddings(model_name, device="cpu")
        reduced = reduce_embeddings(pca, raw_emb)
        reduced_t = torch.from_numpy(reduced).float()

        state = ckpt.get("model_state", ckpt)
        first_key = next(iter(state))
        input_dim = state[first_key].shape[-1] if "weight" in first_key else reduced.shape[1]

        ffn = TokenBiasFFN(input_dim=reduced.shape[1], hidden_dims=[256, 64])
        ffn.load_state_dict(state)
        bias = materialize_bias_vector(ffn, reduced_t, center=center)

        if tokenizer_vocab_size is not None and bias.shape[0] != tokenizer_vocab_size:
            raise ValueError(
                f"Vocab size mismatch: encoder produces {bias.shape[0]}, "
                f"tokenizer has {tokenizer_vocab_size}"
            )

        return cls(bias.float(), center=False)
