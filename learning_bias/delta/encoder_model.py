"""Configurable FFN encoder: maps (optionally PCA-reduced) token embeddings to scalar bias values."""

from __future__ import annotations

import torch
import torch.nn as nn


def _get_activation(name: str) -> nn.Module:
    """Get activation by name, using standard torch.nn modules."""
    try:
        return getattr(nn, name)()
    except AttributeError:
        raise ValueError(
            f"Unknown activation: {name!r}. "
            f"Use a torch.nn class name like ReLU, GELU, SiLU."
        )


class TokenBiasFFN(nn.Module):
    """FFN that maps a token embedding to a scalar bias value.

    Architecture is fully configurable via constructor args (driven by Kconfig).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        activation: str = "ReLU",
        dropout: float = 0.0,
        use_layernorm: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_layernorm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(_get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming Normal for weights (suitable for ReLU/GELU), zero for biases."""
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., input_dim] -> [..., 1]"""
        return self.net(x)


def parse_hidden_dims(s: str) -> list[int]:
    """Parse comma-separated hidden dimensions string."""
    if not s or not s.strip():
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def materialize_bias_vector(
    ffn: TokenBiasFFN,
    embeddings: torch.Tensor,
    batch_size: int = 4096,
    center: bool = False,
) -> torch.Tensor:
    """Run FFN over all token embeddings to produce [vocab_size] bias vector.

    Processes in batches to manage memory on RTX 4090.
    When *center* is True the result is mean-subtracted (hard mean-zero
    reparameterization).
    """
    ffn.eval()
    device = next(ffn.parameters()).device
    outputs = []

    with torch.no_grad():
        for i in range(0, embeddings.shape[0], batch_size):
            batch = embeddings[i : i + batch_size].to(device)
            out = ffn(batch).squeeze(-1)
            outputs.append(out.cpu())

    result = torch.cat(outputs, dim=0)
    if center:
        result = result - result.mean()
    return result


def materialize_bias_vector_differentiable(
    ffn: TokenBiasFFN,
    embeddings: torch.Tensor,
    center: bool = False,
) -> torch.Tensor:
    """Forward pass through FFN with gradients retained.

    Unlike :func:`materialize_bias_vector`, this keeps the computation graph
    so gradients can flow back to FFN parameters via ``result.backward(...)``.
    No batching -- the full vocab fits in GPU memory for the small FFN.
    """
    result = ffn(embeddings).squeeze(-1)  # [V]
    if center:
        result = result - result.mean()
    return result
