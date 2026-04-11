"""FFN target-space helpers and dataset construction."""

from __future__ import annotations

import numpy as np
import torch

from z_pipeline import center_logz_to_delta, z_to_logz


def build_target_mask(count_z: np.ndarray, c_min: int) -> np.ndarray:
    counts = np.asarray(count_z, dtype=np.float64)
    return counts >= max(int(c_min), 0)


def build_ffn_targets(
    *,
    target_space: str,
    z_raw: np.ndarray,
    observed_mask: np.ndarray,
    count_z: np.ndarray,
    c_min: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (targets[V], train_mask[V])."""
    if target_space not in {"z", "logz", "delta"}:
        raise ValueError(f"Unsupported target_space: {target_space}")

    train_mask = build_target_mask(count_z, c_min)
    if target_space == "z":
        targets = np.asarray(z_raw, dtype=np.float64)
    else:
        logz = z_to_logz(
            z_raw,
            observed_mask,
        )
        if target_space == "logz":
            targets = logz
        else:
            targets = center_logz_to_delta(
                logz,
                observed_mask,
            )
    return targets, train_mask


def ffn_output_to_delta(
    output_values: torch.Tensor,
    *,
    target_space: str,
    observed_mask: np.ndarray,
) -> torch.Tensor:
    """Map FFN output space to runtime delta."""
    vals = output_values.detach().cpu().numpy().astype(np.float64)
    if target_space == "delta":
        delta = vals
    elif target_space == "logz":
        delta = center_logz_to_delta(
            vals,
            observed_mask,
        )
    elif target_space == "z":
        logz = z_to_logz(
            vals,
            observed_mask,
        )
        delta = center_logz_to_delta(
            logz,
            observed_mask,
        )
    else:
        raise ValueError(f"Unsupported target_space: {target_space}")
    return torch.from_numpy(delta).float()

