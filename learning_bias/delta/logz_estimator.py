"""Shared per-row logZ inner estimator helpers."""

from __future__ import annotations

import numpy as np
from z_pipeline import reward_to_z


def _bump(stats: dict | None, key: str) -> None:
    if stats is None:
        return
    stats[key] = int(stats.get(key, 0)) + 1


def compute_logz_row_estimate(
    rewards: np.ndarray,
    tau: float,
    mode: str,
    stats: dict | None = None,
) -> float:
    """Compute per-row logZ inner estimate for one (i, p, a) row.

    Modes:
      - "original": exact current arithmetic path.
      - "delta_bias_corrected": delta-method correction with stabilized internals.
    """
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"rewards must be 1D; got shape={arr.shape}")
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")

    if mode == "original":
        # Shared primitive with z-first path: z_i = exp(r_i / tau).
        return float(np.log(np.mean(reward_to_z(arr, tau=tau))))

    if mode != "delta_bias_corrected":
        raise ValueError(f"Unsupported logZ estimator mode: {mode!r}")

    fallback_original = float(np.log(np.mean(reward_to_z(arr, tau=tau))))
    x = arr / tau
    alpha = float(np.max(x))
    if not np.isfinite(alpha):
        _bump(stats, "fallback_nonfinite_or_nonpositive_ybar")
        return fallback_original

    y = np.exp(x - alpha)
    ybar = float(np.mean(y))
    if not np.isfinite(ybar) or ybar <= 0.0:
        _bump(stats, "fallback_nonfinite_or_nonpositive_ybar")
        return fallback_original

    ell_original = float(alpha + np.log(ybar))
    m = int(arr.shape[0])
    if m < 2:
        _bump(stats, "fallback_m_lt_2")
        return ell_original

    s2_y = float(np.sum((y - ybar) ** 2) / (m - 1))
    if not np.isfinite(s2_y):
        _bump(stats, "fallback_nonfinite_variance")
        return ell_original

    correction = float(s2_y / (2.0 * m * ybar * ybar))
    if not np.isfinite(correction):
        _bump(stats, "fallback_nonfinite_correction")
        return ell_original
    return float(ell_original + correction)
