"""Shared Z/logZ/delta pipeline helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RawZStats:
    sum_z: np.ndarray
    count_z: np.ndarray
    tau: float
    reward_mode: str


@dataclass
class BiasArtifact:
    values: np.ndarray
    value_domain: str
    centered: bool
    source_stage: str
    support_mask: np.ndarray
    metadata: dict


def reward_to_z(rewards: np.ndarray, tau: float) -> np.ndarray:
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    return np.exp(np.asarray(rewards, dtype=np.float64) / tau)


def materialize_z_raw(
    sum_z: np.ndarray,
    count_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Z_raw and observed mask.

    Paper-faithful default:
    - C(y) > 0 => Z_raw(y)=S/C
    - C(y) = 0 => Z_raw(y)=0
    """
    sum_arr = np.asarray(sum_z, dtype=np.float64)
    count_arr = np.asarray(count_z, dtype=np.float64)
    observed = count_arr > 0
    z_raw = np.zeros_like(sum_arr, dtype=np.float64)
    z_raw[observed] = sum_arr[observed] / count_arr[observed]
    return z_raw, observed


def z_to_logz(
    z: np.ndarray,
    observed_mask: np.ndarray,
) -> np.ndarray:
    """Convert Z to logZ using paper-faithful observed-token support only."""
    z_arr = np.asarray(z, dtype=np.float64)
    obs = np.asarray(observed_mask, dtype=bool)
    logz = np.zeros_like(z_arr, dtype=np.float64)
    # Never evaluate log on unseen tokens.
    logz[obs] = np.log(z_arr[obs])
    return logz


def center_logz_to_delta(
    logz: np.ndarray,
    observed_mask: np.ndarray,
) -> np.ndarray:
    """Center logZ over observed support and force unseen delta to zero."""
    logz_arr = np.asarray(logz, dtype=np.float64)
    obs = np.asarray(observed_mask, dtype=bool)
    delta = np.zeros_like(logz_arr, dtype=np.float64)
    support = obs
    if not np.any(support):
        return delta
    center = float(np.mean(logz_arr[support]))
    delta[:] = logz_arr - center
    delta[~obs] = 0.0
    return delta


def tie_z_by_clusters(z_raw: np.ndarray, cluster_map: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    z_arr = np.asarray(z_raw, dtype=np.float64)
    cmap = np.asarray(cluster_map, dtype=np.int64)
    if cmap.shape[0] != z_arr.shape[0]:
        raise ValueError("cluster_map and z_raw must have same length")
    if k is None:
        k = int(cmap.max()) + 1 if cmap.size else 0
    beta = np.zeros(k, dtype=np.float64)
    for cid in range(k):
        mask = cmap == cid
        if np.any(mask):
            beta[cid] = float(np.mean(z_arr[mask]))
    return beta[cmap], beta

