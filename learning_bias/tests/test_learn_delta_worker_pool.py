"""Tests for learn-delta worker-pool scheduling utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from learn_delta_worker_pool import LearnDeltaWorkerPool, _ordered_results_from_indexed
from logz_estimator import compute_logz_row_estimate


def test_ordered_results_reassembles_original_index_order():
    indexed = {
        2: {"step": 30},
        0: {"step": 10},
        1: {"step": 20},
    }
    out = _ordered_results_from_indexed(indexed, 3)
    assert [r["step"] for r in out] == [10, 20, 30]


def test_ordered_results_raises_on_missing_index():
    with pytest.raises(RuntimeError):
        _ordered_results_from_indexed({0: {"x": 1}, 2: {"x": 3}}, 3)


def test_split_round_robin_for_evaluate_path():
    pool = LearnDeltaWorkerPool.__new__(LearnDeltaWorkerPool)
    pool.num_workers = 3
    chunks = pool._split(list(range(8)))
    assert chunks == [[0, 3, 6], [1, 4, 7], [2, 5]]


@pytest.mark.parametrize("mode", ["original", "delta_bias_corrected"])
def test_sparse_update_parity_across_completion_orders(mode):
    # Simulate per-row contributions for same rows but different completion order.
    reward_buf = np.array(
        [
            [0.1, 0.4],
            [0.0, 1.2],
            [-0.2, 0.3],
        ],
        dtype=np.float64,
    )
    row_meta = [7, 11, 7]
    tau = 1.0
    weight = 2.0
    token_weight = 10.0

    def build_updates(order: list[int]) -> dict[int, float]:
        out: dict[int, float] = {}
        for j in order:
            tok = row_meta[j]
            ell = compute_logz_row_estimate(reward_buf[j], tau=tau, mode=mode)
            out[tok] = out.get(tok, 0.0) + (weight * token_weight * float(ell))
        return out

    a = build_updates([0, 1, 2])
    b = build_updates([2, 0, 1])  # different completion order
    assert sorted(a.keys()) == sorted(b.keys())
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-12)
