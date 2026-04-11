from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from z_pipeline import center_logz_to_delta, materialize_z_raw, reward_to_z, z_to_logz


def test_reward_to_z_tau_inside_exponent():
    rewards = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    tau = 2.0
    got = reward_to_z(rewards, tau=tau)
    want = np.exp(rewards / tau)
    np.testing.assert_allclose(got, want)


def test_paper_faithful_unseen_zero_delta():
    sum_z = np.array([2.0, 0.0, 6.0], dtype=np.float64)
    count_z = np.array([2.0, 0.0, 3.0], dtype=np.float64)
    z_raw, observed = materialize_z_raw(sum_z, count_z)
    logz = z_to_logz(
        z_raw,
        observed,
    )
    delta = center_logz_to_delta(
        logz,
        observed,
    )
    assert observed.tolist() == [True, False, True]
    assert z_raw[1] == 0.0
    assert delta[1] == 0.0
    assert np.mean(delta[observed]) == pytest.approx(0.0, abs=1e-12)

