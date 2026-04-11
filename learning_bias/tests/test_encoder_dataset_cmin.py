from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from ffn_targets import build_ffn_targets


def test_build_ffn_targets_uses_count_threshold():
    z_raw = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    observed = np.array([True, True, True, False], dtype=bool)
    counts = np.array([5, 1, 3, 0], dtype=np.float64)
    targets, mask = build_ffn_targets(
        target_space="z",
        z_raw=z_raw,
        observed_mask=observed,
        count_z=counts,
        c_min=3,
    )
    np.testing.assert_allclose(targets, z_raw)
    assert mask.tolist() == [True, False, True, False]

