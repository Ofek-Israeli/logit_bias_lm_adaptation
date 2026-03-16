"""Tests for the direct logZ bias estimator.

Covers:
  - log-sum-exp math correctness and numerical stability
  - M=1 degeneracy (logZ == Q/tau)
  - Kconfig DELTA_LOGZ_ENABLE parsing
  - checkpoint_utils save/load with delta_logz
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch


def _stable_logz(rewards: np.ndarray, tau: float) -> float:
    """Stable log(mean(exp(r/tau))) via log-sum-exp trick."""
    scaled = rewards / tau
    max_s = np.max(scaled)
    return float(max_s + np.log(np.mean(np.exp(scaled - max_s))))


class TestLogZMath:
    """Unit tests for the log(mean(exp(r/tau))) computation."""

    def test_m1_equals_r_over_tau(self):
        """With M=1, logZ = r/tau trivially."""
        for r in [-2.0, 0.0, 0.5, 1.0, 100.0]:
            for tau in [0.01, 0.1, 1.0, 10.0]:
                result = _stable_logz(np.array([r]), tau)
                assert result == pytest.approx(r / tau, abs=1e-12), \
                    f"M=1 failed: r={r}, tau={tau}, got {result}, expected {r / tau}"

    def test_equal_rewards(self):
        """When all M rewards are equal, logZ = r/tau."""
        for M in [2, 5, 10]:
            for r in [0.0, 1.0, -0.5]:
                for tau in [0.1, 1.0, 5.0]:
                    rewards = np.full(M, r)
                    result = _stable_logz(rewards, tau)
                    assert result == pytest.approx(r / tau, abs=1e-10), \
                        f"Equal rewards failed: M={M}, r={r}, tau={tau}"

    def test_matches_naive_moderate_values(self):
        """For moderate values, stable and naive implementations agree."""
        rng = np.random.RandomState(42)
        for _ in range(20):
            M = rng.randint(2, 10)
            tau = rng.uniform(0.5, 5.0)
            rewards = rng.uniform(-1, 1, size=M)
            stable = _stable_logz(rewards, tau)
            naive = float(np.log(np.mean(np.exp(rewards / tau))))
            assert stable == pytest.approx(naive, abs=1e-10), \
                f"Stable vs naive mismatch: tau={tau}, rewards={rewards}"

    def test_numerical_stability_large_values(self):
        """Large |r/tau| should not overflow or produce NaN."""
        rewards_large = np.array([500.0, 501.0, 499.0])
        tau = 0.01
        result = _stable_logz(rewards_large, tau)
        assert np.isfinite(result), f"Overflow with large values: {result}"
        assert result > 0, f"Expected positive logZ for positive rewards"

        rewards_neg = np.array([-500.0, -501.0, -499.0])
        result_neg = _stable_logz(rewards_neg, tau)
        assert np.isfinite(result_neg), f"Underflow with large negative values: {result_neg}"

    def test_jensen_inequality(self):
        """logZ >= Q/tau by Jensen's inequality (when rewards vary and tau > 0)."""
        rng = np.random.RandomState(123)
        for _ in range(50):
            M = rng.randint(2, 20)
            tau = rng.uniform(0.1, 5.0)
            rewards = rng.uniform(-1, 2, size=M)
            logz = _stable_logz(rewards, tau)
            q_over_tau = float(np.mean(rewards) / tau)
            assert logz >= q_over_tau - 1e-12, \
                f"Jensen violation: logZ={logz} < Q/tau={q_over_tau}"


class TestCheckpointLogZ:
    """Test that save_checkpoint correctly handles delta_logz."""

    def test_save_without_logz(self, tmp_path):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
        from checkpoint_utils import save_checkpoint

        delta = torch.randn(100)
        path = tmp_path / "cp.pt"
        save_checkpoint(path, step=1, delta=delta, metadata={"test": True})
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        assert "delta" in ckpt
        assert "delta_logz" not in ckpt
        st_path = path.with_suffix(".safetensors")
        assert st_path.exists()

    def test_save_with_logz(self, tmp_path):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
        from checkpoint_utils import save_checkpoint

        delta = torch.randn(100)
        delta_logz = torch.randn(100)
        path = tmp_path / "cp.pt"
        save_checkpoint(path, step=1, delta=delta, metadata={"test": True},
                        delta_logz=delta_logz)
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        assert "delta" in ckpt
        assert "delta_logz" in ckpt
        assert ckpt["delta_logz"].shape == delta_logz.shape
        assert torch.allclose(ckpt["delta_logz"], delta_logz)

        from safetensors.torch import load_file
        st_path = path.with_suffix(".safetensors")
        st = load_file(str(st_path))
        assert "delta_logz" in st

    def test_save_with_numpy_logz(self, tmp_path):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
        from checkpoint_utils import save_checkpoint

        delta = np.random.randn(50).astype(np.float32)
        delta_logz = np.random.randn(50).astype(np.float32)
        path = tmp_path / "cp.pt"
        save_checkpoint(path, step=1, delta=delta, metadata={},
                        delta_logz=delta_logz)
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        assert "delta_logz" in ckpt
        np.testing.assert_allclose(
            ckpt["delta_logz"].numpy(), delta_logz, atol=1e-6
        )


class TestKconfigLogZ:
    """Test that DELTA_LOGZ_ENABLE is parsed correctly."""

    def test_default_is_off(self):
        import kconfiglib
        kconfig_path = str(Path(__file__).resolve().parent.parent / "Kconfig")
        kconf = kconfiglib.Kconfig(kconfig_path, warn=False)
        sym = kconf.syms.get("DELTA_LOGZ_ENABLE")
        assert sym is not None, "DELTA_LOGZ_ENABLE not found in Kconfig"
        assert sym.str_value == "n"

    def test_inside_learn_deltas_menu(self):
        """DELTA_LOGZ_ENABLE should be inside the learn-deltas menu scope."""
        import kconfiglib
        kconfig_path = str(Path(__file__).resolve().parent.parent / "Kconfig")
        kconf = kconfiglib.Kconfig(kconfig_path, warn=False)
        sym = kconf.syms["DELTA_LOGZ_ENABLE"]
        dep_names = [s.name for s in sym.direct_dep if hasattr(s, "name")] \
            if hasattr(sym.direct_dep, "__iter__") else []
        menu_node = sym.nodes[0].parent
        assert menu_node is not None
        assert "learn-deltas" in (menu_node.prompt[0] if menu_node.prompt else "").lower()

    def test_can_enable_with_learn_deltas(self):
        import kconfiglib
        kconfig_path = str(Path(__file__).resolve().parent.parent / "Kconfig")
        kconf = kconfiglib.Kconfig(kconfig_path, warn=False)
        kconf.syms["LEARN_DELTAS"].set_value(2)
        kconf.syms["DELTA_LOGZ_ENABLE"].set_value(2)
        assert kconf.syms["DELTA_LOGZ_ENABLE"].str_value == "y"

    def test_config_loader_reads_logz(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
        from config_loader import get_bool

        cfg = {"DELTA_LOGZ_ENABLE": "y"}
        assert get_bool(cfg, "DELTA_LOGZ_ENABLE", False) is True

        cfg2 = {"DELTA_LOGZ_ENABLE": "n"}
        assert get_bool(cfg2, "DELTA_LOGZ_ENABLE", False) is False

        assert get_bool({}, "DELTA_LOGZ_ENABLE", False) is False
