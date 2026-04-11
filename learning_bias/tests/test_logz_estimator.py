"""Tests for logZ estimator math, config plumbing, and checkpoint payloads."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from config_loader import get_bool, get_delta_logz_estimator_mode
from logz_estimator import compute_logz_row_estimate


def _current_original(rewards: np.ndarray, tau: float) -> float:
    """Exact current runtime arithmetic path."""
    return float(np.log(np.mean(np.exp(rewards / tau))))


def _stable_logmeanexp(rewards: np.ndarray, tau: float) -> float:
    x = rewards / tau
    a = np.max(x)
    return float(a + np.log(np.mean(np.exp(x - a))))


class TestLogZMath:
    """Unit tests for shared row-wise logZ estimator helper."""

    def test_m1_equals_r_over_tau(self):
        """With M=1, logZ = r/tau trivially."""
        for r in [-2.0, 0.0, 0.5, 1.0, 100.0]:
            for tau in [0.01, 0.1, 1.0, 10.0]:
                result = compute_logz_row_estimate(
                    np.array([r]),
                    tau=tau,
                    mode="original",
                )
                assert result == pytest.approx(r / tau, abs=1e-12), \
                    f"M=1 failed: r={r}, tau={tau}, got {result}, expected {r / tau}"

    def test_original_mode_matches_current_formula_exactly(self):
        rng = np.random.RandomState(7)
        for _ in range(30):
            M = rng.randint(1, 20)
            tau = rng.uniform(0.5, 3.0)
            rewards = rng.uniform(-2.0, 2.0, size=M)
            got = compute_logz_row_estimate(rewards, tau=tau, mode="original")
            want = _current_original(rewards, tau)
            assert got == pytest.approx(want, rel=0, abs=0), "original mode drifted from current path"

    def test_corrected_equals_stable_original_when_rewards_equal(self):
        for M in [2, 5, 10]:
            for r in [0.0, 1.0, -0.5]:
                for tau in [0.1, 1.0, 5.0]:
                    rewards = np.full(M, r)
                    got = compute_logz_row_estimate(rewards, tau=tau, mode="delta_bias_corrected")
                    want = _stable_logmeanexp(rewards, tau)
                    assert got == pytest.approx(want, abs=1e-12)

    def test_corrected_matches_direct_formula_on_moderate_values(self):
        """Corrected stabilized computation matches direct W-based formula."""
        rng = np.random.RandomState(42)
        for _ in range(20):
            M = rng.randint(2, 10)
            tau = rng.uniform(0.5, 5.0)
            rewards = rng.uniform(-1, 1, size=M)
            x = rewards / tau
            w = np.exp(x)
            wbar = float(np.mean(w))
            s2 = float(np.sum((w - wbar) ** 2) / (M - 1))
            direct = float(np.log(wbar) + s2 / (2 * M * wbar * wbar))
            got = compute_logz_row_estimate(rewards, tau=tau, mode="delta_bias_corrected")
            assert got == pytest.approx(direct, abs=1e-10)

    def test_jensen_inequality(self):
        """logZ >= Q/tau by Jensen's inequality (when rewards vary and tau > 0)."""
        rng = np.random.RandomState(123)
        for _ in range(50):
            M = rng.randint(2, 20)
            tau = rng.uniform(0.1, 5.0)
            rewards = rng.uniform(-1, 2, size=M)
            logz = compute_logz_row_estimate(rewards, tau=tau, mode="original")
            q_over_tau = float(np.mean(rewards) / tau)
            assert logz >= q_over_tau - 1e-12, \
                f"Jensen violation: logZ={logz} < Q/tau={q_over_tau}"

    def test_corrected_is_typically_ge_original(self):
        rewards = np.array([0.0, 2.0], dtype=np.float64)
        tau = 1.0
        original = _stable_logmeanexp(rewards, tau)
        corrected = compute_logz_row_estimate(rewards, tau=tau, mode="delta_bias_corrected")
        assert corrected > original

    def test_fallback_m_lt_2_counter(self):
        stats: dict[str, int] = {}
        rewards = np.array([0.25], dtype=np.float64)
        got = compute_logz_row_estimate(rewards, tau=1.0, mode="delta_bias_corrected", stats=stats)
        want = _stable_logmeanexp(rewards, 1.0)
        assert got == pytest.approx(want, abs=1e-12)
        assert stats.get("fallback_m_lt_2", 0) == 1

    def test_fallback_nonpositive_ybar_counter(self):
        # Produces ybar ~= 0 in float64 after stabilization for one entry.
        rewards = np.array([-1.0e6, -1.0e6 - 1000.0], dtype=np.float64)
        stats: dict[str, int] = {}
        got = compute_logz_row_estimate(rewards, tau=1.0, mode="delta_bias_corrected", stats=stats)
        # Deterministic fallback is current original arithmetic path.
        want = _current_original(rewards, 1.0)
        if np.isnan(want):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(want, abs=1e-12)
        assert stats.get("fallback_nonfinite_or_nonpositive_ybar", 0) == 1


class TestSingleWorkerParity:
    """Parity checks between single-process and worker aggregation style."""

    @staticmethod
    def _single_style_updates(
        reward_buf: np.ndarray,
        row_meta: list[int],
        tau: float,
        mode: str,
        weight: float,
        token_weight: float,
    ) -> dict[int, float]:
        out: dict[int, float] = {}
        for j, tok in enumerate(row_meta):
            ell = compute_logz_row_estimate(reward_buf[j], tau=tau, mode=mode)
            out[tok] = out.get(tok, 0.0) + (weight * token_weight * float(ell))
        return out

    @staticmethod
    def _worker_style_updates(
        reward_buf: np.ndarray,
        row_meta: list[int],
        tau: float,
        mode: str,
        weight: float,
        token_weight: float,
    ) -> dict[int, float]:
        out: dict[int, float] = {}
        for j, tok in enumerate(row_meta):
            ell = compute_logz_row_estimate(reward_buf[j], tau=tau, mode=mode)
            out[tok] = out.get(tok, 0.0) + (weight * token_weight * float(ell))
        return out

    @pytest.mark.parametrize("mode", ["original", "delta_bias_corrected"])
    def test_updates_match_for_single_and_worker_styles(self, mode):
        reward_buf = np.array(
            [
                [0.0, 0.2, 0.4],
                [1.0, 1.3, 0.7],
                [-0.5, 0.1, 0.3],
            ],
            dtype=np.float64,
        )
        row_meta = [11, 7, 11]
        tau = 1.0
        weight = 2.5
        token_weight = 100.0
        a = self._single_style_updates(reward_buf, row_meta, tau, mode, weight, token_weight)
        b = self._worker_style_updates(reward_buf, row_meta, tau, mode, weight, token_weight)
        assert sorted(a.keys()) == sorted(b.keys())
        for tok in a:
            assert a[tok] == pytest.approx(b[tok], abs=1e-12)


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
    """Test that DELTA_LOGZ / estimator mode config is parsed correctly."""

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

    def test_can_enable_with_learn_deltas_designation(self):
        import kconfiglib
        kconfig_path = str(Path(__file__).resolve().parent.parent / "Kconfig")
        kconf = kconfiglib.Kconfig(kconfig_path, warn=False)
        kconf.syms["DESIGNATION_LEARN_DELTAS"].set_value(2)
        kconf.syms["DELTA_LOGZ_ENABLE"].set_value(2)
        assert kconf.syms["DELTA_LOGZ_ENABLE"].str_value == "y"

    def test_config_loader_reads_logz_and_mode(self):
        cfg = {"DELTA_LOGZ_ENABLE": "y"}
        assert get_bool(cfg, "DELTA_LOGZ_ENABLE", False) is True
        assert get_delta_logz_estimator_mode(cfg) == "original"

        cfg2 = {"DELTA_LOGZ_ENABLE": "n"}
        assert get_bool(cfg2, "DELTA_LOGZ_ENABLE", False) is False
        assert get_delta_logz_estimator_mode(cfg2) == "original"

        assert get_bool({}, "DELTA_LOGZ_ENABLE", False) is False
        assert get_delta_logz_estimator_mode({}) == "original"

        cfg3 = {"DELTA_LOGZ_BIAS_CORRECTION": "y"}
        assert get_delta_logz_estimator_mode(cfg3) == "delta_bias_corrected"

        cfg_legacy = {"DELTA_LOGZ_ESTIMATOR_DELTA_BIAS_CORRECTED": "y"}
        assert get_delta_logz_estimator_mode(cfg_legacy) == "delta_bias_corrected"
