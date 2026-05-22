from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))

from calculate_confirmatory_k_biases import (  # noqa: E402
    DEBUG_K_REFERENCE,
    EXPECTED_DESIGNATION,
    _k2_objective,
    _load_p_ns_json,
    _resolve_run_args,
    compute_k1_and_ratio,
    compute_zhat_and_sigma2_sparse,
    debug_variance_scale,
    main as k_biases_main,
    solve_k2_golden_section,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_problem() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build a tiny dense M plus matching v / P_n / P_total."""

    N, V = 7, 11
    dense = torch.zeros((N, V), dtype=torch.float64)
    dense[0, 2] = 1.5
    dense[0, 5] = 0.5
    dense[1, 3] = 2.0
    dense[2, 2] = 0.25
    dense[2, 7] = 1.0
    dense[3, 5] = 0.5
    dense[3, 8] = 3.0
    dense[4, 1] = 0.75
    dense[5, 3] = 1.25
    dense[5, 7] = 2.0
    dense[6, 0] = 0.5
    dense[6, 2] = 0.5
    dense[6, 9] = 4.0
    v = torch.tensor([1.1, 0.5, 2.0, 0.8, 1.5, 0.7, 1.0], dtype=torch.float64)
    p_n = torch.tensor([3.0, 2.0, 4.0, 3.0, 1.0, 5.0, 2.0], dtype=torch.float64)
    p_total = float(p_n.sum())
    return dense, dense.to_sparse_coo().coalesce(), v, p_n, p_total


def _dense_reference(dense: torch.Tensor, v: torch.Tensor, p_n: torch.Tensor, p_total: float):
    A = (torch.diag(v) @ dense).to(torch.float64)
    Abar = A / p_n.unsqueeze(1)
    w = p_n.to(torch.float64) / float(p_total)
    zhat = A.sum(dim=0) / float(p_total)
    sum_w2 = float((w * w).sum().item())
    denom = 1.0 - sum_w2
    Sigma = Abar - zhat.unsqueeze(0)
    sigma2 = ((w * w).unsqueeze(1) * (Sigma * Sigma)).sum(dim=0) / denom
    return zhat, sigma2, sum_w2


# ---------------------------------------------------------------------------
# Sparse math parity
# ---------------------------------------------------------------------------


def test_sparse_zhat_and_sigma2_match_dense_reference() -> None:
    dense, m_coo, v, p_n, p_total = _make_tiny_problem()
    zhat_ref, sigma2_ref, sum_w2_ref = _dense_reference(dense, v, p_n, p_total)
    zhat, sigma2, sum_w2 = compute_zhat_and_sigma2_sparse(
        m_coo=m_coo, v=v, p_n=p_n, p_total=p_total, compute_dtype=torch.float64,
    )
    assert sum_w2 == pytest.approx(sum_w2_ref, abs=1e-12)
    assert torch.allclose(zhat, zhat_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(sigma2, sigma2_ref, atol=1e-12, rtol=0.0)


def test_sparse_zhat_handles_coo_with_duplicate_entries_via_coalesce() -> None:
    indices = torch.tensor([[0, 0, 1], [2, 2, 3]], dtype=torch.long)
    values = torch.tensor([0.25, 0.75, 1.5], dtype=torch.float64)
    m = torch.sparse_coo_tensor(indices, values, size=(2, 4)).coalesce()
    v = torch.tensor([2.0, 3.0], dtype=torch.float64)
    p_n = torch.tensor([2.0, 4.0], dtype=torch.float64)
    p_total = float(p_n.sum())
    dense = torch.zeros((2, 4), dtype=torch.float64)
    dense[0, 2] = 1.0
    dense[1, 3] = 1.5
    zhat_ref, sigma2_ref, _ = _dense_reference(dense, v, p_n, p_total)
    zhat, sigma2, _ = compute_zhat_and_sigma2_sparse(
        m_coo=m, v=v, p_n=p_n, p_total=p_total, compute_dtype=torch.float64,
    )
    assert torch.allclose(zhat, zhat_ref, atol=1e-12, rtol=0.0)
    assert torch.allclose(sigma2, sigma2_ref, atol=1e-12, rtol=0.0)


def test_sparse_zhat_rejects_uncoalesced_matrix() -> None:
    indices = torch.tensor([[0, 0], [1, 1]], dtype=torch.long)
    values = torch.tensor([1.0, 2.0], dtype=torch.float64)
    m = torch.sparse_coo_tensor(indices, values, size=(1, 3))
    v = torch.tensor([1.0], dtype=torch.float64)
    p_n = torch.tensor([2.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="coalesced"):
        compute_zhat_and_sigma2_sparse(
            m_coo=m, v=v, p_n=p_n, p_total=2.0, compute_dtype=torch.float64,
        )


def test_sparse_zhat_sigma2_match_raw_unnormalized_units_dense_reference() -> None:
    """M is raw unnormalized row token mass; sparse and dense formulas must match."""
    m_dense = torch.tensor(
        [
            [10.0, 0.0, 2.0],
            [0.0, 5.0, 1.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    p_n = torch.tensor([4.0, 5.0, 3.0], dtype=torch.float64)
    p_total = float(p_n.sum().item())
    v = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)

    a = torch.diag(v) @ m_dense
    b = a / p_n[:, None]
    w = p_n / p_total
    zhat_expected = (w[:, None] * b).sum(dim=0)
    sum_w2 = float((w ** 2).sum().item())
    sigma2_expected = ((w[:, None] ** 2) * (b - zhat_expected[None, :]) ** 2).sum(dim=0) / (1.0 - sum_w2)

    zhat, sigma2, sum_w2_sparse = compute_zhat_and_sigma2_sparse(
        m_coo=m_dense.to_sparse_coo().coalesce(),
        v=v,
        p_n=p_n,
        p_total=p_total,
        compute_dtype=torch.float64,
    )
    assert sum_w2_sparse == pytest.approx(sum_w2, abs=1e-12)
    assert torch.allclose(zhat, zhat_expected, atol=1e-12, rtol=0.0)
    assert torch.allclose(sigma2, sigma2_expected, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# k1 / ratio
# ---------------------------------------------------------------------------


def test_compute_k1_and_ratio_matches_formula_and_builds_correct_mask() -> None:
    zhat = torch.tensor([0.5, 0.0, 2.0, 1e-15, 1.0, 3.0], dtype=torch.float64)
    sigma2 = torch.tensor([0.1, 0.0, 0.4, 0.0, 0.05, 0.9], dtype=torch.float64)
    counts = np.array([20, 5, 100, 0, 50, 30], dtype=np.int64)

    k1, ratio, mask, diagnostics = compute_k1_and_ratio(
        zhat=zhat,
        sigma2=sigma2,
        counts=counts,
        n0=10,
        z_epsilon=1e-12,
        ratio_delta=0.1,
        extra_mask=None,
    )

    assert mask.tolist() == [True, False, True, False, True, True]
    assert diagnostics["well_supported_count"] == 4

    zhat_np = zhat.numpy()
    sigma2_np = sigma2.numpy()
    c_m = counts[mask].astype(np.float64)
    z_m = zhat_np[mask]
    s_m = sigma2_np[mask]
    k1_ref = float(np.sum(c_m * s_m / z_m**3) / np.sum(c_m / z_m**2))
    ratio_ref = float(np.mean((k1_ref / z_m) < 0.1))
    assert k1 == pytest.approx(k1_ref, rel=1e-12, abs=1e-12)
    assert ratio == pytest.approx(ratio_ref, abs=1e-12)


def test_compute_k1_respects_extra_mask_intersection() -> None:
    zhat = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    sigma2 = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    counts = np.array([100, 100, 100], dtype=np.int64)
    extra = np.array([True, False, True], dtype=bool)

    _, _, mask, diagnostics = compute_k1_and_ratio(
        zhat=zhat, sigma2=sigma2, counts=counts,
        n0=10, z_epsilon=1e-12, ratio_delta=0.5, extra_mask=extra,
    )
    assert mask.tolist() == [True, False, True]
    assert diagnostics["extra_mask_pass"] == 2
    assert diagnostics["well_supported_count"] == 2


def test_compute_k1_fails_when_well_supported_set_is_empty() -> None:
    zhat = torch.tensor([1.0, 1.0], dtype=torch.float64)
    sigma2 = torch.tensor([0.1, 0.1], dtype=torch.float64)
    counts = np.array([0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="Well-supported token subset is empty"):
        compute_k1_and_ratio(
            zhat=zhat, sigma2=sigma2, counts=counts,
            n0=10, z_epsilon=1e-12, ratio_delta=0.5, extra_mask=None,
        )


# ---------------------------------------------------------------------------
# k2 golden-section search
# ---------------------------------------------------------------------------


def test_solve_k2_golden_section_returns_positive_local_minimum() -> None:
    zhat = torch.tensor([0.5, 2.0, 1.0, 3.0], dtype=torch.float64)
    sigma2 = torch.tensor([0.1, 0.4, 0.05, 0.9], dtype=torch.float64)
    counts = np.array([20, 100, 50, 30], dtype=np.int64)
    mask = np.array([True, True, True, True], dtype=bool)
    k2, stats = solve_k2_golden_section(
        counts=counts, zhat=zhat, sigma2=sigma2, mask=mask, k1=1.0,
        k2_initial_upper=None, k2_max_bracket_expansions=60,
        k2_golden_tol=1e-10, k2_golden_max_iters=400,
    )
    assert k2 > 0.0
    assert math.isfinite(k2)

    zhat_np = zhat.numpy()
    sigma2_np = sigma2.numpy()
    c_m = counts[mask].astype(np.float64)
    z_m = zhat_np[mask]
    s_m = sigma2_np[mask]
    f_at = lambda k: _k2_objective(k=k, c_m=c_m, zhat_m=z_m, sigma2_m=s_m)
    obj = f_at(k2)
    for k_other in (k2 * 0.5, k2 * 1.5, k2 * 2.0):
        assert f_at(k_other) + 1e-9 >= obj
    assert stats["iterations"] >= 1
    assert stats["bracket_final_upper"] >= k2


# ---------------------------------------------------------------------------
# Loaders and CLI overrides
# ---------------------------------------------------------------------------


def test_load_p_ns_json_accepts_canonical_and_lowercase_keys(tmp_path: Path) -> None:
    payload_canonical = {
        "rows_seen_after_filter": 3,
        "P_n": [2, 3, 4],
        "P_total": 9,
    }
    canonical_path = tmp_path / "p_ns_canonical.json"
    canonical_path.write_text(json.dumps(payload_canonical), encoding="utf-8")
    n, p_n, p_total, _ = _load_p_ns_json(canonical_path)
    assert n == 3
    assert p_n.tolist() == [2.0, 3.0, 4.0]
    assert p_total == 9.0

    payload_lowercase = {
        "rows_seen_after_filter": 2,
        "p_n": [1, 5],
        "p_total": 6,
    }
    lowercase_path = tmp_path / "p_ns_lowercase.json"
    lowercase_path.write_text(json.dumps(payload_lowercase), encoding="utf-8")
    n, p_n, p_total, _ = _load_p_ns_json(lowercase_path)
    assert n == 2
    assert p_n.tolist() == [1.0, 5.0]
    assert p_total == 6.0


def test_load_p_ns_json_rejects_mismatched_total(tmp_path: Path) -> None:
    payload = {"rows_seen_after_filter": 2, "P_n": [2, 3], "P_total": 100}
    path = tmp_path / "p_ns_bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="P_total"):
        _load_p_ns_json(path)


def test_resolve_run_args_reads_k_biases_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        p_ns_json=None,
        token_mass_pt=None,
        row_vector_pt=None,
        split_yaml_path=None,
        confirmatory_jsonl=None,
        validation_split_key=None,
        well_supported_n0=None,
        z_epsilon=None,
        ratio_delta=None,
        output_k1_bias_pt=None,
        output_k2_bias_pt=None,
        output_metadata_json=None,
        validation_sample_seed=None,
        extra_token_mask_pt=None,
        sampled_positions_per_rollout=None,
        k2_golden_tol=None,
        k2_golden_max_iters=None,
        k2_initial_upper=None,
        k2_max_bracket_expansions=None,
        compute_dtype=None,
        device=None,
        debug_variance_scale=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "K_BIASES_P_NS_JSON_PATH": "/tmp/p_ns.json",
        "K_BIASES_TOKEN_MASS_PT_PATH": "/tmp/M.pt",
        "K_BIASES_ROW_VECTOR_PT_PATH": "/tmp/v.pt",
        "K_BIASES_SPLIT_YAML_PATH": str(split_yaml),
        "K_BIASES_CONFIRMATORY_JSONL_PATH": "/tmp/conf.jsonl",
        "K_BIASES_VALIDATION_SPLIT_KEY": "valid",
        "K_BIASES_WELL_SUPPORTED_N0": "5",
        "K_BIASES_Z_EPSILON": "1e-9",
        "K_BIASES_RATIO_DELTA": "0.25",
        "K_BIASES_OUTPUT_K1_BIAS_PT_PATH": "/tmp/k1.pt",
        "K_BIASES_OUTPUT_K2_BIAS_PT_PATH": "/tmp/k2.pt",
        "K_BIASES_VALIDATION_SAMPLE_SEED": "13",
        "K_BIASES_SAMPLED_POSITIONS_PER_ROLLOUT": "64",
        "K_BIASES_K2_GOLDEN_TOL": "1e-9",
        "K_BIASES_K2_GOLDEN_MAX_ITERS": "150",
        "K_BIASES_K2_INITIAL_UPPER": "1e-3",
        "K_BIASES_K2_MAX_BRACKET_EXPANSIONS": "50",
        "K_BIASES_COMPUTE_DTYPE": "float32",
        "K_BIASES_DEVICE": "cpu",
        "K_BIASES_DEBUG_VARIANCE_SCALE": "y",
    }
    resolved = _resolve_run_args(args, cfg)
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["well_supported_n0"] == 5
    assert resolved["z_epsilon"] == pytest.approx(1e-9)
    assert resolved["ratio_delta"] == pytest.approx(0.25)
    assert resolved["sampled_positions_per_rollout"] == 64
    assert resolved["k2_golden_tol"] == pytest.approx(1e-9)
    assert resolved["k2_initial_upper"] == pytest.approx(1e-3)
    assert resolved["compute_dtype_name"] == "float32"
    assert resolved["compute_dtype"] == torch.float32
    assert resolved["debug_variance_scale"] is True


def test_resolve_run_args_rejects_designation_mismatch(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    args = argparse.Namespace(
        p_ns_json="/tmp/p_ns.json",
        token_mass_pt="/tmp/M.pt",
        row_vector_pt="/tmp/v.pt",
        split_yaml_path=str(split_yaml),
        confirmatory_jsonl="/tmp/conf.jsonl",
        validation_split_key="valid",
        well_supported_n0=10,
        z_epsilon=1e-12,
        ratio_delta=0.1,
        output_k1_bias_pt="/tmp/k1.pt",
        output_k2_bias_pt="/tmp/k2.pt",
        output_metadata_json=None,
        validation_sample_seed=None,
        extra_token_mask_pt=None,
        sampled_positions_per_rollout=None,
        k2_golden_tol=None,
        k2_golden_max_iters=None,
        k2_initial_upper=None,
        k2_max_bracket_expansions=None,
        compute_dtype=None,
        device=None,
        debug_variance_scale=None,
    )
    cfg = {"DESIGNATION": "calculate_p_ns_from_confirmatory_dataset"}
    with pytest.raises(ValueError, match="requires designation"):
        _resolve_run_args(args, cfg)


# ---------------------------------------------------------------------------
# End-to-end smoke
# ---------------------------------------------------------------------------


def test_main_writes_bias_files_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run main() on a tiny synthetic problem and verify output format."""

    # Build a tiny problem: 4 retained matrix rows + 2 validation rows in the JSONL.
    vocab_size = 8
    n_rows = 4

    p_ns_json = tmp_path / "p_ns.json"
    p_ns_payload = {
        "rows_seen_after_filter": n_rows,
        "P_n": [2, 3, 2, 2],
        "P_total": 9,
        "num_sampled_positions_s": 4,
    }
    p_ns_json.write_text(json.dumps(p_ns_payload), encoding="utf-8")

    indices = torch.tensor(
        [[0, 0, 1, 1, 2, 2, 3, 3], [1, 4, 0, 2, 1, 6, 2, 7]],
        dtype=torch.long,
    )
    values = torch.tensor([0.6, 0.4, 0.2, 0.3, 0.5, 0.1, 0.7, 0.2], dtype=torch.float32)
    m_coo = torch.sparse_coo_tensor(indices, values, size=(n_rows, vocab_size)).coalesce()
    token_mass_pt = tmp_path / "M.pt"
    torch.save(m_coo, str(token_mass_pt))

    v_tensor = torch.tensor([1.0, 0.5, 1.5, 0.8], dtype=torch.float32)
    row_vector_pt = tmp_path / "v.pt"
    torch.save(v_tensor, str(row_vector_pt))

    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text(
        "valid:\n"
        "  - train:100\n"
        "  - train:101\n",
        encoding="utf-8",
    )

    rows = [
        {
            "hf_split": "train",
            "problem_index": 100,
            "benchmark": "gsm8k",
            "generated_token_ids": [1, 1, 2, 4, 1, 2, 4, 2],
        },
        {
            "hf_split": "train",
            "problem_index": 101,
            "benchmark": "gsm8k",
            "generated_token_ids": [2, 6, 7, 6, 7, 2, 6, 7],
        },
        # An unrelated row not in the validation set; should be skipped.
        {
            "hf_split": "train",
            "problem_index": 200,
            "benchmark": "gsm8k",
            "generated_token_ids": [3, 3, 3, 3],
        },
    ]
    confirmatory_jsonl = tmp_path / "conf.jsonl"
    confirmatory_jsonl.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    out_k1 = tmp_path / "biases" / "log_k1_plus_zhat.pt"
    out_k2 = tmp_path / "biases" / "log_k2_plus_zhat.pt"
    out_metadata = tmp_path / "biases" / "metadata.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calculate_confirmatory_k_biases.py",
            "--p-ns-json", str(p_ns_json),
            "--token-mass-pt", str(token_mass_pt),
            "--row-vector-pt", str(row_vector_pt),
            "--split-yaml-path", str(split_yaml),
            "--confirmatory-jsonl", str(confirmatory_jsonl),
            "--validation-split-key", "valid",
            "--well-supported-n0", "2",
            "--z-epsilon", "1e-12",
            "--ratio-delta", "0.5",
            "--output-k1-bias-pt", str(out_k1),
            "--output-k2-bias-pt", str(out_k2),
            "--output-metadata-json", str(out_metadata),
            "--validation-sample-seed", "7",
            "--sampled-positions-per-rollout", "4",
            "--k2-golden-tol", "1e-10",
            "--k2-golden-max-iters", "400",
            "--k2-max-bracket-expansions", "60",
            "--compute-dtype", "float64",
            "--device", "cpu",
        ],
    )
    k_biases_main()

    bias_k1 = torch.load(str(out_k1), map_location="cpu", weights_only=False)
    bias_k2 = torch.load(str(out_k2), map_location="cpu", weights_only=False)
    for bias, label in [(bias_k1, "k1"), (bias_k2, "k2")]:
        assert isinstance(bias, torch.Tensor), label
        assert bias.ndim == 1, label
        assert bias.dtype == torch.float32, label
        assert int(bias.shape[0]) == vocab_size, label
        assert bool(torch.isfinite(bias).all()), label

    metadata = json.loads(out_metadata.read_text(encoding="utf-8"))
    assert metadata["designation"] == EXPECTED_DESIGNATION
    assert metadata["N"] == n_rows
    assert metadata["vocab_size"] == vocab_size
    assert metadata["validation_split_key_used"] == "valid"
    assert metadata["validation_rows_used"] == 2
    assert metadata["sampled_validation_positions"] == 8  # 4 per row * 2 rows
    assert metadata["k1"] > 0.0
    assert metadata["k2"] > 0.0
    assert 0.0 <= metadata["ratio"] <= 1.0
    assert metadata["compute_dtype"] == "float64"


def test_debug_variance_scale_identities_match_direct_reference() -> None:
    dense, m_coo, v, p_n, p_total = _make_tiny_problem()
    zhat, sigma2, sum_w2 = compute_zhat_and_sigma2_sparse(
        m_coo=m_coo,
        v=v,
        p_n=p_n,
        p_total=p_total,
        compute_dtype=torch.float64,
    )
    counts = np.array([50] * int(dense.shape[1]), dtype=np.int64)
    mask = (zhat.numpy().astype(np.float64) > 0.0)
    diagnostics = debug_variance_scale(
        rows=m_coo.indices()[0].numpy().astype(np.int64),
        cols=m_coo.indices()[1].numpy().astype(np.int64),
        vals=m_coo.values().numpy().astype(np.float64),
        p_n=p_n.numpy().astype(np.float64),
        p_total=float(p_total),
        v=v.numpy().astype(np.float64),
        zhat=zhat.numpy().astype(np.float64),
        sigma2=sigma2.numpy().astype(np.float64),
        mask=mask,
        counts=counts,
        sum_w2=float(sum_w2),
        k1=1e-3,
        k2=8e-4,
        k_val_reference=DEBUG_K_REFERENCE,
        sampled_columns=8,
    )
    assert diagnostics["support_count"] == int(mask.sum())
    assert diagnostics["zhat_weighted_mean_relative_error_max"] is not None
    assert diagnostics["sigma2_direct_relative_error_max"] is not None
    assert diagnostics["zhat_weighted_mean_relative_error_max"] < 1e-10
    assert diagnostics["sigma2_direct_relative_error_max"] < 1e-10
    assert math.isfinite(float(diagnostics["objective_k1"]))
    assert math.isfinite(float(diagnostics["objective_k2"]))
    assert "k_val_reference" in diagnostics and diagnostics["k_val_reference"] == DEBUG_K_REFERENCE
    assert isinstance(diagnostics["finite_difference_objectives"], dict)


def test_main_falls_back_to_validation_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocab_size = 4
    n_rows = 2
    p_ns_json = tmp_path / "p_ns.json"
    p_ns_json.write_text(json.dumps({
        "rows_seen_after_filter": n_rows,
        "P_n": [2, 2],
        "P_total": 4,
    }), encoding="utf-8")

    indices = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    values = torch.tensor([0.5, 0.5], dtype=torch.float32)
    m_coo = torch.sparse_coo_tensor(indices, values, size=(n_rows, vocab_size)).coalesce()
    token_mass_pt = tmp_path / "M.pt"
    torch.save(m_coo, str(token_mass_pt))
    torch.save(torch.tensor([1.0, 1.0], dtype=torch.float32), str(tmp_path / "v.pt"))

    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("validation:\n  - train:42\n", encoding="utf-8")
    confirmatory_jsonl = tmp_path / "conf.jsonl"
    confirmatory_jsonl.write_text(
        json.dumps({
            "hf_split": "train",
            "problem_index": 42,
            "benchmark": "gsm8k",
            "generated_token_ids": [1, 2, 1, 2],
        }) + "\n",
        encoding="utf-8",
    )

    out_k1 = tmp_path / "k1.pt"
    out_k2 = tmp_path / "k2.pt"

    monkeypatch.setattr(
        sys, "argv", [
            "calculate_confirmatory_k_biases.py",
            "--p-ns-json", str(p_ns_json),
            "--token-mass-pt", str(token_mass_pt),
            "--row-vector-pt", str(tmp_path / "v.pt"),
            "--split-yaml-path", str(split_yaml),
            "--confirmatory-jsonl", str(confirmatory_jsonl),
            # Use the configured default "valid"; expect fallback to "validation"
            "--validation-split-key", "valid",
            "--well-supported-n0", "1",
            "--z-epsilon", "1e-12",
            "--ratio-delta", "1.0",
            "--output-k1-bias-pt", str(out_k1),
            "--output-k2-bias-pt", str(out_k2),
            "--sampled-positions-per-rollout", "2",
        ],
    )
    k_biases_main()
    assert out_k1.is_file()
    assert out_k2.is_file()
