from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from win_intervention_score import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _accumulate_reference_weights,
    _prepare_bias_vector,
    _resolve_run_args,
    _win_score,
)

TEST_VOCAB_SIZE = 5


def _make_args(**overrides) -> argparse.Namespace:
    base = dict(
        input_jsonl=None,
        bias_pt=None,
        split_yaml_path=None,
        num_sampled_positions=None,
        output_pt=None,
        reference_set_mode=None,
        top_k=None,
        top_p=None,
        win_function=None,
        sigmoid_gamma=None,
        score_chunk_size=None,
        model_name=None,
        seed=None,
        batch_size=None,
        max_rows=None,
        position_chunk=None,
        dtype=None,
        devices=None,
        progress_log_every=None,
        trust_remote_code=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


# --- bias loading ----------------------------------------------------------


def test_prepare_bias_vector_plain_tensor(tmp_path: Path) -> None:
    p = tmp_path / "plain.pt"
    torch.save(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32), p)
    bias, raw_length, padded = _prepare_bias_vector(str(p), vocab_size=3)
    assert raw_length == 3
    assert padded is False
    assert torch.allclose(bias, torch.tensor([1.0, -2.0, 3.0]))


def test_prepare_bias_vector_dict_delta(tmp_path: Path) -> None:
    p = tmp_path / "delta.pt"
    torch.save({"delta": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)}, p)
    bias, raw_length, padded = _prepare_bias_vector(str(p), vocab_size=3)
    assert raw_length == 3
    assert torch.allclose(bias, torch.tensor([0.1, 0.2, 0.3]), atol=1e-6)


def test_prepare_bias_vector_dict_bias(tmp_path: Path) -> None:
    p = tmp_path / "bias.pt"
    torch.save({"bias": torch.tensor([0.4, 0.5, 0.6], dtype=torch.float32)}, p)
    bias, raw_length, padded = _prepare_bias_vector(str(p), vocab_size=3)
    assert raw_length == 3
    assert torch.allclose(bias, torch.tensor([0.4, 0.5, 0.6]), atol=1e-6)


def test_prepare_bias_vector_pads_short(tmp_path: Path) -> None:
    short = tmp_path / "short.pt"
    torch.save(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32), short)
    bias, raw_length, padded = _prepare_bias_vector(str(short), vocab_size=6)
    assert raw_length == 3
    assert padded is True
    assert bias.shape == (6,)
    assert torch.allclose(bias, torch.tensor([1.0, -2.0, 3.0, 0.0, 0.0, 0.0]))


def test_prepare_bias_vector_rejects_long(tmp_path: Path) -> None:
    long = tmp_path / "long.pt"
    torch.save(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32), long)
    with pytest.raises(ValueError, match="(?i)exceeds"):
        _prepare_bias_vector(str(long), vocab_size=3)


# --- reference accumulation ------------------------------------------------


def test_accumulate_reference_weights_full_vocab_sums_to_one() -> None:
    torch.manual_seed(0)
    sel_logits = torch.randn(4, TEST_VOCAB_SIZE, dtype=torch.float32)
    ref_weight = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    _accumulate_reference_weights(sel_logits, "full_vocab", top_k=3, top_p=0.9, ref_weight_accum=ref_weight)
    # 4 positions each contributing a distribution of mass 1 -> total 4; normalized /4 -> 1.
    assert float(ref_weight.sum().item()) == pytest.approx(4.0, abs=1e-6)
    normalized = ref_weight / 4.0
    assert float(normalized.sum().item()) == pytest.approx(1.0, abs=1e-6)


def test_accumulate_reference_weights_top_k_restricts_and_renormalizes() -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    sel_logits = torch.log(probs)
    ref_weight = torch.zeros(3, dtype=torch.float64)
    _accumulate_reference_weights(sel_logits, "top_k", top_k=2, top_p=0.9, ref_weight_accum=ref_weight)
    expected = torch.tensor([0.6 / 0.9, 0.3 / 0.9, 0.0], dtype=torch.float64)
    assert torch.allclose(ref_weight, expected, atol=1e-6)
    assert float(ref_weight.sum().item()) == pytest.approx(1.0, abs=1e-6)


def test_accumulate_reference_weights_nucleus_restricts_and_renormalizes() -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    sel_logits = torch.log(probs)
    ref_weight = torch.zeros(3, dtype=torch.float64)
    # top_p=0.8: keep {0.6, 0.3}; the 0.1 token is excluded; renormalize on the kept set.
    _accumulate_reference_weights(sel_logits, "nucleus", top_k=3, top_p=0.8, ref_weight_accum=ref_weight)
    expected = torch.tensor([0.6 / 0.9, 0.3 / 0.9, 0.0], dtype=torch.float64)
    assert torch.allclose(ref_weight, expected, atol=1e-6)
    assert float(ref_weight.sum().item()) == pytest.approx(1.0, abs=1e-6)


# --- indicator win score ---------------------------------------------------


def test_win_score_indicator_matches_manual() -> None:
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    got = _win_score(delta, ref_weight, "indicator", sigmoid_gamma=0.001)
    expected = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    for y in range(TEST_VOCAB_SIZE):
        s = 0.0
        for a in range(TEST_VOCAB_SIZE):
            if float(delta[y]) > float(delta[a]):
                s += float(ref_weight[a])
        expected[y] = s
    assert got.dtype == torch.float32
    assert torch.allclose(got.to(torch.float64), expected, atol=1e-6)
    assert float(got.min()) >= 0.0 and float(got.max()) <= 1.0


def test_win_score_indicator_ties_contribute_zero() -> None:
    # idx 1 and 3 share value 0.5; their tie group is excluded from strict wins.
    delta = torch.tensor([1.0, 0.5, -1.0, 0.5], dtype=torch.float64)
    ref_weight = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    got = _win_score(delta, ref_weight, "indicator", sigmoid_gamma=0.001).to(torch.float64)
    # idx 1 (0.5): strictly-less competitors = {idx2=-1.0} -> 0.25 (tie idx3 excluded).
    assert got[1].item() == pytest.approx(0.25, abs=1e-6)
    assert got[3].item() == pytest.approx(0.25, abs=1e-6)
    # idx 0 (max): all others strictly less -> 0.75; idx 2 (min): none less -> 0.
    assert got[0].item() == pytest.approx(0.75, abs=1e-6)
    assert got[2].item() == pytest.approx(0.0, abs=1e-6)


# --- sigmoid win score -----------------------------------------------------


def test_win_score_sigmoid_matches_manual() -> None:
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    gamma = 0.3
    got = _win_score(delta, ref_weight, "sigmoid", sigmoid_gamma=gamma, score_chunk=2)
    expected = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    for y in range(TEST_VOCAB_SIZE):
        s = 0.0
        for a in range(TEST_VOCAB_SIZE):
            u = (float(delta[y]) - float(delta[a])) / gamma
            s += float(ref_weight[a]) * float(1.0 / (1.0 + np.exp(-u)))
        expected[y] = s
    assert torch.allclose(got.to(torch.float64), expected, atol=1e-6)
    assert float(got.min()) >= 0.0 and float(got.max()) <= 1.0


def test_win_score_sigmoid_ties_contribute_half() -> None:
    # All competitors equal to y contribute sigmoid(0) = 0.5.
    delta = torch.tensor([2.0, 2.0], dtype=torch.float64)
    ref_weight = torch.tensor([0.5, 0.5], dtype=torch.float64)
    got = _win_score(delta, ref_weight, "sigmoid", sigmoid_gamma=0.01).to(torch.float64)
    assert got[0].item() == pytest.approx(0.5, abs=1e-6)
    assert got[1].item() == pytest.approx(0.5, abs=1e-6)


def test_win_score_sigmoid_small_gamma_approximates_step() -> None:
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    sigmoid = _win_score(delta, ref_weight, "sigmoid", sigmoid_gamma=1e-4).to(torch.float64)
    # As gamma -> 0 the sigmoid converges to the hard step with 0.5 on ties (including
    # the self competitor): strictly-less mass + 0.5 * equal-value mass.
    step = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    for y in range(TEST_VOCAB_SIZE):
        s = 0.0
        for a in range(TEST_VOCAB_SIZE):
            if float(delta[y]) > float(delta[a]):
                s += float(ref_weight[a])
            elif float(delta[y]) == float(delta[a]):
                s += 0.5 * float(ref_weight[a])
        step[y] = s
    assert torch.allclose(sigmoid, step, atol=1e-3)
    # The strict indicator is the same minus the 0.5 * self-weight tie term.
    indicator = _win_score(delta, ref_weight, "indicator", sigmoid_gamma=0.001).to(torch.float64)
    assert torch.allclose(sigmoid, indicator + 0.5 * ref_weight, atol=1e-3)


# --- all-zero delta --------------------------------------------------------


def test_win_score_zero_delta_indicator_all_zero() -> None:
    delta = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    got = _win_score(delta, ref_weight, "indicator", sigmoid_gamma=0.001)
    assert torch.allclose(got, torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float32), atol=1e-7)


def test_win_score_zero_delta_sigmoid_all_half() -> None:
    delta = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)  # sums to 1
    got = _win_score(delta, ref_weight, "sigmoid", sigmoid_gamma=0.01).to(torch.float64)
    assert torch.allclose(got, torch.full((TEST_VOCAB_SIZE,), 0.5, dtype=torch.float64), atol=1e-6)


# --- resolve / validation --------------------------------------------------


def test_resolve_run_args_reads_win_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "WIN_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "64",
        "WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "WIN_INTERVENTION_SCORE_WIN_FUNCTION": "sigmoid",
        "WIN_INTERVENTION_SCORE_SIGMOID_GAMMA": "0.002",
        "WIN_INTERVENTION_SCORE_SCORE_CHUNK_SIZE": "128",
    }
    resolved = _resolve_run_args(_make_args(), cfg)
    assert resolved["win_function"] == "sigmoid"
    assert resolved["sigmoid_gamma"] == pytest.approx(0.002)
    assert resolved["score_chunk_size"] == 128


def test_resolve_run_args_defaults(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "WIN_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
    }
    resolved = _resolve_run_args(_make_args(), cfg)
    assert resolved["win_function"] == "indicator"
    assert resolved["sigmoid_gamma"] == pytest.approx(0.001)
    assert resolved["score_chunk_size"] == 256


def test_resolve_run_args_rejects_invalid_win_function(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "WIN_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "WIN_INTERVENTION_SCORE_WIN_FUNCTION": "hinge",
    }
    with pytest.raises(ValueError, match="(?i)win-function|win_function"):
        _resolve_run_args(_make_args(), cfg)


def test_resolve_run_args_rejects_nonpositive_gamma(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "WIN_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "WIN_INTERVENTION_SCORE_WIN_FUNCTION": "sigmoid",
        "WIN_INTERVENTION_SCORE_SIGMOID_GAMMA": "0.0",
    }
    with pytest.raises(ValueError, match="(?i)gamma"):
        _resolve_run_args(_make_args(), cfg)


def test_resolve_run_args_rejects_nonpositive_score_chunk(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "WIN_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "WIN_INTERVENTION_SCORE_SCORE_CHUNK_SIZE": "0",
    }
    with pytest.raises(ValueError, match="(?i)score-chunk-size|score_chunk_size"):
        _resolve_run_args(_make_args(), cfg)


# --- metadata shape --------------------------------------------------------


def test_metadata_shape_contains_win_keys() -> None:
    # Mirror the metadata fields computed in main() from a win score vector.
    s_score = np.array([0.75, 0.25, 0.0, 0.6, 0.5], dtype=np.float32)
    ref_weight = np.array([0.4, 0.1, 0.2, 0.25, 0.05], dtype=np.float64)
    metadata = {
        "win_function": "indicator",
        "sigmoid_gamma": 0.001,
        "score_chunk_size": 256,
        "reference_weight_sum": float(ref_weight.sum()),
        "num_nonzero_reference_tokens": int((ref_weight != 0).sum()),
        "score_num_gt_zero": int((s_score > 0).sum()),
        "score_num_eq_zero": int((s_score == 0).sum()),
        "score_num_lt_zero": int((s_score < 0).sum()),
        "score_num_above_half": int((s_score > 0.5).sum()),
    }
    assert metadata["win_function"] == "indicator"
    assert "sigmoid_gamma" in metadata
    assert metadata["reference_weight_sum"] == pytest.approx(1.0)
    assert metadata["num_nonzero_reference_tokens"] == 5
    assert metadata["score_num_above_half"] == 2  # 0.75 and 0.6
