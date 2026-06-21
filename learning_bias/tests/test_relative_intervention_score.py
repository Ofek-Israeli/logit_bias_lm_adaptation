from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from ips_matrix import RowMassWorkItem, _sample_positions_ordered  # noqa: E402
from relative_intervention_score import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _accumulate_batch_relative,
    _accumulate_reference_weights,
    _phi_score,
    _prepare_bias_vector,
    _reference_expected_delta,
    _resolve_run_args,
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
        phi_function=None,
        phi_gamma=None,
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


def test_resolve_run_args_reads_rel_intervention_score_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")  # existence not checked by _resolve_run_args
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "REL_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "64",
        "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "REL_INTERVENTION_SCORE_REFERENCE_SET_MODE": "top_k",
        "REL_INTERVENTION_SCORE_TOP_K": "40",
        "REL_INTERVENTION_SCORE_TOP_P": "0.85",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "REL_INTERVENTION_SCORE_DEVICES": "cuda:0,cuda:1",
        "REL_INTERVENTION_SCORE_BATCH_SIZE": "2",
        "REL_INTERVENTION_SCORE_POSITION_CHUNK": "32",
        "REL_INTERVENTION_SCORE_SEED": "7",
        "REL_INTERVENTION_SCORE_MAX_ROWS": "5",
        "REL_INTERVENTION_SCORE_DTYPE": "float16",
        "TRUST_REMOTE_CODE": "y",
    }

    resolved = _resolve_run_args(_make_args(), cfg)
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["bias_pt"] == str(bias_pt.resolve())
    assert resolved["num_sampled_positions"] == 64
    assert resolved["devices"] == ["cuda:0", "cuda:1"]
    assert resolved["batch_size"] == 2
    assert resolved["position_chunk"] == 32
    assert resolved["seed"] == 7
    assert resolved["max_rows"] == 5
    assert resolved["dtype_name"] == "float16"
    assert resolved["reference_set_mode"] == "top_k"
    assert resolved["top_k"] == 40
    assert resolved["top_p"] == pytest.approx(0.85)


def test_resolve_run_args_requires_bias_path(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "REL_INTERVENTION_SCORE_BIAS_PT_PATH": "",
        "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
    }
    with pytest.raises(ValueError, match="(?i)bias"):
        _resolve_run_args(_make_args(), cfg)


def test_resolve_run_args_rejects_bad_top_p(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "REL_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "REL_INTERVENTION_SCORE_REFERENCE_SET_MODE": "nucleus",
        "REL_INTERVENTION_SCORE_TOP_P": "1.5",
    }
    with pytest.raises(ValueError, match="(?i)top-p|top_p"):
        _resolve_run_args(_make_args(), cfg)


def test_sample_positions_ordered_deterministic() -> None:
    a = _sample_positions_ordered(100, s=8, seed=42, row_index=3)
    b = _sample_positions_ordered(100, s=8, seed=42, row_index=3)
    assert a == b
    assert len(a) == 8
    assert _sample_positions_ordered(5, s=8, seed=42, row_index=0) == [0, 1, 2, 3, 4]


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


def test_reference_expected_delta_full_vocab() -> None:
    torch.manual_seed(0)
    sel_logits = torch.randn(4, TEST_VOCAB_SIZE, dtype=torch.float32)
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float32)
    got = _reference_expected_delta(sel_logits, delta, "full_vocab", top_k=3, top_p=0.9)
    expected = (torch.softmax(sel_logits, dim=-1) * delta).sum(dim=-1)
    assert torch.allclose(got, expected, atol=1e-6)


def test_reference_expected_delta_top_k_restricts_and_renormalizes() -> None:
    # probs = [0.6, 0.3, 0.1] over a vocab of 3; logits = log(probs).
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    sel_logits = torch.log(probs)
    delta = torch.tensor([2.0, -1.0, 5.0], dtype=torch.float32)
    got = _reference_expected_delta(sel_logits, delta, "top_k", top_k=2, top_p=0.9)
    # Top-2 tokens are idx 0 and 1; renormalized weights = [0.6, 0.3] / 0.9.
    expected = (0.6 / 0.9) * 2.0 + (0.3 / 0.9) * (-1.0)
    assert got.shape == (1,)
    assert got.item() == pytest.approx(expected, abs=1e-5)


def test_reference_expected_delta_nucleus_restricts_and_renormalizes() -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    sel_logits = torch.log(probs)
    delta = torch.tensor([2.0, -1.0, 5.0], dtype=torch.float32)
    # top_p=0.8: keep {0.6, 0.3} (0.6 crosses, 0.3 token included as it crosses 0.8),
    # the 0.1 token is excluded; renormalize on the kept set.
    got = _reference_expected_delta(sel_logits, delta, "nucleus", top_k=3, top_p=0.8)
    expected = (0.6 / 0.9) * 2.0 + (0.3 / 0.9) * (-1.0)
    assert got.item() == pytest.approx(expected, abs=1e-5)


def test_reference_expected_delta_nucleus_keeps_top1_when_threshold_small() -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    sel_logits = torch.log(probs)
    delta = torch.tensor([2.0, -1.0, 5.0], dtype=torch.float32)
    # top_p smaller than the top probability: only the top-1 token is kept.
    got = _reference_expected_delta(sel_logits, delta, "nucleus", top_k=3, top_p=0.5)
    assert got.item() == pytest.approx(2.0, abs=1e-5)


class _StubTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def __call__(self, prompts, add_special_tokens=False, return_attention_mask=False, padding=False):
        return {"input_ids": [[1] for _ in prompts]}


class _StubOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _StubModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self._logits = logits

    def __call__(self, input_ids=None, attention_mask=None):
        return _StubOutput(self._logits)

    def eval(self):
        return self


def test_accumulate_batch_relative_full_vocab_ref_weight() -> None:
    gen_ids = [2, 3, 4]
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="ignored",
        gen_ids=gen_ids,
        sampled_positions=[0, 1, 2],
    )
    torch.manual_seed(0)
    logits = torch.randn(1, 4, TEST_VOCAB_SIZE, dtype=torch.float32)
    model = _StubModel(logits)
    tokenizer = _StubTokenizer()

    ref_weight = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    rollouts, positions = _accumulate_batch_relative(
        items=[item],
        tokenizer=tokenizer,
        model=model,
        pad_token_id=0,
        device="cpu",
        reference_set_mode="full_vocab",
        top_k=3,
        top_p=0.9,
        position_chunk=0,
        ref_weight_accum=ref_weight,
    )
    assert rollouts == 1
    assert positions == 3
    # ref_weight accumulates softmax(z) summed over the 3 sampled positions.
    expected = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    for pos in (0, 1, 2):
        expected += torch.softmax(logits[0, pos, :], dim=-1).to(torch.float64)
    assert torch.allclose(ref_weight, expected, atol=1e-9)
    # Each position contributes a distribution summing to 1 -> total mass == positions.
    assert float(ref_weight.sum().item()) == pytest.approx(3.0, abs=1e-6)


def test_accumulate_batch_relative_position_chunk_invariant() -> None:
    gen_ids = [2, 3, 4, 1]
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="ignored",
        gen_ids=gen_ids,
        sampled_positions=[0, 1, 2, 3],
    )
    torch.manual_seed(1)
    logits = torch.randn(1, 5, TEST_VOCAB_SIZE, dtype=torch.float32)
    model = _StubModel(logits)
    tokenizer = _StubTokenizer()

    full = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    _accumulate_batch_relative(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        reference_set_mode="full_vocab", top_k=3, top_p=0.9, position_chunk=0, ref_weight_accum=full,
    )
    chunked = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    _accumulate_batch_relative(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        reference_set_mode="full_vocab", top_k=3, top_p=0.9, position_chunk=2, ref_weight_accum=chunked,
    )
    assert torch.allclose(full, chunked, atol=1e-12)


def test_accumulate_reference_weights_top_k_scatters_renormalized() -> None:
    probs = torch.tensor([[0.6, 0.3, 0.1]], dtype=torch.float32)
    sel_logits = torch.log(probs)
    ref_weight = torch.zeros(3, dtype=torch.float64)
    _accumulate_reference_weights(sel_logits, "top_k", top_k=2, top_p=0.9, ref_weight_accum=ref_weight)
    # Top-2 tokens (idx 0, 1) renormalized to [0.6, 0.3] / 0.9; idx 2 excluded.
    expected = torch.tensor([0.6 / 0.9, 0.3 / 0.9, 0.0], dtype=torch.float64)
    assert torch.allclose(ref_weight, expected, atol=1e-6)
    assert float(ref_weight.sum().item()) == pytest.approx(1.0, abs=1e-6)


# --- phi scoring -----------------------------------------------------------


def test_phi_score_identity_matches_delta_minus_c_rel() -> None:
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    got = _phi_score(delta, ref_weight, "identity", phi_gamma=0.01)
    c_rel = torch.dot(ref_weight, delta)
    expected = (delta - c_rel).to(torch.float32)
    assert got.dtype == torch.float32
    assert got.shape == (TEST_VOCAB_SIZE,)
    assert torch.allclose(got, expected, atol=1e-6)


def test_phi_score_sign_matches_manual() -> None:
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    got = _phi_score(delta, ref_weight, "sign", phi_gamma=0.01)
    # Manual: S[y] = sum_a w[a] * sign(delta[y] - delta[a]); ties contribute 0.
    expected = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    for y in range(TEST_VOCAB_SIZE):
        s = 0.0
        for a in range(TEST_VOCAB_SIZE):
            u = float(delta[y] - delta[a])
            s += float(ref_weight[a]) * (1.0 if u > 0 else (-1.0 if u < 0 else 0.0))
        expected[y] = s
    assert torch.allclose(got.to(torch.float64), expected, atol=1e-6)


def test_phi_score_sign_ties_contribute_zero() -> None:
    # Two equal delta entries (idx 1 and 3). A token's tie group (incl. itself) is excluded.
    delta = torch.tensor([1.0, 0.5, -1.0, 0.5], dtype=torch.float64)
    ref_weight = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
    got = _phi_score(delta, ref_weight, "sign", phi_gamma=0.01).to(torch.float64)
    # For idx 1 (val 0.5): less = {idx2}=0.25, greater = {idx0}=0.25 -> 0. Tie idx3 excluded.
    assert got[1].item() == pytest.approx(0.0, abs=1e-6)
    assert got[3].item() == pytest.approx(0.0, abs=1e-6)
    # idx 0 (val 1.0): all others less -> +0.75; idx 2 (val -1.0): all others greater -> -0.75.
    assert got[0].item() == pytest.approx(0.75, abs=1e-6)
    assert got[2].item() == pytest.approx(-0.75, abs=1e-6)


def test_phi_score_tanh_matches_manual() -> None:
    delta = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    gamma = 0.3
    got = _phi_score(delta, ref_weight, "tanh", phi_gamma=gamma, chunk=2)
    expected = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    for y in range(TEST_VOCAB_SIZE):
        s = 0.0
        for a in range(TEST_VOCAB_SIZE):
            s += float(ref_weight[a]) * float(np.tanh((float(delta[y]) - float(delta[a])) / gamma))
        expected[y] = s
    assert torch.allclose(got.to(torch.float64), expected, atol=1e-6)


def test_phi_score_zero_delta_gives_zero_for_all_modes() -> None:
    delta = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    ref_weight = torch.tensor([0.4, 0.1, 0.2, 0.25, 0.05], dtype=torch.float64)
    for phi in ("identity", "sign", "tanh"):
        got = _phi_score(delta, ref_weight, phi, phi_gamma=0.01)
        assert got.dtype == torch.float32
        assert torch.allclose(got, torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float32), atol=1e-7)


def test_resolve_run_args_rejects_invalid_phi(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "REL_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "REL_INTERVENTION_SCORE_PHI_FUNCTION": "softmax",
    }
    with pytest.raises(ValueError, match="(?i)phi-function|phi_function"):
        _resolve_run_args(_make_args(), cfg)


def test_resolve_run_args_rejects_nonpositive_gamma(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "REL_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "REL_INTERVENTION_SCORE_PHI_FUNCTION": "tanh",
        "REL_INTERVENTION_SCORE_PHI_GAMMA": "0.0",
    }
    with pytest.raises(ValueError, match="(?i)gamma"):
        _resolve_run_args(_make_args(), cfg)


def test_resolve_run_args_reads_phi_defaults(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "REL_INTERVENTION_SCORE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "REL_INTERVENTION_SCORE_BIAS_PT_PATH": str(bias_pt),
        "REL_INTERVENTION_SCORE_SPLIT_YAML_PATH": str(split_yaml),
        "REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS": "8",
        "REL_INTERVENTION_SCORE_OUTPUT_PT_PATH": "/tmp/out.pt",
    }
    resolved = _resolve_run_args(_make_args(), cfg)
    assert resolved["phi_function"] == "identity"
    assert resolved["phi_gamma"] == pytest.approx(0.01)


def test_metadata_shape_contains_phi_and_score_counts() -> None:
    # Mirror the metadata fields computed in main() from a phi score vector.
    s_score = np.array([0.5, -0.2, 0.0, 0.1, -0.4], dtype=np.float32)
    ref_weight = np.array([0.4, 0.1, 0.2, 0.25, 0.05], dtype=np.float64)
    metadata = {
        "phi_function": "sign",
        "phi_gamma": 0.01,
        "c_rel": None,
        "reference_weight_sum": float(ref_weight.sum()),
        "num_nonzero_reference_tokens": int((ref_weight != 0).sum()),
        "score_num_positive": int((s_score > 0).sum()),
        "score_num_negative": int((s_score < 0).sum()),
        "score_num_zero": int((s_score == 0).sum()),
    }
    assert metadata["phi_function"] == "sign"
    assert "phi_gamma" in metadata
    assert metadata["num_nonzero_reference_tokens"] == 5
    assert metadata["score_num_positive"] == 2
    assert metadata["score_num_negative"] == 2
    assert metadata["score_num_zero"] == 1
