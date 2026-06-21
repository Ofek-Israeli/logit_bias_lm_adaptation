from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from ips_matrix import RowMassWorkItem, _sample_positions_ordered  # noqa: E402
from bias_advantage import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _accumulate_batch_advantage,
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


def test_resolve_run_args_reads_bias_advantage_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")  # existence not checked by _resolve_run_args
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "BIAS_ADVANTAGE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "BIAS_ADVANTAGE_BIAS_PT_PATH": str(bias_pt),
        "BIAS_ADVANTAGE_SPLIT_YAML_PATH": str(split_yaml),
        "BIAS_ADVANTAGE_NUM_SAMPLED_POSITIONS": "64",
        "BIAS_ADVANTAGE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "BIAS_ADVANTAGE_DEVICES": "cuda:0,cuda:1",
        "BIAS_ADVANTAGE_BATCH_SIZE": "2",
        "BIAS_ADVANTAGE_POSITION_CHUNK": "32",
        "BIAS_ADVANTAGE_SEED": "7",
        "BIAS_ADVANTAGE_MAX_ROWS": "5",
        "BIAS_ADVANTAGE_DTYPE": "float16",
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


def test_resolve_run_args_requires_bias_path(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "BIAS_ADVANTAGE_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "BIAS_ADVANTAGE_BIAS_PT_PATH": "",
        "BIAS_ADVANTAGE_SPLIT_YAML_PATH": str(split_yaml),
        "BIAS_ADVANTAGE_NUM_SAMPLED_POSITIONS": "8",
        "BIAS_ADVANTAGE_OUTPUT_PT_PATH": "/tmp/out.pt",
    }
    try:
        _resolve_run_args(_make_args(), cfg)
    except ValueError as exc:
        assert "bias" in str(exc).lower()
    else:  # pragma: no cover
        raise AssertionError("Expected ValueError for missing bias path")


def test_sample_positions_ordered_deterministic() -> None:
    a = _sample_positions_ordered(100, s=8, seed=42, row_index=3)
    b = _sample_positions_ordered(100, s=8, seed=42, row_index=3)
    assert a == b
    assert len(a) == 8
    assert _sample_positions_ordered(5, s=8, seed=42, row_index=0) == [0, 1, 2, 3, 4]


class _StubTokenizer:
    """Minimal tokenizer stub: maps a prompt to a single fixed token id."""

    pad_token_id = 0
    padding_side = "right"

    def __call__(self, prompts, add_special_tokens=False, return_attention_mask=False, padding=False):
        return {"input_ids": [[1] for _ in prompts]}


class _StubOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _StubModel:
    """Returns fixed logits independent of the inputs (for deterministic math)."""

    def __init__(self, logits: torch.Tensor) -> None:
        self._logits = logits

    def __call__(self, input_ids=None, attention_mask=None):
        return _StubOutput(self._logits)

    def eval(self):
        return self


def test_accumulate_batch_advantage_dot_product() -> None:
    # Single rollout: prompt_len=1, gen_ids length 3, all positions sampled.
    # Realized tokens at positions 0,1,2 are 2,3,4 respectively.
    gen_ids = [2, 3, 4]
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="ignored",
        gen_ids=gen_ids,
        sampled_positions=[0, 1, 2],
    )
    torch.manual_seed(0)
    logits = torch.randn(1, 4, TEST_VOCAB_SIZE, dtype=torch.float32)
    bias = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float32)

    model = _StubModel(logits)
    tokenizer = _StubTokenizer()
    m_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    visit_counts = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)

    rollouts, positions = _accumulate_batch_advantage(
        items=[item],
        tokenizer=tokenizer,
        model=model,
        pad_token_id=0,
        device="cpu",
        bias=bias,
        position_chunk=0,
        m_sum_accum=m_sum,
        visit_count_accum=visit_counts,
    )
    assert rollouts == 1
    assert positions == 3

    # The per-context scalar is m(h) = <softmax(z), bias>, attributed to the realized token.
    expected_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    expected_counts = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    for pos in (0, 1, 2):
        z = logits[0, pos, :]
        tok = gen_ids[pos]
        m = (torch.softmax(z, dim=-1) * bias).sum()
        expected_sum[tok] += m.to(torch.float64)
        expected_counts[tok] += 1

    assert torch.allclose(m_sum, expected_sum, atol=1e-6)
    assert torch.equal(visit_counts, expected_counts)
    # Tokens never realized stay untouched.
    assert visit_counts[0] == 0 and visit_counts[1] == 0
    assert m_sum[0] == 0.0 and m_sum[1] == 0.0


def test_accumulate_batch_advantage_per_token_mean_over_occurrences() -> None:
    # Token 2 is realized at two positions; bar_m(2) averages both m(h) values.
    gen_ids = [2, 3, 2]
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="ignored",
        gen_ids=gen_ids,
        sampled_positions=[0, 1, 2],
    )
    torch.manual_seed(3)
    logits = torch.randn(1, 4, TEST_VOCAB_SIZE, dtype=torch.float32)
    bias = torch.tensor([0.1, -0.1, 0.4, 0.0, -0.2], dtype=torch.float32)
    model = _StubModel(logits)
    tokenizer = _StubTokenizer()

    m_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    visit_counts = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    _accumulate_batch_advantage(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        bias=bias, position_chunk=0, m_sum_accum=m_sum, visit_count_accum=visit_counts,
    )
    assert visit_counts[2] == 2
    assert visit_counts[3] == 1

    m0 = (torch.softmax(logits[0, 0], -1) * bias).sum()
    m2 = (torch.softmax(logits[0, 2], -1) * bias).sum()
    bar_m2 = ((m0 + m2) / 2.0).to(torch.float64)
    got = m_sum[2] / visit_counts[2].to(torch.float64)
    assert torch.allclose(got, bar_m2, atol=1e-6)


def test_accumulate_batch_advantage_position_chunk_invariant() -> None:
    gen_ids = [2, 3, 4, 1]
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="ignored",
        gen_ids=gen_ids,
        sampled_positions=[0, 1, 2, 3],
    )
    torch.manual_seed(1)
    logits = torch.randn(1, 5, TEST_VOCAB_SIZE, dtype=torch.float32)
    bias = torch.tensor([0.1, 0.2, -0.3, 0.05, -0.05], dtype=torch.float32)
    model = _StubModel(logits)
    tokenizer = _StubTokenizer()

    full_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    full_cnt = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    _accumulate_batch_advantage(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        bias=bias, position_chunk=0, m_sum_accum=full_sum, visit_count_accum=full_cnt,
    )
    chunked_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    chunked_cnt = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    _accumulate_batch_advantage(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        bias=bias, position_chunk=2, m_sum_accum=chunked_sum, visit_count_accum=chunked_cnt,
    )
    assert torch.allclose(full_sum, chunked_sum, atol=1e-9)
    assert torch.equal(full_cnt, chunked_cnt)


def test_final_advantage_transform_visited_and_unvisited() -> None:
    # Reproduce the main()-stage transform: R = delta - centering, where
    # centering = bar_m for visited tokens and 0 for unvisited (so unvisited R = delta).
    vocab = TEST_VOCAB_SIZE
    delta = np.array([0.5, -0.2, 0.1, 0.0, -0.4], dtype=np.float64)
    m_sum = np.zeros(vocab, dtype=np.float64)
    visit_counts = np.zeros(vocab, dtype=np.int64)
    # Token 2 visited twice (sum 0.6 -> mean 0.3); token 4 visited once (0.1).
    m_sum[2] = 0.6
    visit_counts[2] = 2
    m_sum[4] = 0.1
    visit_counts[4] = 1

    visited_mask = visit_counts > 0
    centering = np.zeros(vocab, dtype=np.float64)
    centering[visited_mask] = m_sum[visited_mask] / visit_counts[visited_mask].astype(np.float64)
    advantage = (delta - centering).astype(np.float32)

    # Visited tokens: R = delta - bar_m.
    assert np.isclose(advantage[2], 0.1 - 0.3, atol=1e-6)
    assert np.isclose(advantage[4], -0.4 - 0.1, atol=1e-6)
    # Unvisited tokens: R = delta (no centering).
    assert np.isclose(advantage[0], 0.5, atol=1e-6)
    assert np.isclose(advantage[1], -0.2, atol=1e-6)
    assert np.isclose(advantage[3], 0.0, atol=1e-6)
