from __future__ import annotations

import argparse
from pathlib import Path

import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from ips_matrix import RowMassWorkItem, _sample_positions_ordered  # noqa: E402
from logprob_shift import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _accumulate_batch_shift,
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


def test_resolve_run_args_reads_logprob_shift_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    bias_pt = tmp_path / "bias.pt"
    bias_pt.write_bytes(b"placeholder")  # existence not checked by _resolve_run_args
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "LOGPROB_SHIFT_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "LOGPROB_SHIFT_BIAS_PT_PATH": str(bias_pt),
        "LOGPROB_SHIFT_SPLIT_YAML_PATH": str(split_yaml),
        "LOGPROB_SHIFT_NUM_SAMPLED_POSITIONS": "64",
        "LOGPROB_SHIFT_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "LOGPROB_SHIFT_DEVICES": "cuda:0,cuda:1",
        "LOGPROB_SHIFT_BATCH_SIZE": "2",
        "LOGPROB_SHIFT_POSITION_CHUNK": "32",
        "LOGPROB_SHIFT_SEED": "7",
        "LOGPROB_SHIFT_MAX_ROWS": "5",
        "LOGPROB_SHIFT_DTYPE": "float16",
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
        "LOGPROB_SHIFT_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "LOGPROB_SHIFT_BIAS_PT_PATH": "",
        "LOGPROB_SHIFT_SPLIT_YAML_PATH": str(split_yaml),
        "LOGPROB_SHIFT_NUM_SAMPLED_POSITIONS": "8",
        "LOGPROB_SHIFT_OUTPUT_PT_PATH": "/tmp/out.pt",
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
    # Fewer tokens than cap returns all positions in order.
    assert _sample_positions_ordered(5, s=8, seed=42, row_index=0) == [0, 1, 2, 3, 4]


class _StubTokenizer:
    """Minimal tokenizer stub: maps a prompt to a single fixed token id."""

    pad_token_id = 0
    padding_side = "right"

    def __call__(self, prompts, add_special_tokens=True, return_attention_mask=False, padding=False):
        # One prompt token (id 1) regardless of text. Supports a single string
        # (encode_prompt_ids) as well as a list of strings (legacy batched call).
        if isinstance(prompts, str):
            return {"input_ids": [1]}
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


def test_accumulate_batch_shift_realized_token_only() -> None:
    # Single rollout: prompt_len=1, gen_ids length 3, all positions sampled.
    # Realized tokens at positions 0,1,2 are 2,3,4 respectively.
    gen_ids = [2, 3, 4]
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="ignored",
        gen_ids=gen_ids,
        sampled_positions=[0, 1, 2],
    )
    # Sequence length = prompt(1) + gen(3) = 4.
    torch.manual_seed(0)
    logits = torch.randn(1, 4, TEST_VOCAB_SIZE, dtype=torch.float32)
    bias = torch.tensor([0.5, -0.2, 0.1, 0.0, -0.4], dtype=torch.float32)

    model = _StubModel(logits)
    tokenizer = _StubTokenizer()
    shift_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    visit_counts = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)

    rollouts, positions = _accumulate_batch_shift(
        items=[item],
        tokenizer=tokenizer,
        model=model,
        pad_token_id=0,
        device="cpu",
        bias=bias,
        position_chunk=0,
        shift_sum_accum=shift_sum,
        visit_count_accum=visit_counts,
        apply_chat_template=False,
    )
    assert rollouts == 1
    assert positions == 3

    # Only the realized token at each position should accumulate. Predictor
    # positions for pos0 in {0,1,2} are prompt_len + pos0 - 1 = {0,1,2}, and the
    # realized token at gen position p is gen_ids[p].
    expected_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    expected_counts = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    for pos in (0, 1, 2):
        z = logits[0, pos, :]
        tok = gen_ids[pos]
        full_diff = torch.log_softmax(z + bias, dim=-1) - torch.log_softmax(z, dim=-1)
        # Closed-form check for the realized token only.
        c = torch.logsumexp(z + bias, dim=-1) - torch.logsumexp(z, dim=-1)
        diff_closed = bias[tok] - c
        assert torch.allclose(full_diff[tok], diff_closed, atol=1e-6)
        expected_sum[tok] += full_diff[tok].to(torch.float64)
        expected_counts[tok] += 1

    assert torch.allclose(shift_sum, expected_sum, atol=1e-6)
    assert torch.equal(visit_counts, expected_counts)
    # Tokens that were never realized must remain untouched.
    assert visit_counts[0] == 0 and visit_counts[1] == 0
    assert shift_sum[0] == 0.0 and shift_sum[1] == 0.0


def test_accumulate_batch_shift_per_token_mean_over_occurrences() -> None:
    # Token 2 is realized at two positions; its per-token mean should average both.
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

    shift_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    visit_counts = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    _accumulate_batch_shift(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        bias=bias, position_chunk=0, shift_sum_accum=shift_sum, visit_count_accum=visit_counts,
        apply_chat_template=False,
    )
    assert visit_counts[2] == 2
    assert visit_counts[3] == 1

    # Mean for token 2 = average of diffs at positions 0 and 2.
    d0 = (torch.log_softmax(logits[0, 0] + bias, -1) - torch.log_softmax(logits[0, 0], -1))[2]
    d2 = (torch.log_softmax(logits[0, 2] + bias, -1) - torch.log_softmax(logits[0, 2], -1))[2]
    mean2 = ((d0 + d2) / 2.0).to(torch.float64)
    got = shift_sum[2] / visit_counts[2].to(torch.float64)
    assert torch.allclose(got, mean2, atol=1e-6)


def test_accumulate_batch_shift_position_chunk_invariant() -> None:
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
    _accumulate_batch_shift(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        bias=bias, position_chunk=0, shift_sum_accum=full_sum, visit_count_accum=full_cnt,
        apply_chat_template=False,
    )
    chunked_sum = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.float64)
    chunked_cnt = torch.zeros(TEST_VOCAB_SIZE, dtype=torch.int64)
    _accumulate_batch_shift(
        items=[item], tokenizer=tokenizer, model=model, pad_token_id=0, device="cpu",
        bias=bias, position_chunk=2, shift_sum_accum=chunked_sum, visit_count_accum=chunked_cnt,
        apply_chat_template=False,
    )
    assert torch.allclose(full_sum, chunked_sum, atol=1e-9)
    assert torch.equal(full_cnt, chunked_cnt)
