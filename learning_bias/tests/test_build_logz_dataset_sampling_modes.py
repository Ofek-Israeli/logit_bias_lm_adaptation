from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from build_logz_dataset import (  # noqa: E402
    _build_generation_configs,
    _flush_examples_if_needed,
    _resolve_mode_temperatures,
    _sample_tokens_from_logits,
    _write_serialized_rows,
    _write_example_row,
    _validate_candidate_count,
)
from config_loader import get_build_logz_use_worker_pool  # noqa: E402
from dataset_artifacts import CounterfactualExample  # noqa: E402


def test_legacy_mode_temperatures_are_fixed():
    cfg = {
        "DELTA_PAPER_TRAJECTORY_TEMPERATURE": "0.2",
        "DELTA_PAPER_CONTINUATION_TEMPERATURE": "0.3",
        "DELTA_PAPER_FIXED_TOKEN_TEMPERATURE": "0.4",
    }
    assert _resolve_mode_temperatures(cfg, paper_mode=False) == (1.0, 1.0, 1.0)


def test_paper_mode_reads_temperatures():
    cfg = {
        "DELTA_PAPER_TRAJECTORY_TEMPERATURE": "0.71",
        "DELTA_PAPER_CONTINUATION_TEMPERATURE": "0.72",
        "DELTA_PAPER_FIXED_TOKEN_TEMPERATURE": "1.01",
    }
    assert _resolve_mode_temperatures(cfg, paper_mode=True) == (0.71, 0.72, 1.01)


def test_paper_mode_rejects_non_positive_temperature():
    cfg = {
        "DELTA_PAPER_TRAJECTORY_TEMPERATURE": "0.0",
        "DELTA_PAPER_CONTINUATION_TEMPERATURE": "0.7",
        "DELTA_PAPER_FIXED_TOKEN_TEMPERATURE": "1.0",
    }
    with pytest.raises(ValueError, match="temperatures must all be > 0"):
        _resolve_mode_temperatures(cfg, paper_mode=True)


def test_generation_configs_are_mode_gated():
    legacy_traj, legacy_cont = _build_generation_configs(
        max_length=17,
        paper_mode=False,
        traj_temp=1.0,
        continuation_temp=1.0,
    )
    assert legacy_traj.do_sample is False
    assert legacy_cont.do_sample is False

    paper_traj, paper_cont = _build_generation_configs(
        max_length=17,
        paper_mode=True,
        traj_temp=0.7,
        continuation_temp=0.8,
    )
    assert paper_traj.do_sample is True
    assert paper_cont.do_sample is True
    assert paper_traj.temperature == 0.7
    assert paper_cont.temperature == 0.8


def test_candidate_count_validation_is_mode_gated():
    _validate_candidate_count(paper_mode=False, num_candidate_tok=0, vocab_size=10)
    with pytest.raises(ValueError, match="must be > 0"):
        _validate_candidate_count(paper_mode=True, num_candidate_tok=0, vocab_size=10)
    with pytest.raises(ValueError, match="exceeds tokenizer vocab size"):
        _validate_candidate_count(paper_mode=True, num_candidate_tok=11, vocab_size=10)


def test_sampling_from_logits_is_without_replacement():
    torch.manual_seed(42)
    logits = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0], dtype=torch.float32)
    sampled = _sample_tokens_from_logits(logits, k=3, temperature=1.0)
    assert len(sampled) == 3
    assert len(set(sampled)) == 3
    assert sampled == sorted(sampled)


class _DummyFp:
    def __init__(self):
        self.buf = []
        self.flush_calls = 0

    def write(self, s: str) -> None:
        self.buf.append(s)

    def flush(self) -> None:
        self.flush_calls += 1


def test_write_example_row_outputs_jsonl_line():
    fp = _DummyFp()
    row = CounterfactualExample(
        prompt_text="p",
        prompt_token_ids=[1],
        prefix_text="pre",
        prefix_token_ids=[2],
        sampled_token_text="tok",
        sampled_token_id=3,
        suffix_text="suf",
        suffix_token_ids=[4],
        corrected=True,
        length=1,
        reward=1.0,
    )
    _write_example_row(fp, row)
    assert len(fp.buf) == 1
    assert fp.buf[0].endswith("\n")
    assert '"sampled_token_id": 3' in fp.buf[0]


def test_flush_examples_if_needed_flushes_periodically():
    fp = _DummyFp()
    rows_since_flush = _flush_examples_if_needed(fp, rows_since_flush=1, flush_every_rows=2)
    assert rows_since_flush == 1
    assert fp.flush_calls == 0

    rows_since_flush = _flush_examples_if_needed(fp, rows_since_flush=2, flush_every_rows=2)
    assert rows_since_flush == 0
    assert fp.flush_calls == 1


def test_build_logz_worker_pool_auto_activation_from_device_count():
    assert get_build_logz_use_worker_pool({"DEVICE": "cuda:0"}) is False
    assert get_build_logz_use_worker_pool({"DEVICE": "cuda:0,cuda:1"}) is True


def test_write_serialized_rows_updates_count_and_flush_state():
    fp = _DummyFp()
    count, rows_since_flush = _write_serialized_rows(
        fp,
        [{"a": 1}, {"a": 2}],
        count=0,
        rows_since_flush=0,
    )
    assert count == 2
    assert len(fp.buf) == 2
    assert fp.flush_calls == 0
    assert rows_since_flush == 2
