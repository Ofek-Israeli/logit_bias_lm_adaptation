from __future__ import annotations

import argparse
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from compute_mu_from_confirmatory_dataset import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _build_work_item,
    _extract_gen_ids,
    _parse_reward,
    _resolve_run_args,
    _sample_positions,
)


def test_sample_positions_deterministic_and_bounded() -> None:
    a = _sample_positions(num_tokens=10, s=3, seed=7, row_index=12)
    b = _sample_positions(num_tokens=10, s=3, seed=7, row_index=12)
    c = _sample_positions(num_tokens=10, s=3, seed=8, row_index=12)
    assert a == b
    assert len(a) == 3
    assert a == sorted(a)
    assert all(0 <= x < 10 for x in a)
    assert a != c


def test_extract_gen_ids_prefers_generated_and_checks_consistency() -> None:
    row = {"generated_token_ids": [1, 2, 3], "output_token_ids": [1, 2, 3], "generated_num_tokens": 3}
    ids = _extract_gen_ids(row, row_index=0)
    assert ids == [1, 2, 3]

    bad = {"generated_token_ids": [1, 2], "output_token_ids": [1, 3]}
    with pytest.raises(ValueError, match="generated_token_ids != output_token_ids"):
        _extract_gen_ids(bad, row_index=1)


def test_extract_gen_ids_validates_range_and_length() -> None:
    with pytest.raises(ValueError, match="out of range"):
        _extract_gen_ids({"generated_token_ids": [128256]}, row_index=4)

    with pytest.raises(ValueError, match="generated_num_tokens mismatch"):
        _extract_gen_ids({"generated_token_ids": [1, 2], "generated_num_tokens": 3}, row_index=5)


def test_parse_reward_uses_correct_or_correctness() -> None:
    assert _parse_reward({"correct": True}, row_index=0) == 1.0
    assert _parse_reward({"correctness": False}, row_index=0) == 0.0
    with pytest.raises(ValueError, match="correct != correctness"):
        _parse_reward({"correct": True, "correctness": False}, row_index=2)


def test_build_work_item_handles_empty_trajectory() -> None:
    row = {"prompt_text": "hi", "generated_token_ids": [], "correct": True}
    assert _build_work_item(row, seed=3, s=2, row_index=0) is None


def test_resolve_run_args_prefers_cli_then_cfg() -> None:
    args = argparse.Namespace(
        input_jsonl=None,
        num_sampled_positions=None,
        output_pt=None,
        model_name=None,
        seed=None,
        batch_size=None,
        max_rows=None,
        dtype=None,
        devices=None,
        trust_remote_code=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "NUM_SAMPLED_POSITIONS": "2",
        "OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "DEVICES": "cuda:0,cuda:1",
        "MU_BATCH_SIZE": "4",
        "MU_SEED": "123",
        "MU_MAX_ROWS": "0",
        "MU_DTYPE": "float16",
        "TRUST_REMOTE_CODE": "y",
    }
    resolved = _resolve_run_args(args, cfg)
    assert resolved["num_sampled_positions"] == 2
    assert resolved["devices"] == ["cuda:0", "cuda:1"]
    assert resolved["batch_size"] == 4
    assert resolved["seed"] == 123

