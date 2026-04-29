from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _build_work_item,
    _extract_gen_ids,
    _load_valid_problem_keys,
    _parse_reward,
    _shard_dataset,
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
        _extract_gen_ids({"generated_token_ids": [3]}, row_index=4, vocab_size=3)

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


def test_resolve_run_args_prefers_cli_then_cfg(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        num_sampled_positions=None,
        output_pt=None,
        model_name=None,
        seed=None,
        batch_size=None,
        max_rows=None,
        dtype=None,
        devices=None,
        trust_remote_code=None,
        progress_log_every=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "IWRE_SPLIT_YAML_PATH": str(split_yaml),
        "NUM_SAMPLED_POSITIONS": "2",
        "IWRE_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "DEVICES": "cuda:0,cuda:1",
        "IWRE_BATCH_SIZE": "4",
        "IWRE_SEED": "123",
        "IWRE_MAX_ROWS": "0",
        "IWRE_DTYPE": "float16",
        "TRUST_REMOTE_CODE": "y",
    }
    resolved = _resolve_run_args(args, cfg)
    assert resolved["num_sampled_positions"] == 2
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["devices"] == ["cuda:0", "cuda:1"]
    assert resolved["batch_size"] == 4
    assert resolved["seed"] == 123


def test_resolve_run_args_requires_split_yaml_path() -> None:
    args = argparse.Namespace(
        input_jsonl="/tmp/in.jsonl",
        split_yaml_path=None,
        num_sampled_positions=2,
        output_pt="/tmp/out.pt",
        model_name=None,
        seed=123,
        batch_size=4,
        max_rows=0,
        dtype="float16",
        devices="cuda:0",
        trust_remote_code=True,
        progress_log_every=10,
    )
    cfg = {"DESIGNATION": EXPECTED_DESIGNATION}
    with pytest.raises(FileNotFoundError, match="SPLIT_YAML_PATH is required"):
        _resolve_run_args(args, cfg)


def test_shard_dataset_excludes_valid_rows_for_gpqa_variant(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text(
        "\n".join(
            [
                "benchmark:",
                "  - gpqa",
                "gpqa_variants:",
                "  - gpqa_main",
                "train:",
                "  - train:gpqa_main:0-2",
                "valid:",
                "  - train:gpqa_main:1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    valid_keys = _load_valid_problem_keys(str(split_yaml))
    assert ("train", "gpqa_main", 1) in valid_keys

    input_jsonl = tmp_path / "confirmatory.jsonl"
    rows = [
        {
            "problem_index": 0,
            "dataset_position": 0,
            "prompt_text": "p0",
            "generated_token_ids": [1],
            "correct": True,
            "benchmark": "gpqa",
            "hf_split": "train",
            "subject": "gpqa_main",
        },
        {
            "problem_index": 1,
            "dataset_position": 1,
            "prompt_text": "p1",
            "generated_token_ids": [1],
            "correct": True,
            "benchmark": "gpqa",
            "hf_split": "train",
            "subject": "gpqa_main",
        },
        {
            "problem_index": 2,
            "dataset_position": 2,
            "prompt_text": "p2",
            "generated_token_ids": [1],
            "correct": True,
            "benchmark": "gpqa",
            "hf_split": "train",
            "subject": "gpqa_main",
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    shard_path = tmp_path / "worker_0.jsonl"

    meta = _shard_dataset(
        input_jsonl=input_jsonl,
        shard_paths=[shard_path],
        max_rows=0,
        valid_problem_keys=valid_keys,
    )

    assert meta["rows_seen_before_filter"] == 3
    assert meta["rows_seen_after_filter"] == 2
    assert meta["rows_filtered_by_valid_split"] == 1
    lines = [line for line in shard_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2

