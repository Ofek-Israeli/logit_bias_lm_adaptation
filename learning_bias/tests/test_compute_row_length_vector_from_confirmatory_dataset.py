from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from compute_iwre_from_confirmatory_dataset import _load_valid_problem_keys  # noqa: E402
from compute_row_length_vector_from_confirmatory_dataset import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _build_row_length_vector,
    _resolve_run_args,
    main as row_len_main,
)
from compute_row_token_mass_from_confirmatory_dataset import _shard_dataset_with_compact_index  # noqa: E402


def test_resolve_run_args_reads_row_len_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        output_pt=None,
        t_constant=None,
        value_mode=None,
        length_lambda=None,
        max_rows=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "ROW_LEN_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "ROW_LEN_SPLIT_YAML_PATH": str(split_yaml),
        "ROW_LEN_OUTPUT_PT_PATH": "/tmp/out.pt",
        "ROW_LEN_T": "256",
        "ROW_LEN_VALUE_MODE": "tcorr_plus_lambda_length_gap",
        "ROW_LEN_LAMBDA": "0.25",
        "ROW_LEN_MAX_ROWS": "7",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["t_constant"] == 256
    assert resolved["value_mode"] == "tcorr_plus_lambda_length_gap"
    assert resolved["length_lambda"] == pytest.approx(0.25)
    assert resolved["max_rows"] == 7


def test_resolve_run_args_reads_row_len_choice_mode_flags(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        output_pt=None,
        t_constant=None,
        value_mode=None,
        length_lambda=None,
        max_rows=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "ROW_LEN_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "ROW_LEN_SPLIT_YAML_PATH": str(split_yaml),
        "ROW_LEN_OUTPUT_PT_PATH": "/tmp/out.pt",
        "ROW_LEN_T": "256",
        "ROW_LEN_MODE_EXP_CORR": "y",
        "ROW_LEN_LAMBDA": "1.0",
        "ROW_LEN_MAX_ROWS": "0",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["value_mode"] == "exp_corr"


def test_resolve_run_args_reads_corr_binary_choice_mode_flag(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        output_pt=None,
        t_constant=None,
        value_mode=None,
        length_lambda=None,
        max_rows=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "ROW_LEN_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "ROW_LEN_SPLIT_YAML_PATH": str(split_yaml),
        "ROW_LEN_OUTPUT_PT_PATH": "/tmp/out.pt",
        "ROW_LEN_T": "256",
        "ROW_LEN_MODE_CORR_BINARY": "y",
        "ROW_LEN_LAMBDA": "1.0",
        "ROW_LEN_MAX_ROWS": "0",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["value_mode"] == "corr_binary"


def test_resolve_run_args_normalizes_legacy_exp_tcorr_alias(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        output_pt=None,
        t_constant=None,
        value_mode=None,
        length_lambda=None,
        max_rows=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "ROW_LEN_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "ROW_LEN_SPLIT_YAML_PATH": str(split_yaml),
        "ROW_LEN_OUTPUT_PT_PATH": "/tmp/out.pt",
        "ROW_LEN_T": "256",
        "ROW_LEN_VALUE_MODE": "exp_tcorr",
        "ROW_LEN_LAMBDA": "1.0",
        "ROW_LEN_MAX_ROWS": "0",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["value_mode"] == "exp_corr"


def test_build_row_length_vector_matches_row_mass_filtering_and_order(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 0,
            "benchmark": "gsm8k",
            "generated_token_ids": [10, 11, 12],  # excluded by valid split
        },
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [13, 14],
        },
        {
            "hf_split": "train",
            "problem_index": 2,
            "benchmark": "gsm8k",
            "generated_token_ids": [15, 16, 17, 18],
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")

    valid_problem_keys = _load_valid_problem_keys(str(split_yaml))
    vec, counts = _build_row_length_vector(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        t_constant=10,
        value_mode="length_gap",
        length_lambda=1.0,
        max_rows=0,
    )

    assert counts["rows_seen_before_filter"] == 3
    assert counts["rows_filtered_by_valid_split"] == 1
    assert counts["rows_seen_after_filter"] == 2
    assert vec.tolist() == pytest.approx([8.0, 6.0])  # 10-2, 10-4 in retained row order

    shard_path = tmp_path / "worker_0.jsonl"
    shard_meta = _shard_dataset_with_compact_index(
        input_jsonl=input_jsonl,
        shard_paths=[shard_path],
        max_rows=0,
        valid_problem_keys=valid_problem_keys,
    )
    assert counts["rows_seen"] == shard_meta["rows_seen"]
    shard_lines = [json.loads(line) for line in shard_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [int(entry["__compact_row_index__"]) for entry in shard_lines] == [0, 1]
    retained_lengths = [len(entry["__row_payload__"]["generated_token_ids"]) for entry in shard_lines]
    assert vec.tolist() == pytest.approx([10.0 - float(x) for x in retained_lengths])


def test_build_row_length_vector_tcorr_plus_lambda_mode(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [13, 14],
            "correct": True,
        },
        {
            "hf_split": "train",
            "problem_index": 2,
            "benchmark": "gsm8k",
            "generated_token_ids": [15, 16, 17, 18],
            "correctness": False,
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    valid_problem_keys = _load_valid_problem_keys(str(split_yaml))

    vec, counts = _build_row_length_vector(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        t_constant=10,
        value_mode="tcorr_plus_lambda_length_gap",
        length_lambda=0.5,
        max_rows=0,
    )
    assert counts["rows_seen_after_filter"] == 2
    # row0: 1 + 0.5*(10-2) = 5
    # row1: 0 + 0.5*(10-4) = 3
    assert vec.tolist() == pytest.approx([5.0, 3.0])


def test_build_row_length_vector_t_over_length_mode(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [13, 14],
        },
        {
            "hf_split": "train",
            "problem_index": 2,
            "benchmark": "gsm8k",
            "generated_token_ids": [15, 16, 17, 18],
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    valid_problem_keys = _load_valid_problem_keys(str(split_yaml))

    vec, counts = _build_row_length_vector(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        t_constant=10,
        value_mode="t_over_length",
        length_lambda=1.0,
        max_rows=0,
    )
    assert counts["rows_seen_after_filter"] == 2
    assert vec.tolist() == pytest.approx([5.0, 2.5])  # 10/2, 10/4


def test_build_row_length_vector_t_over_length_rejects_empty(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [],
        }
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    valid_problem_keys = _load_valid_problem_keys(str(split_yaml))

    with pytest.raises(ValueError, match="T/len\\(gen_ids\\)"):
        _build_row_length_vector(
            input_jsonl=input_jsonl,
            valid_problem_keys=valid_problem_keys,
            t_constant=10,
            value_mode="t_over_length",
            length_lambda=1.0,
            max_rows=0,
        )


def test_build_row_length_vector_exp_corr_mode(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [13, 14],
            "correct": True,
        },
        {
            "hf_split": "train",
            "problem_index": 2,
            "benchmark": "gsm8k",
            "generated_token_ids": [15, 16, 17, 18],
            "correct": False,
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    valid_problem_keys = _load_valid_problem_keys(str(split_yaml))

    vec, counts = _build_row_length_vector(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        t_constant=10,
        value_mode="exp_corr",
        length_lambda=1.0,
        max_rows=0,
    )
    assert counts["rows_seen_after_filter"] == 2
    assert vec.tolist() == pytest.approx([math.e, 1.0])  # exp(1), exp(0)


def test_build_row_length_vector_corr_binary_mode(tmp_path: Path) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [13, 14],
            "correct": True,
        },
        {
            "hf_split": "train",
            "problem_index": 2,
            "benchmark": "gsm8k",
            "generated_token_ids": [15, 16, 17, 18],
            "correct": False,
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    valid_problem_keys = _load_valid_problem_keys(str(split_yaml))

    vec, counts = _build_row_length_vector(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        t_constant=10,
        value_mode="corr_binary",
        length_lambda=1.0,
        max_rows=0,
    )
    assert counts["rows_seen_after_filter"] == 2
    assert vec.tolist() == pytest.approx([1.0, 0.0])


def test_main_writes_row_length_vector_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 0,
            "benchmark": "gsm8k",
            "generated_token_ids": [2, 3, 4],
            "correct": True,
        },
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [5],
            "correct": False,
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    output_pt = tmp_path / "row_len.pt"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compute_row_length_vector_from_confirmatory_dataset.py",
            "--input-jsonl",
            str(input_jsonl),
            "--split-yaml-path",
            str(split_yaml),
            "--output-pt",
            str(output_pt),
            "--t-constant",
            "6",
            "--value-mode",
            "tcorr_plus_lambda_length_gap",
            "--length-lambda",
            "0.5",
            "--max-rows",
            "2",
        ],
    )
    row_len_main()

    tensor = torch.load(output_pt, map_location="cpu")
    assert tensor.ndim == 1
    assert tensor.dtype == torch.float32
    assert tensor.shape[0] == 2
    # row0: 1 + 0.5*(6-3)=2.5
    # row1: 0 + 0.5*(6-1)=2.5
    assert tensor.tolist() == pytest.approx([2.5, 2.5])

    metadata_path = output_pt.with_suffix("").with_name(output_pt.stem + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["designation"] == EXPECTED_DESIGNATION
    assert metadata["t_constant"] == 6
    assert metadata["value_mode"] == "tcorr_plus_lambda_length_gap"
    assert metadata["length_lambda"] == pytest.approx(0.5)
    assert metadata["vector_size_n"] == 2
    assert metadata["rows_seen_before_filter"] == 2
    assert metadata["rows_seen_after_filter"] == 2
    assert metadata["rows_filtered_by_valid_split"] == 0
