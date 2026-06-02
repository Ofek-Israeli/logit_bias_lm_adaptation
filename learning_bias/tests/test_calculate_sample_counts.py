from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from calculate_sample_counts import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _compute_sample_counts,
    _resolve_run_args,
    main as sample_counts_main,
)
from ips_matrix import _shard_dataset_with_compact_index  # noqa: E402
from compute_iwre_from_confirmatory_dataset import _load_valid_problem_keys  # noqa: E402


def test_resolve_run_args_reads_sample_counts_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        num_sampled_positions=None,
        output_json=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "SAMPLE_COUNTS_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "SAMPLE_COUNTS_SPLIT_YAML_PATH": str(split_yaml),
        "SAMPLE_COUNTS_NUM_SAMPLED_POSITIONS": "8",
        "SAMPLE_COUNTS_OUTPUT_JSON_PATH": "/tmp/out.json",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["input_jsonl"] == str(Path("/tmp/in.jsonl").resolve())
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["num_sampled_positions"] == 8
    assert resolved["output_json"] == str(Path("/tmp/out.json").resolve())


def test_resolve_run_args_rejects_designation_mismatch(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl="/tmp/in.jsonl",
        split_yaml_path=str(split_yaml),
        num_sampled_positions=2,
        output_json="/tmp/out.json",
    )
    cfg = {"DESIGNATION": "ips_matrix"}

    with pytest.raises(ValueError, match="requires designation"):
        _resolve_run_args(args, cfg)


def test_compute_sample_counts_matches_row_mass_filtering_and_order(tmp_path: Path) -> None:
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

    sample_counts, counts = _compute_sample_counts(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        sampled_positions=3,
    )

    assert counts["rows_seen_before_filter"] == 3
    assert counts["rows_filtered_by_valid_split"] == 1
    assert counts["rows_seen_after_filter"] == 2
    assert sample_counts == [2, 3]  # min(3,2), min(3,4) in retained row order
    assert sum(sample_counts) == 5

    shard_path = tmp_path / "worker_0.jsonl"
    shard_meta = _shard_dataset_with_compact_index(
        input_jsonl=input_jsonl,
        shard_paths=[shard_path],
        max_rows=0,
        valid_problem_keys=valid_problem_keys,
    )
    assert counts["rows_seen_after_filter"] == shard_meta["rows_seen"]
    shard_lines = [json.loads(line) for line in shard_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    retained_lengths = [len(entry["__row_payload__"]["generated_token_ids"]) for entry in shard_lines]
    assert sample_counts == [min(3, int(x)) for x in retained_lengths]


def test_main_writes_sample_counts_json_and_totals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    rows = [
        {
            "hf_split": "train",
            "problem_index": 0,
            "benchmark": "gsm8k",
            "generated_token_ids": [1, 2, 3],  # excluded
        },
        {
            "hf_split": "train",
            "problem_index": 1,
            "benchmark": "gsm8k",
            "generated_token_ids": [4],
        },
        {
            "hf_split": "train",
            "problem_index": 2,
            "benchmark": "gsm8k",
            "generated_token_ids": [5, 6],
        },
    ]
    input_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    output_json = tmp_path / "sample_counts.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calculate_sample_counts.py",
            "--input-jsonl",
            str(input_jsonl),
            "--split-yaml-path",
            str(split_yaml),
            "--num-sampled-positions",
            "2",
            "--output-json",
            str(output_json),
        ],
    )
    sample_counts_main()

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["designation"] == EXPECTED_DESIGNATION
    assert payload["num_sampled_positions_p"] == 2
    assert payload["rows_seen_before_filter"] == 3
    assert payload["rows_filtered_by_valid_split"] == 1
    assert payload["num_rows_matrix_n"] == 2
    assert payload["p_n"] == [1, 2]
    assert payload["p_total"] == 3
    assert payload["p_total"] == sum(payload["p_n"])

    keys = list(payload.keys())
    assert keys.index("p_total") < keys.index("p_n")
    assert keys.index("runtime_sec") < keys.index("p_n")

    raw = output_json.read_text(encoding="utf-8")
    assert raw.find('"p_total"') < raw.find('"p_n"')
    assert raw.find('"runtime_sec"') < raw.find('"p_n"')
