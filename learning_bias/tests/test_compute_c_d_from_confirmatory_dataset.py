from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from compute_c_d_from_confirmatory_dataset import (  # noqa: E402
    EXPECTED_DESIGNATION,
    CdWorkItem,
    _resolve_run_args,
    _sample_positions_ordered,
    _score_batch_cd,
    main as cd_main,
)

TEST_VOCAB_SIZE = 64


def test_resolve_run_args_reads_cd_config(tmp_path: Path) -> None:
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
        "CD_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "CD_SPLIT_YAML_PATH": str(split_yaml),
        "CD_NUM_SAMPLED_POSITIONS": "8",
        "CD_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "CD_DEVICES": "cuda:0,cuda:1",
        "CD_BATCH_SIZE": "4",
        "CD_SEED": "123",
        "CD_MAX_ROWS": "7",
        "CD_DTYPE": "float16",
        "TRUST_REMOTE_CODE": "y",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["num_sampled_positions"] == 8
    assert resolved["devices"] == ["cuda:0", "cuda:1"]
    assert resolved["batch_size"] == 4
    assert resolved["seed"] == 123
    assert resolved["max_rows"] == 7


def test_sample_positions_ordered_is_deterministic() -> None:
    a = _sample_positions_ordered(20, s=8, seed=7, row_index=9)
    b = _sample_positions_ordered(20, s=8, seed=7, row_index=9)
    assert a == b
    assert len(a) == 8
    assert len(set(a)) == 8


def test_score_batch_cd_routes_by_correctness(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_prepare_log_probs(**_kwargs):
        log_probs = torch.full((2, 2, TEST_VOCAB_SIZE), -100.0, dtype=torch.float32)
        log_probs[0, 0, 7] = float(np.log(0.5))
        log_probs[0, 1, 9] = float(np.log(0.25))
        log_probs[1, 1, 7] = float(np.log(0.125))
        return log_probs, [1, 1]

    monkeypatch.setattr(
        "compute_c_d_from_confirmatory_dataset._prepare_log_probs",
        _fake_prepare_log_probs,
    )

    items = [
        CdWorkItem(row_index=0, prompt_text="a", gen_ids=[7, 9], sampled_positions=[0, 1], reward=1.0),
        CdWorkItem(row_index=1, prompt_text="b", gen_ids=[5, 7], sampled_positions=[1], reward=0.0),
    ]
    c_sum = np.zeros(TEST_VOCAB_SIZE, dtype=np.float64)
    d_sum = np.zeros(TEST_VOCAB_SIZE, dtype=np.float64)

    used_positions, clamped_positions = _score_batch_cd(
        items=items,
        tokenizer=None,
        model=None,
        pad_token_id=0,
        device="cpu",
        c_sum=c_sum,
        d_sum=d_sum,
    )

    assert used_positions == 3
    assert clamped_positions == 0
    assert d_sum[7] == pytest.approx(2.0)
    assert d_sum[9] == pytest.approx(4.0)
    assert c_sum[7] == pytest.approx(8.0)


def test_main_writes_cd_tensor_and_metadata_sum_sampled_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    input_jsonl.write_text(json.dumps({"dummy": True}) + "\n", encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    output_pt = tmp_path / "cd.pt"

    monkeypatch.setattr("compute_c_d_from_confirmatory_dataset._load_valid_problem_keys", lambda _p: set())

    def _fake_shard_dataset(**_kwargs):
        return {
            "rows_seen": 1,
            "rows_seen_before_filter": 1,
            "rows_seen_after_filter": 1,
            "rows_filtered_by_valid_split": 0,
            "per_worker_rows": [1],
        }

    monkeypatch.setattr("compute_c_d_from_confirmatory_dataset._shard_dataset", _fake_shard_dataset)

    def _fake_run_score_cd(**_kwargs):
        c_sum = np.zeros(TEST_VOCAB_SIZE, dtype=np.float64)
        d_sum = np.zeros(TEST_VOCAB_SIZE, dtype=np.float64)
        c_sum[0] = 3.0
        d_sum[1] = 5.0
        return {
            "c_sum": c_sum,
            "d_sum": d_sum,
            "rows_processed": 1,
            "rows_skipped_empty": 0,
            "used_positions": 2,
            "clamped_positions": 0,
            "vocab_size": TEST_VOCAB_SIZE,
        }

    monkeypatch.setattr("compute_c_d_from_confirmatory_dataset._run_score_cd", _fake_run_score_cd)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compute_c_d_from_confirmatory_dataset.py",
            "--input-jsonl",
            str(input_jsonl),
            "--split-yaml-path",
            str(split_yaml),
            "--num-sampled-positions",
            "2",
            "--output-pt",
            str(output_pt),
            "--model-name",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "--seed",
            "42",
            "--batch-size",
            "1",
            "--max-rows",
            "1",
            "--dtype",
            "float32",
            "--devices",
            "cpu",
            "--progress-log-every",
            "0",
            "--no-trust-remote-code",
        ],
    )
    cd_main()

    tensor = torch.load(output_pt, map_location="cpu")
    assert tensor.shape == (TEST_VOCAB_SIZE, 2)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    assert tensor[0, 0].item() == pytest.approx(3.0)
    assert tensor[1, 1].item() == pytest.approx(5.0)

    metadata_path = output_pt.with_suffix("").with_name(output_pt.stem + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["sum_sampled_positions"] == 2
