from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from ips_matrix import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _resolve_run_args,
    _sample_positions_ordered,
    left_multiply_vector_with_sparse_csr,
    main as row_mass_main,
)

TEST_VOCAB_SIZE = 32


def test_resolve_run_args_reads_row_mass_config(tmp_path: Path) -> None:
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
        "IPS_MATRIX_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "IPS_MATRIX_SPLIT_YAML_PATH": str(split_yaml),
        "IPS_MATRIX_NUM_SAMPLED_POSITIONS": "8",
        "IPS_MATRIX_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "IPS_MATRIX_DEVICES": "cuda:0,cuda:1",
        "IPS_MATRIX_BATCH_SIZE": "4",
        "IPS_MATRIX_SEED": "123",
        "IPS_MATRIX_MAX_ROWS": "7",
        "IPS_MATRIX_DTYPE": "float16",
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


def test_left_multiply_vector_matches_dense_reference() -> None:
    crow = torch.tensor([0, 2, 4], dtype=torch.int64)
    col = torch.tensor([1, 3, 0, 3], dtype=torch.int64)
    val = torch.tensor([5.0, 1.0, 2.0, 4.0], dtype=torch.float32)
    m = torch.sparse_csr_tensor(crow, col, val, size=(2, 5), dtype=torch.float32)
    v = torch.tensor([2.0, 3.0], dtype=torch.float32)

    got = left_multiply_vector_with_sparse_csr(v, m)

    dense = torch.zeros((2, 5), dtype=torch.float32)
    dense[0, 1] = 5.0
    dense[0, 3] = 1.0
    dense[1, 0] = 2.0
    dense[1, 3] = 4.0
    expected = v @ dense
    assert torch.allclose(got.cpu(), expected.cpu(), atol=1e-6)


def test_main_writes_sparse_csr_tensor_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_jsonl = tmp_path / "in.jsonl"
    input_jsonl.write_text(json.dumps({"dummy": True}) + "\n", encoding="utf-8")
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid: []\n", encoding="utf-8")
    output_pt = tmp_path / "row_mass.pt"

    monkeypatch.setattr(
        "ips_matrix._load_valid_problem_keys",
        lambda _p: set(),
    )

    def _fake_shard_dataset(**_kwargs):
        return {
            "rows_seen": 2,
            "rows_seen_before_filter": 2,
            "rows_seen_after_filter": 2,
            "rows_filtered_by_valid_split": 0,
            "per_worker_rows": [2],
        }

    monkeypatch.setattr(
        "ips_matrix._shard_dataset_with_compact_index",
        _fake_shard_dataset,
    )

    contribs_npz = tmp_path / "worker_0.contribs.npz"
    np.savez_compressed(
        contribs_npz,
        row_indices=np.array([0, 0, 1], dtype=np.int64),
        token_ids=np.array([7, 7, 9], dtype=np.int32),
        values=np.array([2.0, 3.0, 4.0], dtype=np.float64),
    )

    def _fake_run_score(**_kwargs):
        return {
            "rows_processed": 2,
            "rows_skipped_empty": 0,
            "used_positions": 3,
            "clamped_positions": 0,
            "worker_output_files": [contribs_npz],
            "vocab_size": TEST_VOCAB_SIZE,
        }

    monkeypatch.setattr("ips_matrix._run_score_row_mass", _fake_run_score)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ips_matrix.py",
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
            "2",
            "--dtype",
            "float32",
            "--devices",
            "cpu",
            "--progress-log-every",
            "0",
            "--no-trust-remote-code",
        ],
    )
    row_mass_main()

    tensor = torch.load(output_pt, map_location="cpu")
    assert tensor.layout == torch.sparse_csr
    assert tuple(tensor.shape) == (2, TEST_VOCAB_SIZE)
    assert tensor.dtype == torch.float32
    dense = tensor.to_dense()
    assert dense[0, 7].item() == pytest.approx(5.0)
    assert dense[1, 9].item() == pytest.approx(4.0)

    metadata_path = output_pt.with_suffix("").with_name(output_pt.stem + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["sum_sampled_positions"] == 3
    assert metadata["total_token_visits"] == 3
    assert metadata["num_tokens_visited"] == 2
    assert metadata["num_rows_matrix_n"] == 2
    assert metadata["sparse_layout"] == "sparse_csr"
    assert metadata["nnz"] == 2
    # Provenance for the prompt-encoding fix. The stub input JSONL row carries no
    # prompt_num_tokens, so the drift check is recorded as skipped.
    assert metadata["prompt_add_special_tokens"] is True
    assert metadata["prompt_length_check"] == "skipped_legacy"

    token_visit_counts_path = output_pt.with_suffix("").with_name(output_pt.stem + ".token_visit_counts.npz")
    with np.load(token_visit_counts_path) as data:
        token_ids = data["token_ids"]
        visit_counts = data["visit_counts"]
    assert token_ids.tolist() == [7, 9]
    assert visit_counts.tolist() == [2, 1]
