from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from compute_A_B_from_confirmatory_dataset import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _counts_to_denom_add,
    _parse_c_list,
    _parse_k_list,
    _resolve_run_args,
    _sample_positions_ordered,
)
from transform_A_B_with_tau import main as transform_ab_main  # noqa: E402


def test_counts_to_denom_add_uses_c_over_sqrt_n() -> None:
    counts = torch.tensor([0, 4, 9], dtype=torch.int64).numpy()
    out = _counts_to_denom_add(counts, c_value=2.0)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(1.0)
    assert out[2] == pytest.approx(2.0 / 3.0)


def test_resolve_run_args_reads_ab_config_and_c(tmp_path: Path) -> None:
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
        c=None,
        c_list=None,
        k_list=None,
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "AB_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "AB_SPLIT_YAML_PATH": str(split_yaml),
        "AB_NUM_SAMPLED_POSITIONS": "2",
        "AB_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "AB_DEVICES": "cuda:0,cuda:1",
        "AB_BATCH_SIZE": "4",
        "AB_SEED": "123",
        "AB_MAX_ROWS": "0",
        "AB_DTYPE": "float16",
        "AB_C": "0.25",
        "TRUST_REMOTE_CODE": "y",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["num_sampled_positions"] == 2
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["devices"] == ["cuda:0", "cuda:1"]
    assert resolved["batch_size"] == 4
    assert resolved["seed"] == 123
    assert resolved["c"] == pytest.approx(0.25)
    assert resolved["k_list"] == [2]


def test_parse_k_list_and_resolve_with_k_list_override(tmp_path: Path) -> None:
    assert _parse_k_list("8,1,8,4") == [1, 4, 8]
    with pytest.raises(ValueError):
        _parse_k_list("0,4")

    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl="/tmp/in.jsonl",
        split_yaml_path=str(split_yaml),
        num_sampled_positions=2,
        k_list="1,4,8",
        output_pt="/tmp/out.pt",
        model_name=None,
        seed=123,
        batch_size=4,
        max_rows=0,
        dtype="float16",
        devices="cuda:0",
        trust_remote_code=True,
        progress_log_every=10,
        c=0.0,
        c_list=None,
    )
    resolved = _resolve_run_args(args, {"DESIGNATION": EXPECTED_DESIGNATION})
    assert resolved["k_list"] == [1, 4, 8]
    assert resolved["num_sampled_positions"] == 8


def test_parse_c_list_and_resolve_with_c_list_override(tmp_path: Path) -> None:
    assert _parse_c_list("0.1,0,0.1,0.2") == [0.0, 0.1, 0.2]
    with pytest.raises(ValueError):
        _parse_c_list("-0.1,0.4")

    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl="/tmp/in.jsonl",
        split_yaml_path=str(split_yaml),
        num_sampled_positions=2,
        k_list="1,4",
        output_pt="/tmp/out.pt",
        model_name=None,
        seed=123,
        batch_size=4,
        max_rows=0,
        dtype="float16",
        devices="cuda:0",
        trust_remote_code=True,
        progress_log_every=10,
        c=99.0,
        c_list="0,0.25,0.5",
    )
    resolved = _resolve_run_args(args, {"DESIGNATION": EXPECTED_DESIGNATION})
    assert resolved["c_list"] == [0.0, 0.25, 0.5]
    assert resolved["c"] == pytest.approx(0.0)


def test_sample_positions_ordered_is_deterministic() -> None:
    a = _sample_positions_ordered(20, s=8, seed=7, row_index=9)
    b = _sample_positions_ordered(20, s=8, seed=7, row_index=9)
    assert a == b
    assert len(a) == 8
    assert len(set(a)) == 8


def test_transform_ab_with_tau_formula(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_pt = tmp_path / "ab.pt"
    output_pt = tmp_path / "out.pt"
    ab = torch.tensor(
        [
            [0.0, 1.0],
            [1.5, 2.0],
            [2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    torch.save(ab, input_pt)
    tau = 2.0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_A_B_with_tau.py",
            "--input-pt",
            str(input_pt),
            "--tau",
            str(tau),
            "--output-pt",
            str(output_pt),
            "--expected-size",
            "3",
        ],
    )
    transform_ab_main()

    out = torch.load(output_pt)
    expected = torch.log(ab[:, 0] + torch.exp(torch.tensor(1.0 / tau)) * ab[:, 1])
    assert out.shape == (3,)
    assert torch.allclose(out, expected.float(), atol=1e-6, rtol=1e-6)


def test_transform_ab_with_tau_clamps_non_positive_before_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_pt = tmp_path / "ab.pt"
    output_pt = tmp_path / "out.pt"
    ab = torch.tensor(
        [
            [0.0, 0.0],   # exactly zero -> clamped
            [-1.0, 0.0],  # negative -> clamped
            [0.5, 0.5],   # positive -> unchanged path
        ],
        dtype=torch.float32,
    )
    torch.save(ab, input_pt)
    tau = 1.0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_A_B_with_tau.py",
            "--input-pt",
            str(input_pt),
            "--tau",
            str(tau),
            "--output-pt",
            str(output_pt),
            "--expected-size",
            "3",
        ],
    )
    transform_ab_main()

    out = torch.load(output_pt)
    transformed_input = ab[:, 0].double() + torch.exp(torch.tensor(1.0 / tau, dtype=torch.float64)) * ab[:, 1].double()
    min_positive = torch.finfo(torch.float64).tiny
    expected = torch.log(torch.clamp(transformed_input, min=min_positive)).float()
    assert out.shape == (3,)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)
