from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from compute_iwre_from_confirmatory_dataset import VOCAB_SIZE  # noqa: E402
from compute_log_zhat_from_confirmatory_dataset import (  # noqa: E402
    EXPECTED_DESIGNATION,
    _resolve_run_args,
    _transform_ab_obj_to_log_zhat,
    _transform_ab_tensor_to_log_zhat,
)


def test_resolve_run_args_reads_log_zhat_config(tmp_path: Path) -> None:
    split_yaml = tmp_path / "split.yaml"
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")
    args = argparse.Namespace(
        input_jsonl=None,
        split_yaml_path=None,
        num_sampled_positions=None,
        k_list=None,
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
    )
    cfg = {
        "DESIGNATION": EXPECTED_DESIGNATION,
        "LOG_ZHAT_INPUT_JSONL_PATH": "/tmp/in.jsonl",
        "LOG_ZHAT_SPLIT_YAML_PATH": str(split_yaml),
        "LOG_ZHAT_NUM_SAMPLED_POSITIONS": "8",
        "LOG_ZHAT_OUTPUT_PT_PATH": "/tmp/out.pt",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "LOG_ZHAT_DEVICES": "cuda:0,cuda:1",
        "LOG_ZHAT_BATCH_SIZE": "4",
        "LOG_ZHAT_SEED": "123",
        "LOG_ZHAT_MAX_ROWS": "7",
        "LOG_ZHAT_DTYPE": "float16",
        "LOG_ZHAT_C": "0.25",
        "LOG_ZHAT_K_LIST": "1,4,8",
        "LOG_ZHAT_C_LIST": "0.1,0.25",
        "TRUST_REMOTE_CODE": "y",
    }

    resolved = _resolve_run_args(args, cfg)
    assert resolved["split_yaml_path"] == str(split_yaml.resolve())
    assert resolved["num_sampled_positions"] == 8
    assert resolved["devices"] == ["cuda:0", "cuda:1"]
    assert resolved["batch_size"] == 4
    assert resolved["seed"] == 123
    assert resolved["max_rows"] == 7
    assert resolved["c"] == pytest.approx(0.25)
    assert resolved["k_list_raw"] == "1,4,8"
    assert resolved["c_list_raw"] == "0.1,0.25"


def test_transform_ab_tensor_to_log_zhat_clamps_non_positive() -> None:
    ab = torch.zeros((VOCAB_SIZE, 2), dtype=torch.float32)
    ab[0, 1] = 2.0
    ab[1, 1] = 0.0
    ab[2, 1] = -3.0

    out, num_clamped = _transform_ab_tensor_to_log_zhat(ab)
    tiny = torch.finfo(torch.float64).tiny
    assert out.shape == (VOCAB_SIZE,)
    assert out.dtype == torch.float32
    assert num_clamped == VOCAB_SIZE - 1
    assert out[0].item() == pytest.approx(float(torch.log(torch.tensor(2.0, dtype=torch.float64)).item()))
    assert out[1].item() == pytest.approx(float(torch.log(torch.tensor(tiny, dtype=torch.float64)).item()))
    assert out[2].item() == pytest.approx(float(torch.log(torch.tensor(tiny, dtype=torch.float64)).item()))


def test_transform_ab_obj_to_log_zhat_supports_nested_multi_ck() -> None:
    ab = torch.ones((VOCAB_SIZE, 2), dtype=torch.float32)
    nested = {"c_0.1": {"k_1": ab}}
    out, num_clamped = _transform_ab_obj_to_log_zhat(nested)
    assert isinstance(out, dict)
    assert "c_0.1" in out
    assert "k_1" in out["c_0.1"]
    assert out["c_0.1"]["k_1"].shape == (VOCAB_SIZE,)
    assert num_clamped == 0
