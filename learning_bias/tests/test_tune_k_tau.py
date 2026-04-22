from __future__ import annotations

from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from tune_k_tau import (  # noqa: E402
    _materialize_per_k_ab,
    _parse_float_list,
    _parse_int_list,
    _set_eval_checkpoint_path,
    _write_matrix_txt,
)


def test_parse_int_list_validates_positive_values() -> None:
    assert _parse_int_list("1, 2,10", key="K") == [1, 2, 10]
    with pytest.raises(ValueError):
        _parse_int_list("0,2", key="K")
    with pytest.raises(ValueError):
        _parse_int_list("", key="K")


def test_parse_float_list_validates_positive_values() -> None:
    assert _parse_float_list("0.1, 1,2.5", key="T") == [0.1, 1.0, 2.5]
    with pytest.raises(ValueError):
        _parse_float_list("-0.1,1.0", key="T")
    with pytest.raises(ValueError):
        _parse_float_list("", key="T")


def test_write_matrix_txt_layout(tmp_path: Path) -> None:
    out = tmp_path / "matrix.txt"
    matrix = {
        1: {0.1: 0.2, 0.5: 0.4},
        2: {0.1: 0.3, 0.5: 0.6},
    }
    _write_matrix_txt(out, k_list=[1, 2], tau_list=[0.1, 0.5], matrix=matrix)
    text = out.read_text(encoding="utf-8")
    assert "k\\tau\t0.1\t0.5" in text
    assert "1\t0.200000\t0.400000" in text
    assert "2\t0.300000\t0.600000" in text


def test_set_eval_checkpoint_path_replaces_or_appends(tmp_path: Path) -> None:
    p = tmp_path / "eval.cfg"
    p.write_text('CONFIG_EVAL_CF_CHECKPOINT_PATH="old.pt"\nCONFIG_X=1\n', encoding="utf-8")
    _set_eval_checkpoint_path(p, "/tmp/new.pt")
    out = p.read_text(encoding="utf-8")
    assert 'CONFIG_EVAL_CF_CHECKPOINT_PATH="/tmp/new.pt"' in out
    assert 'CONFIG_EVAL_CF_CHECKPOINT_PATH="old.pt"' not in out

    p2 = tmp_path / "eval2.cfg"
    p2.write_text("CONFIG_X=1\n", encoding="utf-8")
    _set_eval_checkpoint_path(p2, "/tmp/new2.pt")
    out2 = p2.read_text(encoding="utf-8")
    assert 'CONFIG_EVAL_CF_CHECKPOINT_PATH="/tmp/new2.pt"' in out2


def test_materialize_per_k_ab_extracts_each_tensor(tmp_path: Path) -> None:
    src = tmp_path / "ab_multi.pt"
    out_dir = tmp_path / "ab"
    payload = {
        "k_1": torch.zeros((3, 2), dtype=torch.float32),
        "k_4": torch.ones((3, 2), dtype=torch.float32),
    }
    torch.save(payload, src)
    out = _materialize_per_k_ab(src, [1, 4], out_dir)
    assert set(out.keys()) == {1, 4}
    assert out[1].is_file()
    assert out[4].is_file()
    t1 = torch.load(out[1], map_location="cpu")
    t4 = torch.load(out[4], map_location="cpu")
    assert tuple(t1.shape) == (3, 2)
    assert tuple(t4.shape) == (3, 2)
