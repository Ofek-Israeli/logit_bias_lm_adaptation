from __future__ import annotations

from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from transform_c_d import main as transform_cd_main  # noqa: E402


def test_transform_c_d_formula_with_unseen_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_pt = tmp_path / "cd.pt"
    output_pt = tmp_path / "out.pt"
    cd = torch.tensor(
        [
            [0.0, 0.0],  # unseen
            [2.0, 3.0],  # seen positive
            [1.0, 0.0],  # seen positive
        ],
        dtype=torch.float32,
    )
    torch.save(cd, input_pt)

    tau = 2.0
    epsilon = 0.25
    floor = 0.7

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_c_d.py",
            "--input-pt",
            str(input_pt),
            "--tau",
            str(tau),
            "--epsilon",
            str(epsilon),
            "--floor-for-unseen-tokens",
            str(floor),
            "--output-pt",
            str(output_pt),
            "--expected-size",
            "3",
        ],
    )
    transform_cd_main()

    out = torch.load(output_pt)
    scale = epsilon ** (1.0 / tau)
    inside = torch.tensor([floor, scale * 2.0 + 3.0, scale * 1.0 + 0.0], dtype=torch.float64)
    expected = torch.log(inside).to(torch.float32)
    assert out.shape == (3,)
    assert out.dtype == torch.float32
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)


def test_transform_c_d_clamps_non_positive_seen_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_pt = tmp_path / "cd.pt"
    output_pt = tmp_path / "out.pt"
    cd = torch.tensor(
        [
            [-2.0, 1.0],  # seen, inside=-1 -> clamp
            [0.0, 0.0],  # unseen -> floor
            [0.2, 0.2],  # seen positive
        ],
        dtype=torch.float32,
    )
    torch.save(cd, input_pt)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_c_d.py",
            "--input-pt",
            str(input_pt),
            "--tau",
            "1.0",
            "--epsilon",
            "1.0",
            "--floor-for-unseen-tokens",
            "0.5",
            "--output-pt",
            str(output_pt),
            "--expected-size",
            "3",
        ],
    )
    transform_cd_main()

    out = torch.load(output_pt)
    tiny = torch.finfo(torch.float64).tiny
    expected = torch.log(torch.tensor([tiny, 0.5, 0.4], dtype=torch.float64)).to(torch.float32)
    assert out.shape == (3,)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)


def test_transform_c_d_rejects_invalid_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_pt = tmp_path / "bad.pt"
    output_pt = tmp_path / "out.pt"
    bad = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    torch.save(bad, input_pt)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_c_d.py",
            "--input-pt",
            str(input_pt),
            "--tau",
            "1.0",
            "--epsilon",
            "1.0",
            "--floor-for-unseen-tokens",
            "0.5",
            "--output-pt",
            str(output_pt),
            "--expected-size",
            "3",
        ],
    )
    with pytest.raises(ValueError, match="Expected rank-2 tensor"):
        transform_cd_main()
