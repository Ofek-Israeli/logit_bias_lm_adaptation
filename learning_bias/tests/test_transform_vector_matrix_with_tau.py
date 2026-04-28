from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from transform_vector_matrix_with_tau import (  # noqa: E402
    _compute_weighted_product,
    _left_multiply_vector_with_sparse_csr,
    main as tau_matmul_main,
)


def test_left_multiply_sparse_matches_dense_reference() -> None:
    crow = torch.tensor([0, 2, 3], dtype=torch.int64)
    col = torch.tensor([0, 3, 2], dtype=torch.int64)
    val = torch.tensor([1.5, 2.0, 4.0], dtype=torch.float32)
    m = torch.sparse_csr_tensor(crow, col, val, size=(2, 5), dtype=torch.float32)
    v = torch.tensor([2.0, 3.0], dtype=torch.float32)

    got = _left_multiply_vector_with_sparse_csr(v, m)
    dense = m.to_dense()
    expected = v @ dense
    assert torch.allclose(got, expected, atol=1e-6)


def test_compute_weighted_product_dense_cpu() -> None:
    vector = torch.tensor([1.0, 4.0, 9.0], dtype=torch.float64)
    tau = 2.0
    scaled = torch.pow(vector, 1.0 / tau).to(torch.float64)
    matrix = torch.tensor(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=torch.float64,
    )

    got, stats = _compute_weighted_product(
        scaled,
        matrix,
        devices=["cpu"],
        dtype=torch.float64,
        chunk_cols=1,
    )
    expected = scaled @ matrix
    assert stats[0]["rows_assigned"] == 3
    assert torch.allclose(got, expected, atol=1e-10)


def test_compute_weighted_product_sparse_cpu() -> None:
    vector = torch.tensor([1.0, 8.0, 27.0], dtype=torch.float64)
    tau = 3.0
    scaled = torch.pow(vector, 1.0 / tau).to(torch.float64)
    dense = torch.tensor(
        [
            [1.0, 0.0, 2.0],
            [0.0, 3.0, 0.0],
            [4.0, 0.0, 5.0],
        ],
        dtype=torch.float64,
    )
    sparse = dense.to_sparse_csr()
    got, _ = _compute_weighted_product(
        scaled,
        sparse,
        devices=["cpu"],
        dtype=torch.float64,
        chunk_cols=0,
    )
    expected = scaled @ dense
    assert torch.allclose(got, expected, atol=1e-10)


def test_main_writes_output_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vector = torch.tensor([0.0, 4.0], dtype=torch.float32)
    matrix = torch.tensor([[2.0, 0.0], [3.0, 5.0]], dtype=torch.float32)
    vector_path = tmp_path / "vector.pt"
    matrix_path = tmp_path / "matrix.pt"
    out_path = tmp_path / "out.pt"
    torch.save(vector, vector_path)
    torch.save(matrix, matrix_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_vector_matrix_with_tau.py",
            "--vector-pt",
            str(vector_path),
            "--matrix-pt",
            str(matrix_path),
            "--tau",
            "2.0",
            "--k",
            "0.25",
            "--output-pt",
            str(out_path),
            "--devices",
            "cpu",
            "--dtype",
            "float32",
            "--eps",
            "1e-6",
        ],
    )
    tau_matmul_main()

    out = torch.load(out_path, map_location="cpu")
    scaled = torch.pow(torch.clamp(vector.to(torch.float64), min=1e-6), 0.5)
    expected = torch.log(torch.clamp(0.25 + (scaled @ matrix.to(torch.float64)), min=1e-6)).to(torch.float32)
    assert torch.allclose(out, expected, atol=1e-6)

    metadata_path = out_path.with_suffix("").with_name(out_path.stem + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["matrix_layout"] == "torch.strided"
    assert metadata["num_vector_non_positive_clamped"] == 1
    assert metadata["k"] == pytest.approx(0.25)
    assert metadata["devices"] == ["cpu"]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 CUDA devices")
def test_multi_gpu_parity_dense() -> None:
    vector = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    matrix = torch.arange(1, 25, dtype=torch.float32).reshape(4, 6)
    tau = 2.5
    scaled = torch.pow(vector.to(torch.float64), 1.0 / tau).to(torch.float32)
    devices = [f"cuda:{i}" for i in range(2)]
    multi, _ = _compute_weighted_product(
        scaled,
        matrix,
        devices=devices,
        dtype=torch.float32,
        chunk_cols=3,
    )
    single, _ = _compute_weighted_product(
        scaled,
        matrix,
        devices=[devices[0]],
        dtype=torch.float32,
        chunk_cols=3,
    )
    assert torch.allclose(multi, single, atol=1e-4, rtol=1e-4)
