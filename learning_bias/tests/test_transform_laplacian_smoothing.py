from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from transform_laplacian_smoothing import (  # noqa: E402
    CONFIDENCE_MODE_ALL_ONES,
    CONFIDENCE_MODE_SQRT_TOKEN_COUNT,
    _confidence_from_matrix,
    _prune_top_r_sparse,
    _solve_laplacian_smoothed,
    _solve_laplacian_smoothed_multi_gpu,
    _symmetrize,
    main as laplace_main,
)


def _make_sparse_from_dense(dense: torch.Tensor) -> torch.Tensor:
    return dense.to_sparse_coo().coalesce()


def test_confidence_all_ones_mode() -> None:
    m = torch.tensor(
        [
            [1.0, 0.0, 2.0],
            [0.0, 3.0, 0.0],
        ],
        dtype=torch.float64,
    )
    c = _confidence_from_matrix(m, mode=CONFIDENCE_MODE_ALL_ONES, dtype=torch.float64, device=torch.device("cpu"))
    assert c.tolist() == pytest.approx([1.0, 1.0, 1.0])


def test_confidence_sqrt_token_count_mode_dense() -> None:
    m = torch.tensor(
        [
            [1.0, 0.0, 2.0],
            [0.0, 3.0, 0.0],
            [4.0, 0.0, 5.0],
        ],
        dtype=torch.float64,
    )
    c = _confidence_from_matrix(
        m,
        mode=CONFIDENCE_MODE_SQRT_TOKEN_COUNT,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )
    # Non-zero counts by column are [2, 1, 2].
    assert c.tolist() == pytest.approx([2.0**0.5, 1.0, 2.0**0.5])


def test_prune_top_r_sparse_keeps_at_most_r_per_row() -> None:
    dense_w = torch.tensor(
        [
            [0.0, 0.2, 0.9, 0.1],
            [0.3, 0.0, 0.4, 0.8],
            [0.7, 0.5, 0.0, 0.6],
            [0.2, 0.9, 0.3, 0.0],
        ],
        dtype=torch.float64,
    )
    sparse_w = _make_sparse_from_dense(dense_w)
    pruned = _prune_top_r_sparse(sparse_w, top_r=2).coalesce()
    rows = pruned.indices()[0]
    for row in range(dense_w.shape[0]):
        assert int((rows == row).sum().item()) <= 2


def test_symmetrize_sparse_is_symmetric() -> None:
    dense_w = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [0.3, 0.0, 0.2],
            [0.5, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    sparse_w = _make_sparse_from_dense(dense_w)
    ws = _symmetrize(sparse_w).to_dense()
    assert torch.allclose(ws, ws.transpose(0, 1), atol=1e-12)


def test_main_writes_centered_output_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vector = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    matrix = torch.tensor(
        [
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 3.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 4.0],
        ],
        dtype=torch.float32,
    ).to_sparse_csr()
    vector_path = tmp_path / "v.pt"
    matrix_path = tmp_path / "m.pt"
    out_path = tmp_path / "laplace.pt"
    torch.save(vector, vector_path)
    torch.save(matrix, matrix_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transform_laplacian_smoothing.py",
            "--vector-pt",
            str(vector_path),
            "--matrix-pt",
            str(matrix_path),
            "--tau",
            "1.2",
            "--lambda-smooth",
            "0.3",
            "--confidence-mode",
            "sqrt_token_count",
            "--top-r",
            "2",
            "--eps",
            "1e-8",
            "--max-iters",
            "200",
            "--rtol",
            "1e-7",
            "--atol",
            "1e-9",
            "--dtype",
            "float64",
            "--devices",
            "cpu",
            "--output-pt",
            str(out_path),
        ],
    )
    laplace_main()

    out = torch.load(out_path, map_location="cpu")
    assert out.ndim == 1
    assert out.shape[0] == 4
    assert torch.isfinite(out).all()
    # Final output should be centered by contract.
    assert abs(float(out.mean().item())) < 1e-5

    metadata_path = out_path.with_suffix("").with_name(out_path.stem + ".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["designation"] == "transform_laplacian_smoothing"
    assert metadata["confidence_mode"] == "sqrt_token_count"
    assert metadata["top_r"] == 2
    assert metadata["solver"]["name"] == "conjugate_gradient"
    assert metadata["output_shape"] == [4]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 CUDA devices")
def test_multi_gpu_solver_matches_single_device() -> None:
    dev0 = torch.device("cuda:0")
    devices = [f"cuda:{i}" for i in range(2)]
    dtype = torch.float64

    dense_w = torch.tensor(
        [
            [2.0, 0.5, 0.2, 0.0],
            [0.5, 3.0, 0.0, 0.3],
            [0.2, 0.0, 1.5, 0.4],
            [0.0, 0.3, 0.4, 2.5],
        ],
        dtype=dtype,
        device=dev0,
    )
    w = _symmetrize(dense_w.to_sparse_coo())
    delta_raw = torch.tensor([0.3, -0.2, 0.1, -0.4], dtype=dtype, device=dev0)
    c = torch.tensor([1.0, 1.4, 1.2, 1.1], dtype=dtype, device=dev0)

    single_sol, single_stats, _ = _solve_laplacian_smoothed(
        delta_raw=delta_raw,
        w=w,
        c=c,
        lambda_smooth=0.35,
        max_iters=200,
        rtol=1e-9,
        atol=1e-11,
    )
    multi_sol, multi_stats, _ = _solve_laplacian_smoothed_multi_gpu(
        delta_raw=delta_raw,
        w=w,
        c=c,
        lambda_smooth=0.35,
        max_iters=200,
        rtol=1e-9,
        atol=1e-11,
        devices=devices,
    )
    assert single_stats["converged"] is True
    assert multi_stats["converged"] is True
    assert multi_stats["backend"] == "multi_gpu_row_sharded"
    assert len(multi_stats["per_device_stats"]) == 2
    assert torch.allclose(multi_sol, single_sol, atol=1e-7, rtol=1e-7)
