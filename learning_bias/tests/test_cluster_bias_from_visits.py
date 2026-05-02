from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from cluster_bias_from_visits import (  # noqa: E402
    build_cluster_bias_vector,
    compute_cluster_weighted_bias,
    load_bias_vector,
    load_token_to_cluster,
    load_token_visit_counts,
    materialize_token_bias_from_clusters,
    write_eval_closed_form_checkpoint,
)


def test_compute_cluster_weighted_bias_happy_path() -> None:
    token_ids = np.array([0, 1, 2, 3], dtype=np.int64)
    visit_counts = np.array([10, 5, 20, 5], dtype=np.int64)
    token_to_cluster = np.array([0, 0, 1, 1], dtype=np.int64)
    bias = np.array([1.0, 3.0, 10.0, 6.0], dtype=np.float64)

    stats, diagnostics = compute_cluster_weighted_bias(
        token_ids=token_ids,
        visit_counts=visit_counts,
        token_to_cluster=token_to_cluster,
        bias_values=bias,
    )

    assert [s.cluster_id for s in stats] == [0, 1]
    # cluster 0: (1*10 + 3*5)/15 = 1.666...
    assert stats[0].weighted_average_bias == pytest.approx((10.0 + 15.0) / 15.0)
    assert stats[0].total_token_visit_count == 15
    assert stats[0].contributing_token_count == 2
    # cluster 1: (10*20 + 6*5)/25 = 9.2
    assert stats[1].weighted_average_bias == pytest.approx((200.0 + 30.0) / 25.0)
    assert stats[1].total_token_visit_count == 25
    assert stats[1].contributing_token_count == 2
    assert diagnostics.rows_read == 4
    assert diagnostics.rows_used == 4
    assert diagnostics.effective_cluster_count == 2


def test_compute_cluster_weighted_bias_skips_invalid_rows() -> None:
    token_ids = np.array([0, 3, 2, -1, 1], dtype=np.int64)
    visit_counts = np.array([5, 7, 0, 4, 9], dtype=np.int64)
    token_to_cluster = np.array([0, 1, 2], dtype=np.int64)  # token id 3 is missing
    bias = np.array([0.5, 1.5], dtype=np.float64)  # token id 2 is missing in bias

    stats, diagnostics = compute_cluster_weighted_bias(
        token_ids=token_ids,
        visit_counts=visit_counts,
        token_to_cluster=token_to_cluster,
        bias_values=bias,
    )

    assert diagnostics.rows_read == 5
    assert diagnostics.skipped_missing_cluster_mapping == 1
    assert diagnostics.skipped_missing_bias_value == 1
    assert diagnostics.skipped_non_positive_visit_count == 1
    assert diagnostics.skipped_negative_token_id == 1
    # only token 0 and token 1 survive
    assert diagnostics.rows_used == 2
    assert stats[0].cluster_id == 0
    assert stats[0].total_token_visit_count == 5
    assert stats[1].cluster_id == 1
    assert stats[1].total_token_visit_count == 9
    # cluster 2 has no visits but still emitted by default
    assert stats[2].cluster_id == 2
    assert stats[2].weighted_average_bias is None
    assert stats[2].total_token_visit_count == 0


def test_compute_cluster_weighted_bias_omit_empty_clusters() -> None:
    token_ids = np.array([0], dtype=np.int64)
    visit_counts = np.array([2], dtype=np.int64)
    token_to_cluster = np.array([0, 1, 2], dtype=np.int64)
    bias = np.array([4.0, 1.0, 2.0], dtype=np.float64)

    stats, _diag = compute_cluster_weighted_bias(
        token_ids=token_ids,
        visit_counts=visit_counts,
        token_to_cluster=token_to_cluster,
        bias_values=bias,
        include_empty_clusters=False,
    )
    assert [s.cluster_id for s in stats] == [0]
    assert stats[0].weighted_average_bias == pytest.approx(4.0)


def test_loaders_read_expected_artifacts(tmp_path: Path) -> None:
    npz_path = tmp_path / "visits.npz"
    np.savez_compressed(
        npz_path,
        token_ids=np.array([1, 2], dtype=np.int64),
        visit_counts=np.array([3, 4], dtype=np.int64),
    )
    map_path = tmp_path / "token_to_cluster.npy"
    np.save(map_path, np.array([0, 1, 1], dtype=np.int32))
    bias_path = tmp_path / "bias.pt"
    torch.save(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32), bias_path)

    token_ids, visit_counts = load_token_visit_counts(npz_path)
    token_to_cluster = load_token_to_cluster(map_path)
    bias = load_bias_vector(bias_path)

    assert token_ids.tolist() == [1, 2]
    assert visit_counts.tolist() == [3, 4]
    assert token_to_cluster.tolist() == [0, 1, 1]
    assert bias.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_build_and_write_eval_closed_form_checkpoint(tmp_path: Path) -> None:
    token_to_cluster = np.array([0, 1, 1, 2], dtype=np.int64)
    stats, diagnostics = compute_cluster_weighted_bias(
        token_ids=np.array([0, 1], dtype=np.int64),
        visit_counts=np.array([2, 3], dtype=np.int64),
        token_to_cluster=token_to_cluster,
        bias_values=np.array([5.0, 7.0, 0.0, 0.0], dtype=np.float64),
    )
    cluster_bias = build_cluster_bias_vector(
        cluster_stats=stats,
        num_clusters=3,
        empty_cluster_fill_value=-1.0,
    )
    assert cluster_bias.tolist() == pytest.approx([5.0, 7.0, -1.0])
    token_bias = materialize_token_bias_from_clusters(token_to_cluster, cluster_bias)
    assert token_bias.tolist() == pytest.approx([5.0, 7.0, 7.0, -1.0])

    out_pt = tmp_path / "cluster_bias.pt"
    write_eval_closed_form_checkpoint(
        output_path=out_pt,
        token_bias=token_bias,
        cluster_bias=cluster_bias,
        diagnostics=diagnostics,
    )
    payload = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert isinstance(payload, dict)
    assert "delta" in payload and "delta_logz" in payload and "metadata" in payload
    assert torch.equal(payload["delta"], payload["delta_logz"])
    assert tuple(payload["delta"].shape) == (4,)
    assert payload["metadata"]["value_domain"] == "delta"

