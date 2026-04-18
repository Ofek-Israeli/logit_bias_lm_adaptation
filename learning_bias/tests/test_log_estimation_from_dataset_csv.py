from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from log_estimation_from_dataset import (
    _accumulate_stats,
    _detect_input_mode,
    _load_counts_from_csv,
    _materialize_vectors,
)


def _write_csv(path: Path, rows: list[tuple[int, int, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("token_id,n_correct,n_incorrect\n")
        for token_id, n_correct, n_incorrect in rows:
            f.write(f"{token_id},{n_correct},{n_incorrect}\n")


def test_csv_formula_path_matches_requested_z_definition(tmp_path: Path) -> None:
    csv_path = tmp_path / "counts.csv"
    _write_csv(
        csv_path,
        [
            (0, 2, 2),  # z = 0.5*(exp(1/tau)-1)+1
            (1, 0, 3),  # z = 1
            (2, 4, 0),  # z = exp(1/tau)
            (3, 0, 0),  # unseen
        ],
    )

    tau = 1.0
    sum_z, count_z, n_correct, n_incorrect, metadata = _load_counts_from_csv(
        input_path=csv_path,
        vocab_size=6,
        tau=tau,
    )

    exp_one_over_tau = math.exp(1.0 / tau)
    z_expected = np.zeros(6, dtype=np.float64)
    z_expected[0] = 0.5 * (exp_one_over_tau - 1.0) + 1.0
    z_expected[1] = 1.0
    z_expected[2] = exp_one_over_tau

    assert int(n_correct.sum()) == 6
    assert int(n_incorrect.sum()) == 5
    np.testing.assert_allclose(count_z[:4], np.array([4.0, 3.0, 4.0, 0.0]))
    observed = count_z > 0
    np.testing.assert_allclose(sum_z[observed] / count_z[observed], z_expected[observed], rtol=1e-12, atol=0)
    assert metadata["z_exp_formula"] == "n_correct/(n_correct+n_incorrect)*(exp(1/tau)-1)+1"

    z_vec, logz_vec, delta_vec, extra_meta = _materialize_vectors(sum_z=sum_z, count_z=count_z)
    assert z_vec.shape == (6,)
    assert logz_vec.shape == (6,)
    assert delta_vec.shape == (6,)
    assert np.isfinite(z_vec).all()
    assert np.isfinite(logz_vec).all()
    assert np.isfinite(delta_vec).all()
    assert extra_meta["seen_tokens"] == 3
    assert extra_meta["unseen_tokens"] == 3


def test_csv_invalid_header_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad_header.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("token_id,n_correct,wrong_name\n")
        f.write("0,1,1\n")

    with pytest.raises(ValueError, match="Invalid CSV header"):
        _load_counts_from_csv(input_path=csv_path, vocab_size=8, tau=1.0)


def test_csv_negative_count_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "negative.csv"
    _write_csv(csv_path, [(0, -1, 2)])

    with pytest.raises(ValueError, match="non-negative"):
        _load_counts_from_csv(input_path=csv_path, vocab_size=8, tau=1.0)


def test_csv_token_id_out_of_range_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "out_of_range.csv"
    _write_csv(csv_path, [(100, 1, 1)])

    with pytest.raises(ValueError, match="out of range"):
        _load_counts_from_csv(input_path=csv_path, vocab_size=8, tau=1.0)


def test_jsonl_path_still_works_for_basic_case(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "examples.jsonl"
    rows = [
        {"output_token_ids": [2, 3], "correctness": True},
        {"output_token_ids": [3, 5], "correctness": False},
    ]
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    sum_z, count_z, n_correct, n_incorrect, metadata = _accumulate_stats(
        input_path=jsonl_path,
        vocab_size=10,
        max_rows=0,
        num_sampled_positions=2,
        seed=123,
        tau=1.0,
    )

    exp_one_over_tau = math.exp(1.0)
    assert metadata["schema_version"] == "log_estimation_from_dataset_v1"
    np.testing.assert_allclose(count_z[[2, 3, 5]], np.array([1.0, 2.0, 1.0]))
    np.testing.assert_allclose(sum_z[2], exp_one_over_tau)
    np.testing.assert_allclose(sum_z[3], exp_one_over_tau + 1.0)
    np.testing.assert_allclose(sum_z[5], 1.0)
    assert int(n_correct[2]) == 1
    assert int(n_correct[3]) == 1
    assert int(n_incorrect[3]) == 1
    assert int(n_incorrect[5]) == 1


def test_auto_detect_input_mode_csv_by_header(tmp_path: Path) -> None:
    csv_path = tmp_path / "no_extension_input"
    _write_csv(csv_path, [(0, 1, 1)])
    assert _detect_input_mode(csv_path) == "csv"


def test_auto_detect_input_mode_jsonl_by_first_line(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "no_extension_input"
    with jsonl_path.open("w", encoding="utf-8") as f:
        f.write('{"output_token_ids":[1],"correctness":true}\n')
    assert _detect_input_mode(jsonl_path) == "jsonl"
