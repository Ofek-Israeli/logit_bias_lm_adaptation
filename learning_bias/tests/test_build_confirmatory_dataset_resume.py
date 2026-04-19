from __future__ import annotations

import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from build_confirmatory_dataset import (  # noqa: E402
    _build_generation_tasks,
    _collect_existing_problem_samples,
)


def test_collect_existing_problem_samples_tolerates_missing_example_idx(tmp_path: Path) -> None:
    outputs = tmp_path / "outputs.jsonl"
    rows = [
        {"problem_index": 10, "sample_id": 0},
        {"problem_index": 10, "sample_id": 1},
        {"problem_index": 12, "sample_id": 0, "example_idx": 12},
    ]
    outputs.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    present, total_rows = _collect_existing_problem_samples(outputs)
    assert total_rows == 3
    assert present == {10: {0, 1}, 12: {0}}


def test_build_generation_tasks_fills_missing_problem_and_sample() -> None:
    problems = [
        {"index": 0},
        {"index": 1},
        {"index": 2},
    ]
    present = {
        0: {0, 1, 2, 3},
        1: {0, 2, 3},
    }
    tasks, missing_rows = _build_generation_tasks(
        problems=problems,
        num_outputs_per_example=4,
        present_problem_to_samples=present,
    )

    assert missing_rows == 5
    assert tasks == [
        (1, {"index": 1}, [1]),
        (2, {"index": 2}, [0, 1, 2, 3]),
    ]

