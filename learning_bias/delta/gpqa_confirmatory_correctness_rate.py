#!/usr/bin/env python3
"""Compute correctness rate from the GPQA confirmatory JSONL dataset.

Each line is a JSON object with boolean fields ``correct`` and ``correctness``
(they are kept in sync). The rate is ``num_correct / num_rows`` over non-empty
lines.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_JSONL_PATH = Path(
    "/workspace/ofek-lm-evaluation-harness/learning_bias/confirmatory_ds/gpqa_confirmatory_ds.jsonl"
)


@dataclass(frozen=True)
class GpqaConfirmatoryCorrectnessStats:
    """Aggregates from a GPQA confirmatory JSONL file."""

    path: Path
    num_rows: int
    num_correct: int

    @property
    def correctness_rate(self) -> float:
        if self.num_rows == 0:
            return 0.0
        return float(self.num_correct) / float(self.num_rows)


def compute_gpqa_confirmatory_correctness_rate(
    jsonl_path: Path | str | None = None,
    *,
    truth_key: str = "correct",
) -> GpqaConfirmatoryCorrectnessStats:
    """Stream ``jsonl_path`` and count how many rows are marked correct.

    Parameters
    ----------
    jsonl_path
        Path to ``gpqa_confirmatory_ds.jsonl``. Defaults to ``DEFAULT_JSONL_PATH``.
    truth_key
        JSON key to read (default ``\"correct\"``). Use ``\"correctness\"`` if needed.
    """
    path = Path(jsonl_path or DEFAULT_JSONL_PATH).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    num_rows = 0
    num_correct = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at line {line_no} in {path}")

            num_rows += 1
            if bool(row.get(truth_key, False)):
                num_correct += 1

    return GpqaConfirmatoryCorrectnessStats(
        path=path,
        num_rows=num_rows,
        num_correct=num_correct,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report correctness rate for GPQA confirmatory JSONL."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_JSONL_PATH),
        help="Path to gpqa_confirmatory_ds.jsonl.",
    )
    parser.add_argument(
        "--truth-key",
        default="correct",
        choices=("correct", "correctness"),
        help="Which boolean field defines correctness per row.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    stats = compute_gpqa_confirmatory_correctness_rate(
        args.input,
        truth_key=args.truth_key,
    )
    out = {
        "path": str(stats.path),
        "num_rows": stats.num_rows,
        "num_correct": stats.num_correct,
        "correctness_rate": stats.correctness_rate,
        "truth_key": args.truth_key,
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
