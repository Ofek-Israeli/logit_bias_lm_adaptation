#!/usr/bin/env python3
"""Fix GPQA confirmatory correctness using non-strict answer extraction.

This script rewrites a JSONL dataset in place (atomically) by recomputing:
  - predicted_answer_label
  - correct
  - correctness

Correctness is computed by extracting:
  - predicted letter from generated text via strict=False parsing
  - gold letter from solution text (e.g. "(A)")
and comparing them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from response_format import extract_final_answer_letter

DEFAULT_INPUT_PATH = Path(
    "/workspace/ofek-lm-evaluation-harness/learning_bias/confirmatory_ds/gpqa_confirmatory_ds.jsonl"
)
_GOLD_LABEL_RE = re.compile(r"\(?\s*([ABCD])\s*\)?", flags=re.IGNORECASE)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fix GPQA confirmatory JSONL correctness fields in place."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to GPQA confirmatory JSONL file (rewritten atomically in place).",
    )
    return parser.parse_args()


def _extract_gold_letter(solution: str) -> str | None:
    match = _GOLD_LABEL_RE.search(str(solution))
    if match is None:
        return None
    return match.group(1).upper()


def _rewrite_in_place(input_path: Path) -> dict[str, object]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f"{input_path.stem}.",
        suffix=".tmp",
        dir=str(input_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    rows_total = 0
    rows_changed = 0
    num_correct = 0
    num_predicted_answer_label = 0
    num_unparseable_prediction = 0
    num_unparseable_gold = 0

    try:
        with input_path.open("r", encoding="utf-8") as fin, tmp_path.open(
            "w", encoding="utf-8"
        ) as fout:
            for line_no, line in enumerate(fin, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_no} in {input_path}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected JSON object at line {line_no} in {input_path}")

                rows_total += 1
                generated_text = str(row.get("generated_text_full", row.get("generated_text", "")))
                predicted_letter = extract_final_answer_letter(generated_text, strict=False)
                gold_letter = _extract_gold_letter(str(row.get("solution", "")))
                is_correct = bool(
                    predicted_letter is not None
                    and gold_letter is not None
                    and predicted_letter == gold_letter
                )

                if predicted_letter is None:
                    num_unparseable_prediction += 1
                else:
                    num_predicted_answer_label += 1
                if gold_letter is None:
                    num_unparseable_gold += 1
                if is_correct:
                    num_correct += 1

                old_correct = bool(row.get("correct", False))
                old_correctness = bool(row.get("correctness", False))
                old_predicted = row.get("predicted_answer_label")
                new_predicted = f"({predicted_letter})" if predicted_letter is not None else None
                if (
                    old_correct != is_correct
                    or old_correctness != is_correct
                    or old_predicted != new_predicted
                ):
                    rows_changed += 1

                row["predicted_answer_label"] = new_predicted
                row["correct"] = is_correct
                row["correctness"] = is_correct
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

        os.replace(tmp_path, input_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {
        "rows_total": rows_total,
        "rows_changed": rows_changed,
        "num_correct": num_correct,
        "accuracy": (float(num_correct) / float(rows_total)) if rows_total > 0 else 0.0,
        "num_predicted_answer_label": num_predicted_answer_label,
        "num_unparseable_prediction": num_unparseable_prediction,
        "num_unparseable_gold": num_unparseable_gold,
        "path": str(input_path),
    }


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input).expanduser().resolve()
    stats = _rewrite_in_place(input_path)
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
