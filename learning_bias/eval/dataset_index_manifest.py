#!/usr/bin/env python3
"""Build a deterministic 0-based index manifest for MATH dataset splits.

Usage:
    python dataset_index_manifest.py --task minerva_math --split test
    python dataset_index_manifest.py --task minerva_math --split test --subject algebra
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import jsonlines
from datasets import load_dataset

HENDRYCKS_MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def build_manifest(
    task: str = "minerva_math",
    split: str = "test",
    subject: str | None = None,
    output_dir: str | None = None,
) -> list[dict]:
    """Load MATH dataset (EleutherAI/hendrycks_math) and return a list of manifest records."""
    subjects = [subject] if subject else HENDRYCKS_MATH_SUBJECTS
    records: list[dict] = []
    global_idx = 0

    for subj in subjects:
        ds = load_dataset("EleutherAI/hendrycks_math", name=subj, split=split)
        for row in ds:
            problem_text = row.get("problem", "")
            records.append(
                {
                    "index": global_idx,
                    "task": task,
                    "split": split,
                    "subject": subj,
                    "level": row.get("level", ""),
                    "problem_hash": hashlib.sha256(
                        problem_text.encode("utf-8")
                    ).hexdigest()[:16],
                    "problem": problem_text,
                    "solution": row.get("solution", ""),
                }
            )
            global_idx += 1

    if output_dir:
        out_path = Path(output_dir) / task / split / "manifest.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonlines.open(str(out_path), mode="w") as writer:
            for r in records:
                writer.write(r)
        print(f"Wrote {len(records)} records to {out_path}")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dataset index manifest")
    parser.add_argument("--task", default="minerva_math")
    parser.add_argument("--split", default="test")
    parser.add_argument("--subject", default=None)
    parser.add_argument(
        "--output-dir",
        default=os.path.join(
            os.path.dirname(__file__), "outputs", "manifests"
        ),
    )
    args = parser.parse_args()
    build_manifest(args.task, args.split, args.subject, args.output_dir)


if __name__ == "__main__":
    main()
