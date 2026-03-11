"""Index parsing and subset selection for hendrycks_math manifests."""

from __future__ import annotations

from pathlib import Path

import jsonlines
import pandas as pd
from datasets import load_dataset


def parse_index_string(s: str) -> list[int]:
    """Parse a comma-separated string of 0-based indices.

    Validates: non-negative, no duplicates, no malformed tokens.
    """
    if not s or not s.strip():
        raise ValueError("Index string is empty.")

    indices: list[int] = []
    seen: set[int] = set()
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except ValueError:
            raise ValueError(f"Malformed index token: {token!r}")
        if idx < 0:
            raise ValueError(f"Negative index not allowed: {idx}")
        if idx in seen:
            raise ValueError(f"Duplicate index: {idx}")
        seen.add(idx)
        indices.append(idx)

    if not indices:
        raise ValueError("No valid indices found in string.")
    return indices


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Load a JSONL manifest into a DataFrame."""
    records = []
    with jsonlines.open(str(manifest_path)) as reader:
        for obj in reader:
            records.append(obj)
    return pd.DataFrame(records)


def load_subset(
    manifest_path: str | Path, indices: list[int]
) -> pd.DataFrame:
    """Select rows from a manifest by 0-based indices."""
    df = load_manifest(manifest_path)
    max_idx = len(df) - 1
    for idx in indices:
        if idx > max_idx:
            raise ValueError(
                f"Index {idx} out of range [0, {max_idx}] "
                f"(manifest has {len(df)} records)."
            )
    return df.loc[df["index"].isin(indices)].reset_index(drop=True)


HENDRYCKS_MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def load_problems(
    task: str = "hendrycks_math",
    split: str = "test",
    indices: list[int] | None = None,
) -> list[dict]:
    """Load hendrycks_math problems, optionally filtered to specific indices.

    Returns a list of dicts with keys: index, problem, solution, subject, level.
    """
    all_problems: list[dict] = []
    global_idx = 0
    for subj in HENDRYCKS_MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", name=subj, split=split)
        for row in ds:
            all_problems.append(
                {
                    "index": global_idx,
                    "problem": row["problem"],
                    "solution": row["solution"],
                    "subject": subj,
                    "level": row.get("level", ""),
                }
            )
            global_idx += 1

    if indices is not None:
        max_idx = len(all_problems) - 1
        for idx in indices:
            if idx > max_idx:
                raise ValueError(
                    f"Index {idx} out of range [0, {max_idx}] "
                    f"(dataset has {len(all_problems)} problems)."
                )
        all_problems = [all_problems[i] for i in indices]

    return all_problems
