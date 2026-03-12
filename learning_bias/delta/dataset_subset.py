"""Index parsing and subset selection for MATH dataset manifests."""

from __future__ import annotations

import logging
from pathlib import Path

import jsonlines
import pandas as pd
import yaml
from datasets import load_dataset

log = logging.getLogger(__name__)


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

# Map dataset subject name to lm_eval minerva_math task name
SUBJECT_TO_LMEVAL_TASK = {
    "algebra": "minerva_math_algebra",
    "counting_and_probability": "minerva_math_counting_and_prob",
    "geometry": "minerva_math_geometry",
    "intermediate_algebra": "minerva_math_intermediate_algebra",
    "number_theory": "minerva_math_num_theory",
    "prealgebra": "minerva_math_prealgebra",
    "precalculus": "minerva_math_precalc",
}


def build_lmeval_samples(
    global_indices: list[int],
    split: str = "test",
) -> dict[str, list[int]]:
    """Map global indices (our convention) to lm_eval samples dict.

    Returns dict like {"minerva_math_algebra": [0, 3], "minerva_math_geometry": [1], ...}
    for use with lm_eval simple_evaluate(samples=...).
    """
    per_task: dict[str, list[int]] = {}
    global_idx = 0
    global_indices_set = set(global_indices)

    for subj in HENDRYCKS_MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", name=subj, split=split)
        task_name = SUBJECT_TO_LMEVAL_TASK[subj]
        local_indices: list[int] = []
        for local_idx, _ in enumerate(ds):
            if global_idx in global_indices_set:
                local_indices.append(local_idx)
            global_idx += 1
        if local_indices:
            per_task[task_name] = local_indices

    return per_task


def load_problems(
    task: str = "minerva_math",
    split: str = "test",
    indices: list[int] | None = None,
) -> list[dict]:
    """Load MATH problems (EleutherAI/hendrycks_math), optionally filtered to specific indices.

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


# ---------------------------------------------------------------------------
# YAML-based split definitions
# ---------------------------------------------------------------------------


def _parse_entry(entry: str) -> list[tuple[str, int]]:
    """Parse a single YAML entry like 'test:0-2499' or 'train:42'.

    Returns list of (hf_split, global_index) tuples.
    """
    if ":" not in entry:
        raise ValueError(f"Split entry must contain ':', got: {entry!r}")
    hf_split, spec = entry.split(":", 1)
    hf_split = hf_split.strip()
    spec = spec.strip()
    if not hf_split:
        raise ValueError(f"Empty HF split name in entry: {entry!r}")

    if "-" in spec:
        parts = spec.split("-", 1)
        start, end = int(parts[0].strip()), int(parts[1].strip())
        if start < 0 or end < start:
            raise ValueError(f"Invalid range {start}-{end} in entry: {entry!r}")
        return [(hf_split, i) for i in range(start, end + 1)]
    else:
        idx = int(spec)
        if idx < 0:
            raise ValueError(f"Negative index in entry: {entry!r}")
        return [(hf_split, idx)]


def parse_split_yaml(path: str | Path) -> dict[str, list[tuple[str, int]]]:
    """Parse a YAML file defining train/valid/test subsets.

    Expected format::

        train:
          - train:0-7499
        valid:
          - test:0-2499
        test:
          - test:2500-4999

    Returns ``{"train": [("train", 0), ...], "valid": [...], "test": [...]}``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split YAML not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level dict in {path}, got {type(raw).__name__}")

    result: dict[str, list[tuple[str, int]]] = {}
    for subset_name, entries in raw.items():
        if entries is None:
            result[subset_name] = []
            continue
        if not isinstance(entries, list):
            raise ValueError(
                f"Expected list for subset '{subset_name}' in {path}, "
                f"got {type(entries).__name__}"
            )
        pairs: list[tuple[str, int]] = []
        for entry in entries:
            pairs.extend(_parse_entry(str(entry)))
        result[subset_name] = pairs

    return result


def load_problems_from_yaml(
    yaml_path: str | Path,
    subset: str,
) -> list[dict]:
    """Load MATH problems for a named subset defined in a split YAML file.

    Each problem dict has keys: index, problem, solution, subject, level, hf_split.
    The ``index`` field is the global index within the HF split.
    """
    splits = parse_split_yaml(yaml_path)
    if subset not in splits:
        raise ValueError(
            f"Subset '{subset}' not found in {yaml_path}. "
            f"Available: {list(splits.keys())}"
        )

    entries = splits[subset]
    if not entries:
        return []

    needed_splits: dict[str, set[int]] = {}
    for hf_split, idx in entries:
        needed_splits.setdefault(hf_split, set()).add(idx)

    # Load each required HF split once and build a lookup
    split_data: dict[str, list[dict]] = {}
    for hf_split in needed_splits:
        if hf_split not in split_data:
            split_data[hf_split] = _load_all_problems_for_split(hf_split)

    problems: list[dict] = []
    for hf_split, idx in entries:
        all_probs = split_data[hf_split]
        if idx >= len(all_probs):
            raise ValueError(
                f"Index {idx} out of range for HF split '{hf_split}' "
                f"(has {len(all_probs)} problems)."
            )
        prob = all_probs[idx].copy()
        prob["hf_split"] = hf_split
        problems.append(prob)

    log.info(f"Loaded {len(problems)} problems for subset '{subset}' from {yaml_path}")
    return problems


def _load_all_problems_for_split(hf_split: str) -> list[dict]:
    """Load all MATH problems for a single HF split, in global-index order."""
    all_problems: list[dict] = []
    global_idx = 0
    for subj in HENDRYCKS_MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", name=subj, split=hf_split)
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
    return all_problems
