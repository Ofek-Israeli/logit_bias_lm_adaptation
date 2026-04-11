"""Counterfactual dataset artifact schema and IO helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import jsonlines
import numpy as np

from z_pipeline import reward_to_z

SCHEMA_VERSION = "logz-counterfactual-v1"


@dataclass
class CounterfactualExample:
    prompt_text: str
    prompt_token_ids: list[int]
    prefix_text: str
    prefix_token_ids: list[int]
    sampled_token_text: str
    sampled_token_id: int
    suffix_text: str
    suffix_token_ids: list[int]
    corrected: bool
    length: int
    reward: float
    reward_correctness_component: float | None = None
    reward_length_component: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Compatibility field for historical readers.
        d["correctness"] = bool(self.corrected)
        return d


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_examples_jsonl(path: str | Path, rows: Iterable[CounterfactualExample]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with jsonlines.open(str(p), mode="w") as w:
        for row in rows:
            w.write(row.to_dict())
            count += 1
    return count


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(value)


def read_examples_jsonl(path: str | Path) -> list[CounterfactualExample]:
    p = Path(path)
    out: list[CounterfactualExample] = []
    with jsonlines.open(str(p)) as r:
        for obj in r:
            corrected = obj.get("corrected")
            if corrected is None and "correctness" in obj:
                corrected = obj["correctness"]
            out.append(
                CounterfactualExample(
                    prompt_text=str(obj.get("prompt_text", "")),
                    prompt_token_ids=[int(x) for x in obj.get("prompt_token_ids", [])],
                    prefix_text=str(obj.get("prefix_text", "")),
                    prefix_token_ids=[int(x) for x in obj.get("prefix_token_ids", [])],
                    sampled_token_text=str(obj.get("sampled_token_text", "")),
                    sampled_token_id=int(obj.get("sampled_token_id", -1)),
                    suffix_text=str(obj.get("suffix_text", "")),
                    suffix_token_ids=[int(x) for x in obj.get("suffix_token_ids", [])],
                    corrected=_coerce_bool(corrected),
                    length=int(obj.get("length", 0)),
                    reward=float(obj.get("reward", 0.0)),
                    reward_correctness_component=(
                        None
                        if obj.get("reward_correctness_component") is None
                        else float(obj["reward_correctness_component"])
                    ),
                    reward_length_component=(
                        None
                        if obj.get("reward_length_component") is None
                        else float(obj["reward_length_component"])
                    ),
                )
            )
    return out


def write_dataset_metadata(
    directory: str | Path,
    *,
    metadata: dict[str, Any],
    examples_filename: str = "examples.jsonl",
) -> None:
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples_path = out_dir / examples_filename
    meta = dict(metadata)
    meta["schema_version"] = SCHEMA_VERSION
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "files": [],
    }
    if examples_path.exists():
        manifest["files"].append(
            {
                "name": examples_filename,
                "sha256": _sha256(examples_path),
                "size_bytes": examples_path.stat().st_size,
            }
        )
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def accumulate_raw_stats_from_examples(
    examples: Iterable[CounterfactualExample],
    *,
    vocab_size: int,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate S(y), C(y), and visited mask from persisted dataset examples."""
    sum_z = np.zeros(vocab_size, dtype=np.float64)
    count_z = np.zeros(vocab_size, dtype=np.float64)
    sum_r = np.zeros(vocab_size, dtype=np.float64)
    visited = np.zeros(vocab_size, dtype=np.bool_)
    for ex in examples:
        tok = int(ex.sampled_token_id)
        if tok < 0 or tok >= vocab_size:
            continue
        visited[tok] = True
        reward_val = float(ex.reward)
        sum_z[tok] += float(reward_to_z(np.array([reward_val], dtype=np.float64), tau=tau)[0])
        sum_r[tok] += reward_val
        count_z[tok] += 1.0
    return sum_z, count_z, sum_r, visited

