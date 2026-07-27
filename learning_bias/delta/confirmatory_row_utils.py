"""Shared helpers for parsing confirmatory JSONL rows across closed-form targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

ROW_INDEX_KEY = "__row_index__"
ROW_PAYLOAD_KEY = "__row_payload__"
EPS = 1e-12


def input_jsonl_has_prompt_num_tokens(input_jsonl: str | Path) -> bool:
    """Return True if the first data row records ``prompt_num_tokens``.

    Confirmatory datasets written after the prompt-encoding fix record the prompt
    token count per row, which lets scoring passes assert their re-tokenization
    matches the generation-time prefix. Legacy datasets predate the field. Because
    every row in a dataset is produced by the same writer, the first non-empty row
    is a reliable indicator for the whole file.
    """
    path = Path(input_jsonl)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                return False
            return isinstance(obj, dict) and obj.get("prompt_num_tokens") is not None
    return False


def input_jsonl_has_exact_token_ids(input_jsonl: str | Path) -> bool:
    """Return True if the first data row records ``exact_token_ids``.

    Confirmatory datasets written after the vLLM-provenance fix record whether the
    stored token ids are the exact sampled tokens (transformers) or re-encoded from
    text (vLLM). The scoring passes use this to reject un-scoreable rollouts. Legacy
    datasets predate the field; the first non-empty row indicates the whole file.
    """
    path = Path(input_jsonl)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                return False
            return isinstance(obj, dict) and obj.get("exact_token_ids") is not None
    return False


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(value)


def _parse_reward(obj: dict[str, Any], row_index: int) -> float:
    has_correct = "correct" in obj
    has_correctness = "correctness" in obj
    if not has_correct and not has_correctness:
        raise ValueError(f"Missing correctness field at row_index={row_index}.")
    val_a = _coerce_bool(obj.get("correct", False))
    val_b = _coerce_bool(obj.get("correctness", False))
    if has_correct and has_correctness and val_a != val_b:
        raise ValueError(
            f"correct != correctness at row_index={row_index}: {obj.get('correct')} vs {obj.get('correctness')}"
        )
    return 1.0 if (val_a if has_correct else val_b) else 0.0


def _extract_gen_ids(obj: dict[str, Any], row_index: int, vocab_size: int | None = None) -> list[int]:
    gen = obj.get("generated_token_ids")
    out = obj.get("output_token_ids")
    if gen is None and out is None:
        raise ValueError(f"Missing generated_token_ids/output_token_ids at row_index={row_index}.")
    if gen is not None and out is not None and gen != out:
        raise ValueError(f"generated_token_ids != output_token_ids at row_index={row_index}.")

    src = gen if isinstance(gen, list) else out
    if not isinstance(src, list):
        raise ValueError(f"Token id field must be a list at row_index={row_index}.")

    ids: list[int] = []
    for tok in src:
        try:
            tok_id = int(tok)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-integer token id at row_index={row_index}: {tok!r}") from exc
        if tok_id < 0:
            raise ValueError(f"Token id must be non-negative at row_index={row_index}: {tok_id}")
        if vocab_size is not None and tok_id >= int(vocab_size):
            raise ValueError(
                f"Token id out of range at row_index={row_index}: {tok_id} not in [0, {int(vocab_size)})"
            )
        ids.append(tok_id)

    expected_len = obj.get("generated_num_tokens")
    if expected_len is not None:
        try:
            exp_len_int = int(expected_len)
        except (TypeError, ValueError):
            exp_len_int = -1
        if exp_len_int >= 0 and exp_len_int != len(ids):
            raise ValueError(
                f"generated_num_tokens mismatch at row_index={row_index}: expected {exp_len_int}, got {len(ids)}"
            )
    return ids


def _torch_dtype_from_name(dtype_name: str) -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name!r}")


def _normalize_variant(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _load_valid_problem_keys(split_yaml_path: str) -> set[tuple[str, str | None, int]]:
    from dataset_subset import parse_split_yaml

    splits = parse_split_yaml(split_yaml_path)
    if "valid" not in splits:
        raise ValueError(f"Split YAML must define a 'valid' subset: {split_yaml_path}")

    keys: set[tuple[str, str | None, int]] = set()
    for hf_split, variant, index in splits["valid"]:
        keys.add((str(hf_split).strip(), _normalize_variant(variant), int(index)))
    return keys


def _problem_key_from_row(
    *,
    obj: dict[str, Any],
    line_no: int,
    input_jsonl: Path,
) -> tuple[str, str | None, int]:
    hf_split = _normalize_variant(obj.get("hf_split"))
    if hf_split is None:
        raise ValueError(f"Missing hf_split at line {line_no} in {input_jsonl}")

    if "problem_index" not in obj:
        raise ValueError(f"Missing problem_index at line {line_no} in {input_jsonl}")
    try:
        problem_index = int(obj["problem_index"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid problem_index at line {line_no} in {input_jsonl}: {obj['problem_index']!r}") from exc

    benchmark = str(obj.get("benchmark", "")).strip().lower()
    variant = _normalize_variant(obj.get("gpqa_variant")) or _normalize_variant(obj.get("aime_variant"))
    if variant is None and benchmark in {"gpqa", "aime"}:
        variant = _normalize_variant(obj.get("subject"))
        if variant is None:
            raise ValueError(
                f"Missing subject/gpqa_variant/aime_variant for benchmark={benchmark!r} "
                f"at line {line_no} in {input_jsonl}"
            )

    return hf_split, variant, problem_index
