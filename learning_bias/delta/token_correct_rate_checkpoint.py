#!/usr/bin/env python3
"""Build a token-level correctness-rate checkpoint from examples JSONL.

For each token id, this computes:

    rate[token] = correct_count[token] / total_count[token]

where token occurrences are counted frequency-weighted over:
    prefix_token_ids + sampled_token_id + suffix_token_ids

Unseen tokens (total_count == 0) are assigned min(rate[seen_tokens]).
The output checkpoint stores identical vectors for delta/z/logz.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-token correct-occurrence rate from examples JSONL and "
            "write a checkpoint with delta=z=logz."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/7500_examples.jsonl",
        help="Path to examples JSONL.",
    )
    parser.add_argument(
        "--output-pt",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/token_correct_rate_checkpoint.pt",
        help="Output checkpoint path (.pt).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=128000,
        help="Vocabulary size for output vectors.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Checkpoint step field value.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional row cap for smoke tests (0 = all rows).",
    )
    return parser.parse_args()


def _iter_examples(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                yield line_no, json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}") from exc


def _append_token_counts(tokens: list[Any], vocab_size: int, counter: np.ndarray) -> int:
    added = 0
    for tok in tokens:
        try:
            tok_id = int(tok)
        except (TypeError, ValueError):
            continue
        if 0 <= tok_id < vocab_size:
            counter[tok_id] += 1.0
            added += 1
    return added


def _compute_rate_vector(
    input_path: Path,
    vocab_size: int,
    max_rows: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    total_count = np.zeros(vocab_size, dtype=np.float64)
    correct_count = np.zeros(vocab_size, dtype=np.float64)

    rows_seen = 0
    token_events_total = 0
    token_events_correct = 0

    for line_no, obj in _iter_examples(input_path):
        rows_seen += 1
        if max_rows > 0 and rows_seen > max_rows:
            break

        corrected_raw = obj.get("corrected")
        if corrected_raw is None and "correctness" in obj:
            corrected_raw = obj.get("correctness")
        is_correct = _coerce_bool(corrected_raw)

        prefix_ids = obj.get("prefix_token_ids", []) or []
        suffix_ids = obj.get("suffix_token_ids", []) or []
        sampled_id = obj.get("sampled_token_id", None)

        row_tokens: list[Any] = []
        row_tokens.extend(prefix_ids)
        if sampled_id is not None:
            row_tokens.append(sampled_id)
        row_tokens.extend(suffix_ids)

        added_total = _append_token_counts(row_tokens, vocab_size, total_count)
        token_events_total += added_total

        if is_correct:
            added_correct = _append_token_counts(row_tokens, vocab_size, correct_count)
            token_events_correct += added_correct

        if rows_seen % 100000 == 0:
            log.info("Processed %d rows (line=%d)", rows_seen, line_no)

    seen_mask = total_count > 0
    seen_tokens = int(seen_mask.sum())
    if seen_tokens == 0:
        raise ValueError(
            "No valid token occurrences found in input; cannot compute min seen rate."
        )

    rate = np.zeros(vocab_size, dtype=np.float32)
    rate[seen_mask] = (correct_count[seen_mask] / total_count[seen_mask]).astype(np.float32)
    min_seen_rate = float(rate[seen_mask].min())
    unseen_mask = ~seen_mask
    rate[unseen_mask] = min_seen_rate

    if not np.isfinite(rate).all():
        raise ValueError("Rate vector contains non-finite values.")

    metadata = {
        "source_examples_jsonl": str(input_path),
        "aggregation_mode": "prefix+sampled+suffix",
        "rate_definition": "correct_count(token)/total_count(token)",
        "counting_mode": "frequency_weighted_occurrences",
        "unseen_token_mode": "min_seen_rate",
        "min_seen_rate": min_seen_rate,
        "vocab_size": int(vocab_size),
        "rows_seen": int(rows_seen if max_rows <= 0 else min(rows_seen, max_rows)),
        "token_events_total": int(token_events_total),
        "token_events_correct": int(token_events_correct),
        "seen_tokens": int(seen_tokens),
        "unseen_tokens": int(unseen_mask.sum()),
        "value_domain": "delta",
        "schema_version": "token_correct_rate_v1",
    }
    return rate, metadata


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input_jsonl).expanduser().resolve()
    output_path = Path(args.output_pt).expanduser().resolve()

    if args.vocab_size <= 0:
        raise ValueError(f"--vocab-size must be > 0 (got {args.vocab_size})")
    if not input_path.is_file():
        raise FileNotFoundError(f"--input-jsonl not found: {input_path}")

    log.info("Reading examples from %s", input_path)
    rate, metadata = _compute_rate_vector(
        input_path=input_path,
        vocab_size=args.vocab_size,
        max_rows=args.max_rows,
    )

    log.info(
        "Computed rate vector: shape=%s, min=%.6f, max=%.6f, mean=%.6f",
        tuple(rate.shape),
        float(rate.min()),
        float(rate.max()),
        float(rate.mean()),
    )

    # Use separate arrays so safetensors does not reject shared backing storage.
    delta_vec = rate.copy()
    z_vec = rate.copy()
    logz_vec = rate.copy()

    save_checkpoint(
        output_path,
        step=int(args.step),
        delta=delta_vec,
        metadata=metadata,
        z_values=z_vec,
        logz_values=logz_vec,
    )
    log.info("Saved checkpoint to %s", output_path)
    log.info("Saved safetensors to %s", output_path.with_suffix(".safetensors"))


if __name__ == "__main__":
    main()

