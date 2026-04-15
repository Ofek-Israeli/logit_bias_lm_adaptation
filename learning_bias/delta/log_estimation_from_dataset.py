#!/usr/bin/env python3
"""Compute exact z/logz/delta vectors from a dataset JSONL.

This module reads rows with tokenized outputs (for example:
`learning_bias/7500_examples_derived.jsonl`), applies reward=correctness,
and computes:

  z(y)     = sum(exp(r) over occurrences of y) / count(y)
  logz(y)  = log(z_filled(y)), where unseen tokens are filled with min(z_seen)
  delta(y) = logz(y) - mean(logz)

It then writes a checkpoint-compatible `.pt` and `.safetensors` artifact via
`checkpoint_utils.save_checkpoint`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_checkpoint
from z_pipeline import materialize_z_raw

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate exact z/logz/delta from dataset JSONL using reward=correctness "
            "and save checkpoint-compatible artifact (tau-free z construction)."
        )
    )
    parser.add_argument(
        "--input-jsonl",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/7500_examples_derived.jsonl",
        help="Path to dataset JSONL.",
    )
    parser.add_argument(
        "--output-pt",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/log_estimation_from_dataset.pt",
        help="Output checkpoint path (.pt).",
    )
    parser.add_argument(
        "--tokenizer-name",
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Hugging Face tokenizer identifier used to determine vocab size.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=0,
        help=(
            "Optional explicit vocab size. If > 0, this is used directly and "
            "tokenizer loading is skipped."
        ),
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
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        required=True,
        help=(
            "Number of positions to sample per trajectory row (uniform without "
            "replacement). Must be > 0."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible per-row position sampling.",
    )
    return parser.parse_args()


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(value)


def _iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object at line {line_no} in {path}")
            yield line_no, obj


def _extract_output_token_ids(obj: dict[str, Any]) -> list[Any]:
    out_ids = obj.get("output_token_ids")
    if isinstance(out_ids, list):
        return out_ids

    # Fallback for non-derived schemas.
    prefix_ids = obj.get("prefix_token_ids", []) or []
    suffix_ids = obj.get("suffix_token_ids", []) or []
    sampled_id = obj.get("sampled_token_id", None)
    tokens: list[Any] = []
    if isinstance(prefix_ids, list):
        tokens.extend(prefix_ids)
    if sampled_id is not None:
        tokens.append(sampled_id)
    if isinstance(suffix_ids, list):
        tokens.extend(suffix_ids)
    return tokens


def _accumulate_stats(
    *,
    input_path: Path,
    vocab_size: int,
    max_rows: int = 0,
    num_sampled_positions: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if num_sampled_positions <= 0:
        raise ValueError("--num-sampled-positions must be > 0.")

    sum_z = np.zeros(vocab_size, dtype=np.float64)
    count_z = np.zeros(vocab_size, dtype=np.float64)
    rng = random.Random(seed)

    rows_seen = 0
    token_events = 0
    rows_with_no_valid_tokens = 0

    for line_no, obj in _iter_jsonl(input_path):
        if max_rows > 0 and rows_seen >= max_rows:
            break
        rows_seen += 1

        correctness = _coerce_bool(obj.get("correctness", False))
        reward = 1.0 if correctness else 0.0
        z_row = float(np.exp(reward))

        row_tokens = _extract_output_token_ids(obj)
        positions_to_take = min(num_sampled_positions, len(row_tokens))
        sampled_positions = (
            list(range(len(row_tokens)))
            if positions_to_take == len(row_tokens)
            else sorted(rng.sample(range(len(row_tokens)), positions_to_take))
        )

        valid_token_count = 0
        for pos in sampled_positions:
            tok = row_tokens[pos]
            try:
                tok_id = int(tok)
            except (TypeError, ValueError):
                continue
            if 0 <= tok_id < vocab_size:
                sum_z[tok_id] += z_row
                count_z[tok_id] += 1.0
                valid_token_count += 1

        token_events += valid_token_count
        if valid_token_count == 0:
            rows_with_no_valid_tokens += 1

        if rows_seen % 100000 == 0:
            log.info("Processed %d rows (line=%d)", rows_seen, line_no)

    metadata = {
        "source_examples_jsonl": str(input_path),
        "reward_definition": "correctness",
        "rows_seen": int(rows_seen),
        "token_events_total": int(token_events),
        "rows_with_no_valid_tokens": int(rows_with_no_valid_tokens),
        "vocab_size": int(vocab_size),
        "z_exp_formula": "exp_r",
        "pipeline_mode": "learn-deltas-from-dataset",
        "value_domain": "delta",
        "schema_version": "log_estimation_from_dataset_v1",
        "num_sampled_positions": int(num_sampled_positions),
        "sampling_mode": "uniform_without_replacement_unweighted",
        "sampling_seed": int(seed),
    }
    return sum_z, count_z, metadata


def _materialize_vectors(
    *,
    sum_z: np.ndarray,
    count_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    z_raw, observed_mask = materialize_z_raw(sum_z=sum_z, count_z=count_z)
    seen_count = int(observed_mask.sum())
    if seen_count == 0:
        raise ValueError("No observed tokens in dataset; cannot materialize z/logz.")

    min_z_seen = float(np.min(z_raw[observed_mask]))
    z_filled = z_raw.copy()
    z_filled[~observed_mask] = min_z_seen

    # z_filled is strictly positive because seen z values are means of exp(.).
    logz = np.log(z_filled)
    delta = logz - float(np.mean(logz))

    if not np.isfinite(z_raw).all():
        raise ValueError("z contains non-finite values.")
    if not np.isfinite(logz).all():
        raise ValueError("logz contains non-finite values.")
    if not np.isfinite(delta).all():
        raise ValueError("delta contains non-finite values.")

    extra = {
        "seen_tokens": seen_count,
        "unseen_tokens": int((~observed_mask).sum()),
        "unseen_token_mode": "min_seen_z_for_logz",
        "min_seen_z": min_z_seen,
        "centering_support": "all_tokens",
    }
    return z_raw.astype(np.float32), logz.astype(np.float32), delta.astype(np.float32), extra


def main() -> None:
    args = _parse_args()

    input_path = Path(args.input_jsonl).expanduser().resolve()
    output_path = Path(args.output_pt).expanduser().resolve()
    if output_path.exists() and output_path.is_dir():
        output_path = output_path / "log_estimation_from_dataset.pt"
        log.info("Resolved directory output target to %s", output_path)
    elif output_path.suffix != ".pt":
        output_path = output_path.with_suffix(".pt")
        log.info("Appended .pt suffix to output target: %s", output_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"--input-jsonl not found: {input_path}")

    if args.vocab_size > 0:
        vocab_size = int(args.vocab_size)
        vocab_source = "explicit_arg"
    else:
        tok = AutoTokenizer.from_pretrained(args.tokenizer_name, use_fast=True)
        vocab_size = int(tok.vocab_size)
        vocab_source = args.tokenizer_name
        if vocab_size <= 0:
            raise ValueError(f"Tokenizer returned invalid vocab_size={vocab_size}")

    log.info("Input JSONL: %s", input_path)
    log.info("Vocabulary source: %s (vocab_size=%d)", vocab_source, vocab_size)
    log.info(
        "Sampling config: num_sampled_positions=%d, seed=%d",
        int(args.num_sampled_positions),
        int(args.seed),
    )

    sum_z, count_z, metadata = _accumulate_stats(
        input_path=input_path,
        vocab_size=vocab_size,
        max_rows=int(args.max_rows),
        num_sampled_positions=int(args.num_sampled_positions),
        seed=int(args.seed),
    )
    z_vec, logz_vec, delta_vec, extra_meta = _materialize_vectors(sum_z=sum_z, count_z=count_z)
    metadata.update(extra_meta)
    metadata["vocab_source"] = vocab_source

    log.info(
        "Vector stats: z[min=%.6f max=%.6f], logz[min=%.6f max=%.6f], delta[mean=%.8f]",
        float(z_vec.min()),
        float(z_vec.max()),
        float(logz_vec.min()),
        float(logz_vec.max()),
        float(delta_vec.mean()),
    )

    save_checkpoint(
        output_path,
        step=int(args.step),
        delta=delta_vec.copy(),
        metadata=metadata,
        z_values=z_vec.copy(),
        logz_values=logz_vec.copy(),
    )
    log.info("Saved checkpoint to %s", output_path)
    log.info("Saved safetensors to %s", output_path.with_suffix('.safetensors'))


if __name__ == "__main__":
    main()
