#!/usr/bin/env python3
"""Compute exact z/logz/delta vectors from JSONL rows or count CSV.

This module supports two input modes:

1) JSONL rows with tokenized outputs (for example:
   `learning_bias/7500_examples_derived.jsonl`) and correctness labels.
2) Pre-aggregated token-level CSV with columns:
   `token_id,n_correct,n_incorrect`.

It computes:

  z(y)     = sum(exp(r/tau) over occurrences of y) / count(y)
  logz(y)  = log(z_filled(y)), where unseen tokens are filled with min(z_seen)
  delta(y) = logz(y) - mean(logz)

It then writes a checkpoint-compatible `.pt` and `.safetensors` artifact via
`checkpoint_utils.save_checkpoint`.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from z_pipeline import materialize_z_raw

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate exact z/logz/delta from JSONL or pre-aggregated CSV "
            "using reward=correctness."
        )
    )
    parser.add_argument(
        "--input",
        default=None,
        help=(
            "Path to input data. Format is auto-detected as JSONL or CSV. "
            "CSV must have header: token_id,n_correct,n_incorrect."
        ),
    )
    parser.add_argument(
        "--input-jsonl",
        default=None,
        help=(
            "Legacy explicit JSONL path. Prefer --input for auto-detection."
        ),
    )
    parser.add_argument(
        "--input-csv",
        default=None,
        help=(
            "Legacy explicit CSV path. Prefer --input for auto-detection."
        ),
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
        default=0,
        help=(
            "Number of positions to sample per trajectory row (uniform without "
            "replacement). Must be > 0 in --input-jsonl mode. Ignored in --input-csv mode."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible per-row position sampling.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        required=True,
        help=(
            "Temperature tau used in z construction: z contribution is exp(reward/tau). "
            "Must be > 0."
        ),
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


def _detect_input_mode(input_path: Path) -> str:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in {".jsonl", ".json"}:
        return "jsonl"

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip().lstrip("\ufeff")
            if not raw:
                continue
            if raw.startswith("{"):
                return "jsonl"
            if raw == "token_id,n_correct,n_incorrect":
                return "csv"
            break

    raise ValueError(
        f"Could not auto-detect input format for {input_path}. "
        "Use extension .jsonl/.json or .csv, or ensure first non-empty line is "
        "JSON object or CSV header token_id,n_correct,n_incorrect."
    )


def _load_counts_from_csv(
    *,
    input_path: Path,
    vocab_size: int,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if tau <= 0:
        raise ValueError(f"--tau must be > 0, got {tau}.")

    n_correct = np.zeros(vocab_size, dtype=np.int64)
    n_incorrect = np.zeros(vocab_size, dtype=np.int64)
    seen_tokens = set()

    expected_header = ["token_id", "n_correct", "n_incorrect"]
    with input_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_header:
            raise ValueError(
                f"Invalid CSV header in {input_path}. "
                f"Expected {expected_header}, got {reader.fieldnames}."
            )

        for line_no, row in enumerate(reader, start=2):
            if row is None:
                continue
            try:
                token_id = int(row["token_id"])
                n_corr = int(row["n_correct"])
                n_incorr = int(row["n_incorrect"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid CSV row at line {line_no} in {input_path}: {row}"
                ) from exc

            if token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    f"token_id out of range at line {line_no}: {token_id} "
                    f"(vocab_size={vocab_size})."
                )
            if n_corr < 0 or n_incorr < 0:
                raise ValueError(
                    f"Counts must be non-negative at line {line_no}: "
                    f"n_correct={n_corr}, n_incorrect={n_incorr}."
                )
            if token_id in seen_tokens:
                raise ValueError(
                    f"Duplicate token_id at line {line_no}: {token_id}. "
                    "Each token_id must appear at most once."
                )
            seen_tokens.add(token_id)
            n_correct[token_id] = n_corr
            n_incorrect[token_id] = n_incorr

    count_z = (n_correct + n_incorrect).astype(np.float64)
    z_vec = np.ones(vocab_size, dtype=np.float64)
    observed_mask = count_z > 0
    exp_one_over_tau = float(np.exp(1.0 / tau))
    z_vec[observed_mask] = (
        (n_correct[observed_mask].astype(np.float64) / count_z[observed_mask])
        * (exp_one_over_tau - 1.0)
        + 1.0
    )
    sum_z = count_z * z_vec

    metadata = {
        "source_counts_csv": str(input_path),
        "reward_definition": "correctness",
        "rows_seen": int(len(seen_tokens)),
        "token_events_total": int(count_z.sum()),
        "token_events_correct": int(n_correct.sum()),
        "token_events_incorrect": int(n_incorrect.sum()),
        "rows_with_no_valid_tokens": 0,
        "vocab_size": int(vocab_size),
        "z_exp_formula": "n_correct/(n_correct+n_incorrect)*(exp(1/tau)-1)+1",
        "tau": float(tau),
        "pipeline_mode": "learn-deltas-from-dataset",
        "value_domain": "delta",
        "schema_version": "log_estimation_from_dataset_v2",
        "count_source": "preaggregated_token_counts_csv",
    }
    return sum_z, count_z, n_correct, n_incorrect, metadata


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
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if num_sampled_positions <= 0:
        raise ValueError("--num-sampled-positions must be > 0.")
    if tau <= 0:
        raise ValueError(f"--tau must be > 0, got {tau}.")

    sum_z = np.zeros(vocab_size, dtype=np.float64)
    count_z = np.zeros(vocab_size, dtype=np.float64)
    n_correct = np.zeros(vocab_size, dtype=np.int64)
    n_incorrect = np.zeros(vocab_size, dtype=np.int64)
    rng = random.Random(seed)

    rows_seen = 0
    token_events = 0
    token_events_correct = 0
    token_events_incorrect = 0
    rows_with_no_valid_tokens = 0

    for line_no, obj in _iter_jsonl(input_path):
        if max_rows > 0 and rows_seen >= max_rows:
            break
        rows_seen += 1

        correctness = _coerce_bool(obj.get("correctness", False))
        reward = 1.0 if correctness else 0.0
        z_row = float(np.exp(reward / tau))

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
                if correctness:
                    n_correct[tok_id] += 1
                    token_events_correct += 1
                else:
                    n_incorrect[tok_id] += 1
                    token_events_incorrect += 1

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
        "token_events_correct": int(token_events_correct),
        "token_events_incorrect": int(token_events_incorrect),
        "rows_with_no_valid_tokens": int(rows_with_no_valid_tokens),
        "vocab_size": int(vocab_size),
        "z_exp_formula": "exp_r_over_tau",
        "tau": float(tau),
        "pipeline_mode": "learn-deltas-from-dataset",
        "value_domain": "delta",
        "schema_version": "log_estimation_from_dataset_v1",
        "num_sampled_positions": int(num_sampled_positions),
        "sampling_mode": "uniform_without_replacement_unweighted",
        "sampling_seed": int(seed),
    }
    return sum_z, count_z, n_correct, n_incorrect, metadata


def _write_correct_incorrect_csv(path: Path, n_correct: np.ndarray, n_incorrect: np.ndarray) -> None:
    """Write per-token correct/incorrect counts to CSV."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["token_id", "n_correct", "n_incorrect"])
        for tok_id in range(int(n_correct.shape[0])):
            writer.writerow([tok_id, int(n_correct[tok_id]), int(n_incorrect[tok_id])])


def _write_correct_incorrect_scatter_png(path: Path, n_correct: np.ndarray, n_incorrect: np.ndarray) -> None:
    """Write scatter plot PNG with x=n_incorrect and y=n_correct."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.scatter(
        n_incorrect.astype(np.float64),
        n_correct.astype(np.float64),
        s=4,
        alpha=0.25,
        linewidths=0.0,
        rasterized=True,
    )
    ax.set_xlabel("n_incorrect(y)")
    ax.set_ylabel("n_correct(y)")
    ax.set_title("Per-token Correct/Incorrect Sample Counts")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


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
    if float(args.tau) <= 0:
        raise ValueError(f"--tau must be > 0, got {args.tau}.")

    output_path = Path(args.output_pt).expanduser().resolve()
    if output_path.exists() and output_path.is_dir():
        output_path = output_path / "log_estimation_from_dataset.pt"
        log.info("Resolved directory output target to %s", output_path)
    elif output_path.suffix != ".pt":
        output_path = output_path.with_suffix(".pt")
        log.info("Appended .pt suffix to output target: %s", output_path)

    has_input = bool(args.input)
    has_jsonl = bool(args.input_jsonl)
    has_csv = bool(args.input_csv)
    provided_sources = int(has_input) + int(has_jsonl) + int(has_csv)
    if provided_sources != 1:
        raise ValueError(
            "Provide exactly one input source: --input (preferred), "
            "--input-jsonl, or --input-csv."
        )

    input_source_value = args.input if has_input else (args.input_jsonl if has_jsonl else args.input_csv)
    input_path = Path(input_source_value).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if has_jsonl:
        input_mode = "jsonl"
        input_flag = "--input-jsonl"
    elif has_csv:
        input_mode = "csv"
        input_flag = "--input-csv"
    else:
        input_mode = _detect_input_mode(input_path)
        input_flag = f"--input(auto:{input_mode})"

    if args.vocab_size > 0:
        vocab_size = int(args.vocab_size)
        vocab_source = "explicit_arg"
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer_name, use_fast=True)
        vocab_size = int(tok.vocab_size)
        vocab_source = args.tokenizer_name
        if vocab_size <= 0:
            raise ValueError(f"Tokenizer returned invalid vocab_size={vocab_size}")

    log.info("Input source (%s): %s", input_flag, input_path)
    log.info("Vocabulary source: %s (vocab_size=%d)", vocab_source, vocab_size)
    if input_mode == "jsonl":
        log.info(
            "Sampling config: num_sampled_positions=%d, seed=%d",
            int(args.num_sampled_positions),
            int(args.seed),
        )
        sum_z, count_z, n_correct, n_incorrect, metadata = _accumulate_stats(
            input_path=input_path,
            vocab_size=vocab_size,
            max_rows=int(args.max_rows),
            num_sampled_positions=int(args.num_sampled_positions),
            seed=int(args.seed),
            tau=float(args.tau),
        )
    else:
        sum_z, count_z, n_correct, n_incorrect, metadata = _load_counts_from_csv(
            input_path=input_path,
            vocab_size=vocab_size,
            tau=float(args.tau),
        )

    # Count consistency checks for the per-token tuple vector.
    total_ci_events = int((n_correct + n_incorrect).sum())
    if total_ci_events != int(metadata["token_events_total"]):
        raise ValueError(
            "Correct/incorrect count totals do not match token event total: "
            f"{total_ci_events} != {metadata['token_events_total']}"
        )

    z_vec, logz_vec, delta_vec, extra_meta = _materialize_vectors(sum_z=sum_z, count_z=count_z)
    metadata.update(extra_meta)
    metadata["vocab_source"] = vocab_source
    metadata["correct_incorrect_counts_shape"] = [int(vocab_size), 2]
    metadata["correct_incorrect_counts_dtype"] = "int64"

    counts_ci = np.stack([n_correct, n_incorrect], axis=1).astype(np.int64)

    output_stem = output_path.with_suffix("")
    scatter_csv_path = output_stem.with_name(output_stem.name + "_correct_incorrect_scatter.csv")
    scatter_png_path = output_stem.with_name(output_stem.name + "_correct_incorrect_scatter.png")
    _write_correct_incorrect_csv(scatter_csv_path, n_correct=n_correct, n_incorrect=n_incorrect)
    _write_correct_incorrect_scatter_png(scatter_png_path, n_correct=n_correct, n_incorrect=n_incorrect)
    metadata["correct_incorrect_scatter_csv"] = str(scatter_csv_path)
    metadata["correct_incorrect_scatter_png"] = str(scatter_png_path)

    log.info(
        "Vector stats: z[min=%.6f max=%.6f], logz[min=%.6f max=%.6f], delta[mean=%.8f]",
        float(z_vec.min()),
        float(z_vec.max()),
        float(logz_vec.min()),
        float(logz_vec.max()),
        float(delta_vec.mean()),
    )

    from checkpoint_utils import save_checkpoint

    save_checkpoint(
        output_path,
        step=int(args.step),
        delta=delta_vec.copy(),
        metadata=metadata,
        z_values=z_vec.copy(),
        logz_values=logz_vec.copy(),
        correct_incorrect_counts=counts_ci.copy(),
    )
    log.info("Saved checkpoint to %s", output_path)
    log.info("Saved safetensors to %s", output_path.with_suffix('.safetensors'))


if __name__ == "__main__":
    main()
