#!/usr/bin/env python3
r"""Compute per-row effective IPS sample counts from confirmatory JSONL.

For each retained row n:
  |S_n| = min(P, len(generated_token_ids_n))

Rows mapped to YAML valid split are always excluded.
Output is a JSON file containing p_n (retained-row order) and p_total.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    _extract_gen_ids,
    _load_valid_problem_keys,
    _problem_key_from_row,
)
from config_loader import (  # noqa: E402
    get_designation,
    get_int,
    get_str,
    load_config,
    require_split_yaml_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "calculate_sample_counts"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute per-row sample counts from confirmatory JSONL.")
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument("--split-yaml-path", default=None, help="Split YAML path used to exclude the valid subset.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Sampled positions cap P in |S_n|=min(P, len_n).",
    )
    parser.add_argument("--output-json", default=None, help="Output JSON path.")
    return parser.parse_args()


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "SAMPLE_COUNTS_INPUT_JSONL_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "SAMPLE_COUNTS_SPLIT_YAML_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "SAMPLE_COUNTS_NUM_SAMPLED_POSITIONS", 0)
    )
    output_json = args.output_json or get_str(cfg, "SAMPLE_COUNTS_OUTPUT_JSON_PATH", "")

    if not input_jsonl:
        raise ValueError(
            "Missing input JSONL path (use --input-jsonl or SAMPLE_COUNTS_INPUT_JSONL_PATH in config)."
        )
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if sampled_positions <= 0:
        raise ValueError(
            "SAMPLE_COUNTS_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0."
        )
    if not output_json:
        raise ValueError(
            "Missing output JSON path (use --output-json or SAMPLE_COUNTS_OUTPUT_JSON_PATH in config)."
        )

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "num_sampled_positions": int(sampled_positions),
        "output_json": str(Path(output_json).expanduser().resolve()),
    }


def _compute_sample_counts(
    *,
    input_jsonl: Path,
    valid_problem_keys: set[tuple[str, str | None, int]],
    sampled_positions: int,
) -> tuple[list[int], dict[str, int]]:
    rows_seen_before_filter = 0
    rows_seen_after_filter = 0
    rows_filtered_by_valid_split = 0
    sample_counts: list[int] = []

    with input_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {input_jsonl}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at line {line_no} in {input_jsonl}")

            rows_seen_before_filter += 1
            problem_key = _problem_key_from_row(obj=obj, line_no=line_no, input_jsonl=input_jsonl)
            if problem_key in valid_problem_keys:
                rows_filtered_by_valid_split += 1
                continue

            compact_row_index = rows_seen_after_filter
            gen_ids = _extract_gen_ids(obj, row_index=compact_row_index)
            sample_counts.append(min(int(sampled_positions), len(gen_ids)))
            rows_seen_after_filter += 1

    return sample_counts, {
        "rows_seen_before_filter": int(rows_seen_before_filter),
        "rows_seen_after_filter": int(rows_seen_after_filter),
        "rows_filtered_by_valid_split": int(rows_filtered_by_valid_split),
    }


def main() -> None:
    started = time.time()
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}

    resolved = _resolve_run_args(args, cfg)
    input_jsonl = Path(resolved["input_jsonl"])
    output_json = Path(resolved["output_json"])
    split_yaml_path = str(resolved["split_yaml_path"])
    sampled_positions = int(resolved["num_sampled_positions"])

    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {input_jsonl}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    valid_problem_keys = _load_valid_problem_keys(split_yaml_path)
    log.info(
        "Mandatory valid exclusion active: split_yaml=%s valid_problem_keys=%d",
        split_yaml_path,
        len(valid_problem_keys),
    )

    sample_counts, stats = _compute_sample_counts(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        sampled_positions=sampled_positions,
    )
    p_total = int(sum(sample_counts))

    # Write summary fields first so p_total/runtime are visible at the top of the JSON file.
    # The large per-row p_n array is emitted last.
    payload = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl_path": str(input_jsonl),
        "split_yaml_path": split_yaml_path,
        "output_json_path": str(output_json),
        "num_sampled_positions_p": int(sampled_positions),
        "num_rows_matrix_n": int(len(sample_counts)),
        "rows_seen_before_filter": int(stats["rows_seen_before_filter"]),
        "rows_seen_after_filter": int(stats["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(stats["rows_filtered_by_valid_split"]),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "p_total": int(p_total),
        "runtime_sec": float(time.time() - started),
        "p_n": [int(x) for x in sample_counts],
    }
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    log.info("Saved sample-counts JSON to %s", output_json)
    log.info("N=%d, P=%d, P_total=%d", len(sample_counts), sampled_positions, p_total)
    print(f"output_json: {output_json}")
    print(f"p_total: {p_total}")


if __name__ == "__main__":
    main()
