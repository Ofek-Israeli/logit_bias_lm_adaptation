#!/usr/bin/env python3
r"""Compute per-row vector from confirmatory JSONL.

For each retained row i, configurable mode:
  - length_gap:
      out[i] = T - len(generated_token_ids_i)
  - tcorr_plus_lambda_length_gap:
      out[i] = Tcorr_i + lambda * (T - len(generated_token_ids_i))
    where Tcorr_i is parsed from confirmatory row correctness (0/1).
  - t_over_length:
      out[i] = T / len(generated_token_ids_i)
  - exp_corr:
      out[i] = exp(Tcorr_i)
  - corr_binary:
      out[i] = Tcorr_i

Rows mapped to the YAML valid split are always excluded.
Output is a float32 vector with shape [N], where N is the number of retained
rows after filtering.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    _extract_gen_ids,
    _load_valid_problem_keys,
    _parse_reward,
    _problem_key_from_row,
)
from config_loader import (  # noqa: E402
    get_designation,
    get_float,
    get_int,
    get_str,
    load_config,
    require_split_yaml_path,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = "calculate_row_length_vector_from_confirmatory_dataset"
VALUE_MODE_LENGTH_GAP = "length_gap"
VALUE_MODE_TCORR_PLUS_LAMBDA = "tcorr_plus_lambda_length_gap"
VALUE_MODE_T_OVER_LENGTH = "t_over_length"
VALUE_MODE_EXP_CORR = "exp_corr"
VALUE_MODE_CORR_BINARY = "corr_binary"
VALUE_MODE_EXP_TCORR_ALIAS = "exp_tcorr"
VALUE_MODES = {
    VALUE_MODE_LENGTH_GAP,
    VALUE_MODE_TCORR_PLUS_LAMBDA,
    VALUE_MODE_T_OVER_LENGTH,
    VALUE_MODE_EXP_CORR,
    VALUE_MODE_CORR_BINARY,
}


def _normalize_value_mode(mode: str) -> str:
    return VALUE_MODE_EXP_CORR if mode == VALUE_MODE_EXP_TCORR_ALIAS else mode


def _resolve_value_mode_from_cfg(cfg: dict[str, str]) -> str:
    explicit = get_str(cfg, "ROW_LEN_VALUE_MODE", "")
    if explicit:
        return _normalize_value_mode(explicit)
    if str(cfg.get("ROW_LEN_MODE_TCORR_PLUS_LAMBDA_LENGTH_GAP", "")).lower() in {"y", "1", "true"}:
        return VALUE_MODE_TCORR_PLUS_LAMBDA
    if str(cfg.get("ROW_LEN_MODE_T_OVER_LENGTH", "")).lower() in {"y", "1", "true"}:
        return VALUE_MODE_T_OVER_LENGTH
    if str(cfg.get("ROW_LEN_MODE_EXP_CORR", "")).lower() in {"y", "1", "true"}:
        return VALUE_MODE_EXP_CORR
    if str(cfg.get("ROW_LEN_MODE_CORR_BINARY", "")).lower() in {"y", "1", "true"}:
        return VALUE_MODE_CORR_BINARY
    if str(cfg.get("ROW_LEN_MODE_EXP_TCORR", "")).lower() in {"y", "1", "true"}:
        return VALUE_MODE_EXP_CORR
    return VALUE_MODE_LENGTH_GAP


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-row vector from confirmatory dataset with selectable "
            "formula modes (length gap, Tcorr+lambda*gap, T/length, exp(Tcorr), corr_binary)."
        )
    )
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument("--split-yaml-path", default=None, help="Split YAML path used to exclude the valid subset.")
    parser.add_argument("--output-pt", default=None, help="Output .pt path for [N] row-length vector.")
    parser.add_argument("--t-constant", type=int, default=None, help="Constant T in T - len(gen_ids).")
    parser.add_argument(
        "--value-mode",
        default=None,
        help=(
            "Value formula mode. "
            "'length_gap' => T-len(gen_ids), "
            "'tcorr_plus_lambda_length_gap' => Tcorr + lambda*(T-len(gen_ids)), "
            "'t_over_length' => T/len(gen_ids), "
            "'exp_corr' => exp(Tcorr). "
            "'corr_binary' => Tcorr. "
            "Legacy alias 'exp_tcorr' is still accepted."
        ),
    )
    parser.add_argument(
        "--length-lambda",
        type=float,
        default=None,
        help="Lambda coefficient in Tcorr + lambda*(T-len(gen_ids)).",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap before filtering (0 = all).")
    return parser.parse_args()


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f"This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}."
        )

    input_jsonl = args.input_jsonl or get_str(cfg, "ROW_LEN_INPUT_JSONL_PATH", "")
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, "ROW_LEN_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "ROW_LEN_OUTPUT_PT_PATH", "")
    t_constant = int(args.t_constant) if args.t_constant is not None else get_int(cfg, "ROW_LEN_T", 0)
    value_mode = args.value_mode or _resolve_value_mode_from_cfg(cfg)
    length_lambda = (
        float(args.length_lambda)
        if args.length_lambda is not None
        else get_float(cfg, "ROW_LEN_LAMBDA", 1.0)
    )
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "ROW_LEN_MAX_ROWS", 0)

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or ROW_LEN_INPUT_JSONL_PATH in config).")
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or ROW_LEN_OUTPUT_PT_PATH in config).")
    value_mode = _normalize_value_mode(value_mode)
    if value_mode not in VALUE_MODES:
        raise ValueError(f"ROW_LEN_VALUE_MODE / --value-mode must be one of {sorted(VALUE_MODES)}, got {value_mode!r}")
    if max_rows < 0:
        raise ValueError("--max-rows must be >= 0.")

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "output_pt": str(Path(output_pt).expanduser().resolve()),
        "t_constant": int(t_constant),
        "value_mode": str(value_mode),
        "length_lambda": float(length_lambda),
        "max_rows": int(max_rows),
    }


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _build_row_length_vector(
    *,
    input_jsonl: Path,
    valid_problem_keys: set[tuple[str, str | None, int]],
    t_constant: int,
    value_mode: str,
    length_lambda: float,
    max_rows: int,
) -> tuple[np.ndarray, dict[str, int]]:
    value_mode = _normalize_value_mode(value_mode)
    rows_seen_before_filter = 0
    rows_seen_after_filter = 0
    rows_filtered_by_valid_split = 0
    values: list[float] = []

    with input_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            if max_rows > 0 and rows_seen_before_filter >= max_rows:
                break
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

            row_index = rows_seen_after_filter
            gen_ids = _extract_gen_ids(obj, row_index=row_index)
            length_gap = float(t_constant - len(gen_ids))
            if value_mode == VALUE_MODE_LENGTH_GAP:
                value = length_gap
            elif value_mode == VALUE_MODE_TCORR_PLUS_LAMBDA:
                tcorr = float(_parse_reward(obj, row_index=row_index))
                value = tcorr + (float(length_lambda) * length_gap)
            elif value_mode == VALUE_MODE_T_OVER_LENGTH:
                if len(gen_ids) <= 0:
                    raise ValueError(
                        f"Cannot compute T/len(gen_ids) with empty generated_token_ids at row_index={row_index}."
                    )
                value = float(t_constant) / float(len(gen_ids))
            elif value_mode == VALUE_MODE_EXP_CORR:
                tcorr = float(_parse_reward(obj, row_index=row_index))
                value = math.exp(tcorr)
            elif value_mode == VALUE_MODE_CORR_BINARY:
                tcorr = float(_parse_reward(obj, row_index=row_index))
                value = tcorr
            else:
                raise RuntimeError(f"Unsupported value_mode: {value_mode!r}")
            values.append(value)
            rows_seen_after_filter += 1

    arr = np.asarray(values, dtype=np.float32)
    meta = {
        "rows_seen": int(rows_seen_after_filter),
        "rows_seen_before_filter": int(rows_seen_before_filter),
        "rows_seen_after_filter": int(rows_seen_after_filter),
        "rows_filtered_by_valid_split": int(rows_filtered_by_valid_split),
    }
    return arr, meta


def main() -> None:
    started = time.time()
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}

    resolved = _resolve_run_args(args, cfg)
    input_jsonl = Path(resolved["input_jsonl"])
    split_yaml_path = str(resolved["split_yaml_path"])
    output_pt = Path(resolved["output_pt"])
    metadata_path = _output_metadata_path(output_pt)
    t_constant = int(resolved["t_constant"])
    value_mode = str(resolved["value_mode"])
    length_lambda = float(resolved["length_lambda"])
    max_rows = int(resolved["max_rows"])

    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL file not found: {input_jsonl}")
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    valid_problem_keys = _load_valid_problem_keys(split_yaml_path)
    log.info(
        "Mandatory valid exclusion active: split_yaml=%s valid_problem_keys=%d",
        split_yaml_path,
        len(valid_problem_keys),
    )

    vec, counts = _build_row_length_vector(
        input_jsonl=input_jsonl,
        valid_problem_keys=valid_problem_keys,
        t_constant=t_constant,
        value_mode=value_mode,
        length_lambda=length_lambda,
        max_rows=max_rows,
    )
    if vec.ndim != 1:
        raise RuntimeError(f"Expected rank-1 vector, got shape={tuple(vec.shape)}.")

    output_tensor = torch.from_numpy(vec)
    torch.save(output_tensor, output_pt)

    metadata = {
        "designation": EXPECTED_DESIGNATION,
        "input_jsonl_path": str(input_jsonl),
        "split_yaml_path": split_yaml_path,
        "output_pt_path": str(output_pt),
        "t_constant": int(t_constant),
        "value_mode": value_mode,
        "length_lambda": float(length_lambda),
        "max_rows": int(max_rows),
        "rows_seen": int(counts["rows_seen"]),
        "rows_seen_before_filter": int(counts["rows_seen_before_filter"]),
        "rows_seen_after_filter": int(counts["rows_seen_after_filter"]),
        "rows_filtered_by_valid_split": int(counts["rows_filtered_by_valid_split"]),
        "valid_problem_keys_count": int(len(valid_problem_keys)),
        "vector_size_n": int(vec.shape[0]),
        "vector_dtype": "float32",
        "value_min": float(np.min(vec)) if vec.size > 0 else None,
        "value_max": float(np.max(vec)) if vec.size > 0 else None,
        "value_mean": float(np.mean(vec)) if vec.size > 0 else None,
        "runtime_sec": float(time.time() - started),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log.info("Saved row-length vector to %s", output_pt)
    log.info("Saved metadata to %s", metadata_path)
    print(f"output: {output_pt}")
    print(f"metadata: {metadata_path}")
    print(f"retained_rows: {vec.shape[0]}")


if __name__ == "__main__":
    main()
