#!/usr/bin/env python3
"""Compute ln(Z_hat(y)) from a confirmatory dataset.

Z_hat(y) = (1 / M(P)) * sum 1{tok=y, reward=correct} / (p0 + c/sqrt(N(y)))

This script reuses compute_A_B_from_confirmatory_dataset.py for the expensive
two-pass counting/scoring path, then extracts B(y) (the reward=correct branch),
clamps to tiny positive, and takes log.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, os.path.dirname(__file__))
from compute_iwre_from_confirmatory_dataset import VOCAB_SIZE  # noqa: E402
from config_loader import (  # noqa: E402
    get_designation,
    get_devices,
    get_int,
    get_str,
    load_config,
    require_split_yaml_path,
)

EXPECTED_DESIGNATION = "calculate_log_zhat_from_confirmatory_dataset"
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute ln(Z_hat(y)) from confirmatory dataset.")
    parser.add_argument("--input-jsonl", default=None, help="Path to confirmatory JSONL file.")
    parser.add_argument("--num-sampled-positions", type=int, default=None, help="Sampled positions per trajectory.")
    parser.add_argument("--k-list", default=None, help="Optional comma-separated k list (e.g. 1,4,8).")
    parser.add_argument("--output-pt", default=None, help="Output .pt path for ln(Z_hat) tensor.")
    parser.add_argument("--model-name", default=None, help="HF model/tokenizer id.")
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed.")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-worker batch size.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap (0 = all).")
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="Model compute dtype.",
    )
    parser.add_argument("--devices", default=None, help='Comma-separated devices (e.g. "cuda:0,cuda:1").')
    parser.add_argument("--progress-log-every", type=int, default=None, help="Log worker progress every N rows.")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Trust remote code for HF model/tokenizer.",
    )
    parser.add_argument("--split-yaml-path", default=None, help="Split YAML path for mandatory valid exclusion.")
    parser.add_argument("--c", type=float, default=None, help="Constant c in denominator regularization.")
    parser.add_argument("--c-list", default=None, help="Optional comma-separated c list (e.g. 0,0.1,0.2).")
    return parser.parse_args()


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ""
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(f"This target requires designation {EXPECTED_DESIGNATION!r}, got {designation!r}.")

    input_jsonl = args.input_jsonl or get_str(cfg, "LOG_ZHAT_INPUT_JSONL_PATH", "")
    split_yaml_raw = args.split_yaml_path or get_str(cfg, "LOG_ZHAT_SPLIT_YAML_PATH", "")
    output_pt = args.output_pt or get_str(cfg, "LOG_ZHAT_OUTPUT_PT_PATH", "")
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, "LOG_ZHAT_NUM_SAMPLED_POSITIONS", 0)
    )
    k_list_raw = str(args.k_list).strip() if args.k_list is not None else get_str(cfg, "LOG_ZHAT_K_LIST", "").strip()
    c_list_raw = str(args.c_list).strip() if args.c_list is not None else get_str(cfg, "LOG_ZHAT_C_LIST", "").strip()
    model_name = args.model_name or get_str(cfg, "MODEL_NAME_OR_PATH", DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, "LOG_ZHAT_SEED", 42)
    batch_size = int(args.batch_size) if args.batch_size is not None else get_int(cfg, "LOG_ZHAT_BATCH_SIZE", 8)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, "LOG_ZHAT_MAX_ROWS", 0)
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, "LOG_ZHAT_PROGRESS_LOG_EVERY", 200)
    )
    dtype_name = args.dtype or get_str(cfg, "LOG_ZHAT_DTYPE", "float16") or "float16"
    c_value = float(args.c) if args.c is not None else float(get_str(cfg, "LOG_ZHAT_C", "0.0") or "0.0")
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, "TRUST_REMOTE_CODE", "y") == "y"
    )

    cfg_devices_raw = get_str(cfg, "LOG_ZHAT_DEVICES", "").strip() if cfg else ""
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(",") if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ["cuda:0"]

    if not input_jsonl:
        raise ValueError("Missing input JSONL path (use --input-jsonl or LOG_ZHAT_INPUT_JSONL_PATH).")
    split_yaml_path = require_split_yaml_path(split_yaml_raw)
    if not output_pt:
        raise ValueError("Missing output path (use --output-pt or LOG_ZHAT_OUTPUT_PT_PATH).")
    if sampled_positions <= 0 and not k_list_raw:
        raise ValueError("LOG_ZHAT_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0 unless k-list is set.")
    if batch_size <= 0:
        raise ValueError("LOG_ZHAT_BATCH_SIZE / --batch-size must be > 0.")
    if not devices:
        raise ValueError("No devices configured.")
    if max_rows < 0:
        raise ValueError("--max-rows must be >= 0.")
    if progress_log_every < 0:
        raise ValueError("--progress-log-every must be >= 0.")
    if not math.isfinite(c_value) or c_value < 0:
        raise ValueError("--c/LOG_ZHAT_C must be a finite non-negative float.")

    return {
        "input_jsonl": str(Path(input_jsonl).expanduser().resolve()),
        "split_yaml_path": str(split_yaml_path),
        "output_pt": str(Path(output_pt).expanduser().resolve()),
        "num_sampled_positions": int(sampled_positions),
        "k_list_raw": k_list_raw,
        "c_list_raw": c_list_raw,
        "model_name": str(model_name),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "max_rows": int(max_rows),
        "progress_log_every": int(progress_log_every),
        "dtype_name": str(dtype_name),
        "devices": devices,
        "trust_remote_code": bool(trust_remote_code),
        "c": float(c_value),
    }


def _transform_ab_tensor_to_log_zhat(ab_tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    if ab_tensor.ndim != 2 or ab_tensor.shape != (VOCAB_SIZE, 2):
        raise ValueError(f"Expected [VOCAB_SIZE,2]=({VOCAB_SIZE},2), got {tuple(ab_tensor.shape)}")
    tiny = torch.finfo(torch.float64).tiny
    z_hat = ab_tensor[:, 1].to(torch.float64)
    clamped = z_hat <= 0.0
    z_hat = torch.clamp(z_hat, min=tiny)
    return torch.log(z_hat).to(torch.float32), int(clamped.sum().item())


def _transform_ab_obj_to_log_zhat(obj: Any) -> tuple[Any, int]:
    if isinstance(obj, torch.Tensor):
        return _transform_ab_tensor_to_log_zhat(obj)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        total_clamped = 0
        for key, value in obj.items():
            transformed, clamped = _transform_ab_obj_to_log_zhat(value)
            out[str(key)] = transformed
            total_clamped += int(clamped)
        return out, total_clamped
    raise TypeError(f"Unsupported AB output object type: {type(obj)}")


def main() -> None:
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}
    resolved = _resolve_run_args(args, cfg)

    output_pt = Path(resolved["output_pt"])
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = _output_metadata_path(output_pt)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="log_zhat_from_ab_") as td:
        td_path = Path(td)
        ab_output = td_path / "ab_output.pt"
        ab_metadata = td_path / "ab_output.metadata.json"
        script_path = Path(__file__).resolve().parent / "compute_A_B_from_confirmatory_dataset.py"
        cmd = [
            sys.executable,
            str(script_path),
            "--input-jsonl",
            str(resolved["input_jsonl"]),
            "--split-yaml-path",
            str(resolved["split_yaml_path"]),
            "--num-sampled-positions",
            str(resolved["num_sampled_positions"]),
            "--output-pt",
            str(ab_output),
            "--model-name",
            str(resolved["model_name"]),
            "--seed",
            str(resolved["seed"]),
            "--batch-size",
            str(resolved["batch_size"]),
            "--max-rows",
            str(resolved["max_rows"]),
            "--dtype",
            str(resolved["dtype_name"]),
            "--devices",
            ",".join(resolved["devices"]),
            "--progress-log-every",
            str(resolved["progress_log_every"]),
            "--c",
            str(resolved["c"]),
        ]
        if resolved["trust_remote_code"]:
            cmd.append("--trust-remote-code")
        else:
            cmd.append("--no-trust-remote-code")
        if resolved["k_list_raw"]:
            cmd.extend(["--k-list", resolved["k_list_raw"]])
        if resolved["c_list_raw"]:
            cmd.extend(["--c-list", resolved["c_list_raw"]])

        child_env = dict(os.environ)
        child_env.pop("LB_CONFIG_FILE", None)
        child_env.pop("CONFIG", None)
        subprocess.run(cmd, check=True, env=child_env)
        ab_obj = torch.load(ab_output, map_location="cpu")
        log_zhat_obj, num_clamped = _transform_ab_obj_to_log_zhat(ab_obj)
        torch.save(log_zhat_obj, output_pt)

        metadata: dict[str, Any] = {
            "designation": EXPECTED_DESIGNATION,
            "output_pt_path": str(output_pt),
            "num_clamped_non_positive": int(num_clamped),
        }
        if ab_metadata.is_file():
            with ab_metadata.open("r", encoding="utf-8") as f:
                metadata["ab_source_metadata"] = json.load(f)
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    print(f"output: {output_pt}")
    print(f"metadata: {metadata_path}")
    print(f"num_clamped_non_positive: {num_clamped}")


if __name__ == "__main__":
    main()
