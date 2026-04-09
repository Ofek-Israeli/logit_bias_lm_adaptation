#!/usr/bin/env python3
"""Evaluate a single checkpoint on a configurable dataset split.

Usage:
    python delta/eval_single_checkpoint.py --checkpoint path/to/checkpoint.pt [--split valid]

All other settings (model, device, max_length, reward mode, DELTA_MEAN_ZERO,
etc.) are read from the Kconfig .config file.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_bool,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from reinforce_common import center_delta
from val_evaluator import evaluate_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_delta(path: Path) -> torch.Tensor:
    """Load a delta bias vector from .pt, .npy, or .safetensors."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        tensors = load_file(str(path))
        return tensors["delta"]
    elif path.suffix == ".npy":
        return torch.from_numpy(np.load(str(path)))
    elif path.suffix == ".pt":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "delta" in ckpt:
            return ckpt["delta"]
        return ckpt
    else:
        raise ValueError(f"Unknown checkpoint format: {path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a single checkpoint on a dataset split.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file (.pt, .npy, .safetensors)")
    parser.add_argument("--split", default="valid", help="Dataset split to evaluate on (default: valid)")
    args = parser.parse_args()

    cp_path = Path(args.checkpoint)
    if not cp_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cp_path}")

    cfg = load_config()

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    reward_mode = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)

    if not split_yaml or not Path(split_yaml).exists():
        raise FileNotFoundError(
            f"SPLIT_YAML_PATH not set or not found: {split_yaml!r}. "
            "A split YAML is required for eval-single."
        )

    log.info(f"Checkpoint: {cp_path}")
    log.info(f"Split: {args.split}")
    log.info(f"Model: {model_name}")
    log.info(f"Device: {device}")
    log.info(f"Mean-zero centering: {mean_zero}")

    delta = load_delta(cp_path)
    if not isinstance(delta, torch.Tensor):
        delta = torch.tensor(delta)
    delta = delta.float()
    log.info(f"Delta shape: {delta.shape}, mean: {delta.mean().item():+.8f}")

    if mean_zero:
        delta = center_delta(delta)
        log.info(f"After centering: mean={delta.mean().item():.2e}")

    problems = load_problems_from_yaml(split_yaml, args.split)
    log.info(f"Loaded {len(problems)} problems from split '{args.split}'")

    log.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

    log.info("Running evaluation...")
    metrics = evaluate_validation(
        model, tokenizer, delta, problems,
        max_gen_tokens=max_length, reward_mode=reward_mode,
        max_length=max_length,
        lambda_correctness=lambda_c, lambda_length=lambda_l,
    )

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_single" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    result = {
        "checkpoint": str(cp_path),
        "split": args.split,
        "mean_zero": mean_zero,
        "reward_mode": reward_mode,
        "max_length": max_length,
        **metrics,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    save_metadata(out_dir / "metadata.json", {
        "model_name": model_name,
        "checkpoint": str(cp_path),
        "split": args.split,
        "split_yaml": split_yaml,
        "reward_mode": reward_mode,
        "max_length": max_length,
        "mean_zero": mean_zero,
        "timestamp": timestamp,
    })

    print(f"\n=== Evaluation: {cp_path.name} on '{args.split}' ===")
    print(f"Correctness: {metrics['val_correctness']:.4f} "
          f"({metrics['val_num_correct']}/{metrics['val_total']})")
    print(f"Mean reward:  {metrics['val_mean_reward']:.4f}")
    print(f"Mean gen len: {metrics['val_mean_gen_length']:.1f}")
    print(f"Artifacts:    {out_dir}")


if __name__ == "__main__":
    main()
