#!/usr/bin/env python3
"""Baseline evaluation: run the unmodified model on configured test indices."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import jsonlines
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    require_designation,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from val_evaluator import evaluate_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "baseline")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    reward_mode = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")
    baseline_split = get_str(cfg, "BASELINE_SPLIT", "test")

    # Load test problems: prefer YAML, fall back to BASELINE_INDICES
    test_indices: list[int] | None = None
    if split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, baseline_split)
    else:
        test_indices_str = get_str(cfg, "BASELINE_INDICES")
        if not test_indices_str:
            raise ValueError(
                "No SPLIT_YAML_PATH and BASELINE_INDICES is empty. "
                "Set one to specify which problems to evaluate."
            )
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems(
            task="minerva_math",
            split=baseline_split,
            indices=test_indices,
        )

    log.info(f"Model: {model_name}")
    log.info(f"Problems: {len(problems)} on split={baseline_split}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    zero_bias = torch.zeros(tokenizer.vocab_size, dtype=torch.float32)

    if len(devices) > 1 and all(d.startswith("cuda:") for d in devices):
        from gpu_worker_pool import GPUWorkerPool

        log.info(f"Using multi-GPU baseline pool on devices={devices}")
        pool = GPUWorkerPool(devices, model_name, trust_remote)
        metrics = pool.evaluate_validation_distributed(
            zero_bias,
            problems,
            max_gen_tokens=max_length,
            reward_mode=reward_mode,
            max_length=max_length,
            lambda_correctness=lambda_c,
            lambda_length=lambda_l,
            batch_size=8,
            collect_predictions=True,
        )
        pool.shutdown()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch.float16,
            device_map=device,
        )
        model.eval()
        metrics = evaluate_validation(
            model,
            tokenizer,
            zero_bias,
            problems,
            max_gen_tokens=max_length,
            reward_mode=reward_mode,
            max_length=max_length,
            lambda_correctness=lambda_c,
            lambda_length=lambda_l,
            collect_predictions=True,
        )
        del model
        torch.cuda.empty_cache()

    predictions = metrics.pop("predictions")
    n = int(metrics.get("val_total", len(problems)))
    correct = int(metrics.get("val_num_correct", 0))

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    model_slug = model_name.replace("/", "_")
    out_dir = Path(output_dir) / model_slug / "baseline" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    out_metrics = {
        "exact_match": metrics.get("val_correctness", 0.0),
        "correct": correct,
        "total": n,
        "mean_reward": metrics.get("val_mean_reward", 0.0),
        "mean_gen_length": metrics.get("val_mean_gen_length", 0.0),
        "reward_mode": reward_mode,
        "max_length": max_length,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(out_metrics, f, indent=2, default=str)

    with jsonlines.open(str(out_dir / "predictions.jsonl"), mode="w") as w:
        for p in predictions:
            w.write(p)

    save_metadata(
        out_dir / "metadata.json",
        {
            "designation": "baseline",
            "model_name": model_name,
            "devices": devices,
            "split": baseline_split,
            "test_indices": test_indices,
            "timestamp": timestamp,
            "exact_match": out_metrics["exact_match"],
            "total_samples": n,
        },
    )

    if test_indices is not None:
        with open(out_dir / "resolved_test_indices.json", "w") as f:
            json.dump(test_indices, f)

    print("\n=== Baseline Evaluation ===")
    print(f"Model: {model_name}")
    print(f"Problems: {n}")
    print(f"Exact match: {out_metrics['exact_match']:.4f} ({correct}/{n})")
    print(f"Mean reward: {out_metrics['mean_reward']:.4f}")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
