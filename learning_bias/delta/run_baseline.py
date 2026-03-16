#!/usr/bin/env python3
"""Baseline evaluation: run the unmodified model on configured test indices.

Uses the same 4-shot plain-text prompt (minerva_prompt.build_prompt) and
greedy HF generation as training/validation/checkpoint-eval/test, ensuring
identical prompt formatting across all pipeline stages.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import jsonlines
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import get_bool, get_float, get_int, get_reward_mode, get_str, load_config
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from minerva_prompt import STOP_STRING, build_prompt
from reward import compute_correctness, compute_reward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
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

    # Load test problems: prefer YAML, fall back to BASELINE_INDICES
    test_indices: list[int] | None = None
    if split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, "test")
    else:
        test_indices_str = get_str(cfg, "BASELINE_INDICES")
        if not test_indices_str:
            raise ValueError(
                "No SPLIT_YAML_PATH and BASELINE_INDICES is empty. "
                "Set one to specify which problems to evaluate."
            )
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems("minerva_math", "test", test_indices)

    log.info(f"Model: {model_name}")
    log.info(f"Test problems: {len(problems)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

    gen_config = GenerationConfig(max_new_tokens=max_length, do_sample=False)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    model_slug = model_name.replace("/", "_")
    out_dir = Path(output_dir) / model_slug / "baseline" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    correct = 0
    total_reward = 0.0

    for problem in problems:
        prompt = build_prompt(problem["problem"])
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            out = model.generate(
                ids, generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=[STOP_STRING], tokenizer=tokenizer,
            )
        gen_ids = out[0, ids.shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        num_tokens = gen_ids.shape[0]

        c = compute_correctness(gen_text, problem["solution"])
        r = compute_reward(
            gen_text, problem["solution"], reward_mode, max_length,
            num_tokens, lambda_c, lambda_l,
        )
        correct += int(c)
        total_reward += r

        predictions.append({
            "index": problem["index"],
            "problem": problem["problem"][:200],
            "generated": gen_text[:500],
            "correct": bool(c),
            "reward": r,
            "num_tokens": int(num_tokens),
        })

    n = len(problems)
    exact_match = correct / max(n, 1)

    metrics = {
        "exact_match": exact_match,
        "correct": correct,
        "total": n,
        "mean_reward": total_reward / max(n, 1),
        "reward_mode": reward_mode,
        "max_length": max_length,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    with jsonlines.open(str(out_dir / "predictions.jsonl"), mode="w") as w:
        for p in predictions:
            w.write(p)

    save_metadata(out_dir / "metadata.json", {
        "type": "baseline",
        "model_name": model_name,
        "test_indices": test_indices,
        "timestamp": timestamp,
        "exact_match": exact_match,
        "total_samples": n,
    })

    if test_indices is not None:
        with open(out_dir / "resolved_test_indices.json", "w") as f:
            json.dump(test_indices, f)

    print(f"\n=== Baseline Evaluation ===")
    print(f"Model: {model_name}")
    print(f"Test problems: {n}")
    print(f"Exact match: {exact_match:.4f} ({correct}/{n})")
    print(f"Mean reward: {total_reward / max(n, 1):.4f}")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
