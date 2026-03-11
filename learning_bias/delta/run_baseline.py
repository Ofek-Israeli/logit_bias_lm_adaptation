#!/usr/bin/env python3
"""Baseline evaluation: run the unmodified model on the configured test indices.

No delta, no encoder, no logits processor — just the raw model.
Evaluates on CONFIG_TEST_INDICES and writes metrics + predictions.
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
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import get_bool, get_int, get_str, load_config
from dataset_subset import load_problems, parse_index_string
from reward import compute_correctness, compute_reward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    apply_chat_template = get_bool(cfg, "APPLY_CHAT_TEMPLATE", True)
    batch_size = get_int(cfg, "LM_EVAL_BATCH_SIZE", 8)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    reward_mode = get_str(cfg, "DELTA_REWARD_MODE", "correctness")
    output_root = get_str(cfg, "OUTPUT_ROOT", "eval/outputs")
    test_indices_str = get_str(cfg, "TEST_INDICES")

    if not test_indices_str:
        raise ValueError(
            "CONFIG_TEST_INDICES is empty. Set it in .config to specify "
            "which problems to evaluate (comma-separated 0-based indices)."
        )
    test_indices = parse_index_string(test_indices_str)

    log.info(f"Model: {model_name}")
    log.info(f"Test indices ({len(test_indices)}): {test_indices}")
    log.info(f"Reward mode: {reward_mode}, max_length: {max_length}")

    # Load model and tokenizer
    log.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    log.info("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=trust_remote,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()

    gen_config = GenerationConfig(
        max_new_tokens=max_length,
        do_sample=False,
        temperature=1.0,
    )

    # Load test problems
    problems = load_problems("hendrycks_math", "test", test_indices)
    log.info(f"Loaded {len(problems)} problems")

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    model_slug = model_name.replace("/", "_")
    out_dir = Path(output_root) / model_slug / "baseline" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    save_metadata(out_dir / "metadata.json", {
        "type": "baseline",
        "model_name": model_name,
        "test_indices": test_indices,
        "reward_mode": reward_mode,
        "max_length": max_length,
        "apply_chat_template": apply_chat_template,
        "timestamp": timestamp,
    })
    with open(out_dir / "resolved_test_indices.json", "w") as f:
        json.dump(test_indices, f)

    # Evaluate
    predictions = []
    correct = 0
    total_reward = 0.0

    for problem in tqdm(problems, desc="baseline"):
        prompt_text = f"Problem: {problem['problem']}\nAnswer:"

        if apply_chat_template and hasattr(tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt_text}]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass

        ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

        with torch.no_grad():
            out = model.generate(
                ids,
                generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
            )

        gen_ids = out[0, ids.shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        num_tokens = gen_ids.shape[0]

        c = compute_correctness(gen_text, problem["solution"])
        r = compute_reward(gen_text, problem["solution"], reward_mode, max_length, int(num_tokens))

        correct += c
        total_reward += r

        predictions.append({
            "index": problem["index"],
            "subject": problem.get("subject", ""),
            "problem": problem["problem"][:200],
            "generated": gen_text[:500],
            "correct": bool(c),
            "reward": r,
            "num_tokens": int(num_tokens),
        })

    n = len(problems)
    metrics = {
        "exact_match": correct / max(n, 1),
        "correct": int(correct),
        "total": n,
        "mean_reward": total_reward / max(n, 1),
        "reward_mode": reward_mode,
        "max_length": max_length,
        "model": model_name,
        "test_indices": test_indices,
        "apply_chat_template": apply_chat_template,
    }

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    with jsonlines.open(str(out_dir / "predictions.jsonl"), mode="w") as w:
        for p in predictions:
            w.write(p)

    print(f"\n=== Baseline Evaluation ===")
    print(f"Model: {model_name}")
    print(f"Test indices: {test_indices}")
    print(f"Chat template: {apply_chat_template}")
    print(f"Exact match: {metrics['exact_match']:.4f} ({int(correct)}/{n})")
    print(f"Mean reward: {metrics['mean_reward']:.4f} ({reward_mode})")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
