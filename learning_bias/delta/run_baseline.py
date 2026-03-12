#!/usr/bin/env python3
"""Baseline evaluation: run the unmodified model via lm_eval on configured test indices.

Uses lm_eval.simple_evaluate() with apply_chat_template so the model receives
proper chat-formatted prompts (critical for instruct models like Llama 3.1).
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import get_bool, get_int, get_str, load_config
from dataset_subset import build_lmeval_samples, parse_index_string, parse_split_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    batch_size = get_int(cfg, "LM_EVAL_BATCH_SIZE", 8)
    output_root = get_str(cfg, "OUTPUT_ROOT", "eval/outputs")
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Load test indices: prefer YAML, fall back to BASELINE_INDICES
    if split_yaml and Path(split_yaml).exists():
        splits = parse_split_yaml(split_yaml)
        if "test" not in splits or not splits["test"]:
            raise ValueError(f"No 'test' subset in {split_yaml}")
        test_indices = [idx for _, idx in splits["test"]]
    else:
        test_indices_str = get_str(cfg, "BASELINE_INDICES")
        if not test_indices_str:
            raise ValueError(
                "No SPLIT_YAML_PATH and CONFIG_BASELINE_INDICES is empty. "
                "Set one to specify which problems to evaluate."
            )
        test_indices = parse_index_string(test_indices_str)

    log.info(f"Model: {model_name}")
    log.info(f"Test indices ({len(test_indices)}): {test_indices}")

    # Build model_args for lm_eval
    model_args = f"pretrained={model_name}"
    if trust_remote:
        model_args += ",trust_remote_code=True"
    extra = get_str(cfg, "MODEL_ARGS_EXTRA")
    if extra:
        model_args += f",{extra}"

    # Map global indices to lm_eval per-task samples
    samples = build_lmeval_samples(test_indices, split="test")
    total_samples = sum(len(v) for v in samples.values())
    # Only run tasks that have at least one selected index; otherwise lm_eval
    # would run every other task on its full test set (samples=None -> all docs).
    task_list = list(samples.keys())
    log.info(f"lm_eval tasks: {task_list} -> {total_samples} total samples")

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    model_slug = model_name.replace("/", "_")
    out_dir = Path(output_root) / model_slug / "baseline" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    # Add lm_eval to path (parent of learning_bias)
    harness_root = Path(__file__).resolve().parents[2]
    if str(harness_root) not in sys.path:
        sys.path.insert(0, str(harness_root))

    from lm_eval import simple_evaluate
    from lm_eval.loggers import EvaluationTracker

    evaluation_tracker = EvaluationTracker(output_path=str(out_dir))

    max_gen_toks = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    log.info("Running lm_eval.simple_evaluate with apply_chat_template=True ...")
    gen_kwargs = {"max_gen_toks": max_gen_toks}

    results = simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=task_list,
        num_fewshot=None,
        batch_size=batch_size,
        device=device,
        limit=None,
        samples=samples,
        log_samples=True,
        evaluation_tracker=evaluation_tracker,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        gen_kwargs=gen_kwargs,
    )

    if results is None:
        raise RuntimeError("simple_evaluate returned None (non-rank-0?)")

    # Pop samples for separate save
    eval_samples = results.pop("samples", {})

    # Save aggregated results
    evaluation_tracker.save_results_aggregated(
        results=results,
        samples=eval_samples,
    )

    # Save per-task samples
    for task_name in eval_samples:
        evaluation_tracker.save_results_samples(
            task_name=task_name,
            samples=eval_samples[task_name],
        )

    # Extract exact_match: we ran only task_list (no group), so average over per-task results
    per_task = results.get("results", {})
    exact_match = 0.0
    if per_task:
        # Weight by number of samples per task
        total = 0
        weighted_sum = 0.0
        for task_name, metrics in per_task.items():
            if not isinstance(metrics, dict):
                continue
            n = len(samples.get(task_name, []))
            if n > 0:
                # lm_eval uses "exact_match,none" (metric,filter) for aggregated metrics
                em = metrics.get("exact_match,none", metrics.get("exact_match", 0.0))
                weighted_sum += em * n
                total += n
        exact_match = weighted_sum / total if total else 0.0

    # Write our metadata
    meta = {
        "type": "baseline",
        "model_name": model_name,
        "test_indices": test_indices,
        "apply_chat_template": True,
        "timestamp": timestamp,
        "exact_match": exact_match,
        "total_samples": total_samples,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    with open(out_dir / "resolved_test_indices.json", "w") as f:
        json.dump(test_indices, f)

    correct = int(round(exact_match * total_samples))
    print(f"\n=== Baseline Evaluation ===")
    print(f"Model: {model_name}")
    print(f"Test indices: {test_indices}")
    print(f"Chat template: True (lm_eval)")
    print(f"Exact match: {exact_match:.4f} ({correct}/{total_samples})")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
