#!/usr/bin/env python3
"""Evaluate ALL discovered checkpoints on the configured validation subset.

Compiles each checkpoint into a logits processor, verifies it, evaluates
using the same 4-shot prompt as training (minerva_prompt.build_prompt),
and writes a ranked summary + best_checkpoint.txt.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import jsonlines
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import discover_checkpoints, extract_step, save_metadata
from config_loader import get_bool, get_int, get_str, load_config
from dataset_subset import load_problems_from_yaml
from minerva_prompt import STOP_STRING, build_prompt
from reward import compute_correctness
from verify_vllm_delta_processor import verify_processor
from vllm_delta_processor import DeltaLogitsProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def evaluate_checkpoint_hf(
    checkpoint_path: Path,
    problems: list[dict],
    model_name: str,
    device: str,
    trust_remote: bool,
    max_length: int,
    tokenizer,
    vocab_size: int,
) -> dict:
    """Evaluate a single checkpoint using HF model + delta processor.

    Falls back to HF generate() with BiasLogitsProcessor when vLLM is unavailable.
    """
    processor = DeltaLogitsProcessor.from_checkpoint(
        checkpoint_path, model_name, vocab_size
    )

    from reinforce_common import BiasLogitsProcessor
    from transformers import AutoModelForCausalLM, GenerationConfig, LogitsProcessorList

    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

    hf_processor = BiasLogitsProcessor(processor.delta.to(device))
    gen_config = GenerationConfig(max_new_tokens=max_length, do_sample=False)

    correct = 0
    total = 0
    for problem in problems:
        prompt = build_prompt(problem["problem"])
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            out = model.generate(
                ids, generation_config=gen_config,
                logits_processor=LogitsProcessorList([hf_processor]),
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=[STOP_STRING], tokenizer=tokenizer,
            )
        gen_text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        c = compute_correctness(gen_text, problem["solution"])
        correct += c
        total += 1

    del model
    torch.cuda.empty_cache()

    return {
        "exact_match": correct / max(total, 1),
        "correct": correct,
        "total": total,
    }


def main() -> None:
    cfg = load_config()

    ckpt_root = get_str(cfg, "CP_EVAL_CHECKPOINT_ROOT", "delta/outputs")
    ckpt_glob = get_str(cfg, "CP_EVAL_GLOB", "checkpoint_evals_*")
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Load validation problems from YAML
    if not split_yaml or not Path(split_yaml).exists():
        raise ValueError(
            f"SPLIT_YAML_PATH is required for checkpoint evaluation "
            f"(got: {split_yaml!r}). It must define a 'valid' subset."
        )
    problems = load_problems_from_yaml(split_yaml, "valid")

    checkpoints = discover_checkpoints(ckpt_root, ckpt_glob)
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {ckpt_root} with pattern {ckpt_glob}"
        )
    log.info(f"Found {len(checkpoints)} checkpoints")
    log.info(f"Evaluating on {len(problems)} validation examples")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    val_indices = [
        {"hf_split": p.get("hf_split", "test"), "index": p["index"]}
        for p in problems
    ]

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(ckpt_root) / "checkpoint_eval" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    save_metadata(out_dir / "metadata.json", {
        "val_indices": val_indices,
        "num_checkpoints": len(checkpoints),
        "model_name": model_name,
        "timestamp": timestamp,
    })
    with open(out_dir / "resolved_val_indices.json", "w") as f:
        json.dump(val_indices, f)

    rows = []
    for cp in tqdm(checkpoints, desc="eval-cp"):
        step = extract_step(cp.name)
        log.info(f"Evaluating {cp.name} (step={step})")

        # Verify processor
        proc = DeltaLogitsProcessor.from_checkpoint(cp, model_name, vocab_size)
        verify_processor(
            proc, vocab_size, str(cp), model_name,
            out_dir / f"verification_{cp.stem}.json",
        )

        metrics = evaluate_checkpoint_hf(
            cp, problems, model_name, device, trust_remote,
            max_length, tokenizer, vocab_size,
        )
        metrics["checkpoint"] = str(cp)
        metrics["step"] = step

        ckpt_data = torch.load(str(cp), map_location="cpu", weights_only=False)
        if isinstance(ckpt_data, dict) and "delta_logz" in ckpt_data:
            from reinforce_common import BiasLogitsProcessor
            from transformers import AutoModelForCausalLM, GenerationConfig, LogitsProcessorList

            logz_delta = ckpt_data["delta_logz"]
            if not isinstance(logz_delta, torch.Tensor):
                logz_delta = torch.tensor(logz_delta)
            logz_proc = DeltaLogitsProcessor(logz_delta.float())

            logz_model = AutoModelForCausalLM.from_pretrained(
                model_name, trust_remote_code=trust_remote,
                torch_dtype=torch.float16, device_map=device,
            )
            logz_model.eval()
            hf_logz_proc = BiasLogitsProcessor(logz_proc.delta.to(device))
            gen_cfg = GenerationConfig(max_new_tokens=max_length, do_sample=False)
            logz_correct = 0
            logz_total = 0
            for problem in problems:
                prompt = build_prompt(problem["problem"])
                ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = logz_model.generate(
                        ids, generation_config=gen_cfg,
                        logits_processor=LogitsProcessorList([hf_logz_proc]),
                        pad_token_id=tokenizer.pad_token_id,
                        stop_strings=[STOP_STRING], tokenizer=tokenizer,
                    )
                gen_text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
                logz_correct += compute_correctness(gen_text, problem["solution"])
                logz_total += 1
            del logz_model
            torch.cuda.empty_cache()
            metrics["exact_match_logz"] = logz_correct / max(logz_total, 1)
            metrics["correct_logz"] = logz_correct
            log.info(f"  logZ: exact_match={metrics['exact_match_logz']:.4f}")

        rows.append(metrics)

    df = pd.DataFrame(rows)
    df = df.sort_values("exact_match", ascending=False)

    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)

    with jsonlines.open(str(out_dir / "per_checkpoint_metrics.jsonl"), mode="w") as w:
        for _, row in df.iterrows():
            w.write(row.to_dict())

    best = df.iloc[0]
    best_path = best["checkpoint"]
    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(best_path))
    log.info(f"Best checkpoint: {best_path} (exact_match={best['exact_match']:.4f})")

    print(f"\n=== Checkpoint Evaluation Summary ===")
    print(df[["step", "exact_match", "correct", "total", "checkpoint"]].to_string(index=False))
    print(f"\nBest: step={best['step']}, exact_match={best['exact_match']:.4f}")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
