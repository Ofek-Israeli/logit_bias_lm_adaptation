#!/usr/bin/env python3
"""Evaluate the best checkpoint on the configured test subset.

Resolves the checkpoint from CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH or
CONFIG_TEST_BEST_CHECKPOINT_FILE, compiles the delta into a vLLM logits
processor, verifies it, and evaluates on YAML-defined test subset.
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
from transformers import AutoTokenizer, GenerationConfig, LogitsProcessorList

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_apply_chat_template,
    get_math_scorer,
    get_bool,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    require_designation,
    require_split_yaml_path,
    validate_runtime_config,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from hendrycks_stop import build_hendrycks_generate_kwargs
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from model_load_utils import load_causal_lm
from prompt_encoding import (
    chat_template_eos_token_ids,
    chat_template_stop_strings,
    encode_prompt_ids,
)
from reinforce_common import BiasLogitsProcessor
from reward import compute_correctness, compute_reward
from verify_vllm_delta_processor import verify_processor
from vllm_delta_processor import DeltaLogitsProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def resolve_checkpoint(cfg: dict) -> Path:
    """Resolve which checkpoint to test."""
    explicit = get_str(cfg, "TEST_EXPLICIT_CHECKPOINT_PATH", "")
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Explicit checkpoint not found: {p}")
        return p

    best_file = get_str(cfg, "TEST_BEST_CHECKPOINT_FILE", "")
    if not best_file:
        raise ValueError(
            "Neither TEST_EXPLICIT_CHECKPOINT_PATH nor "
            "TEST_BEST_CHECKPOINT_FILE is set."
        )

    bf = Path(best_file)
    if not bf.exists():
        raise FileNotFoundError(f"best_checkpoint.txt not found: {bf}")

    cp_path = Path(bf.read_text().strip())
    if not cp_path.exists():
        raise FileNotFoundError(f"Checkpoint referenced by best_checkpoint.txt not found: {cp_path}")

    return cp_path


def main() -> None:
    cfg = load_config()
    validate_runtime_config(cfg)
    require_designation(cfg, "test")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    reward_mode = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    apply_chat_template = get_apply_chat_template(cfg)
    math_scorer = get_math_scorer(cfg)

    test_split = get_str(cfg, "TEST_SPLIT", "test")

    test_indices: list[int] | None = None
    problems = load_problems_from_yaml(split_yaml, test_split)

    cp_path = resolve_checkpoint(cfg)
    log.info(f"Testing checkpoint: {cp_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    processor = DeltaLogitsProcessor.from_checkpoint(cp_path, model_name, vocab_size)

    ckpt_data = torch.load(str(cp_path), map_location="cpu", weights_only=False)
    ckpt_meta = ckpt_data.get("metadata", {}) if isinstance(ckpt_data, dict) else {}
    value_domain = ckpt_meta.get("value_domain", "delta")
    if value_domain != "delta":
        raise ValueError(
            f"Checkpoint value_domain={value_domain!r} is not directly applicable at inference time. "
            "Convert to delta domain first."
        )
    has_logz = (
        isinstance(ckpt_data, dict)
        and "delta_logz" in ckpt_data
        and ckpt_meta.get("delta_logz_domain", "delta") == "delta"
    )

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "test_eval" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    verify_processor(
        processor, vocab_size, str(cp_path), model_name,
        out_dir / "vllm_processor_verification.json",
    )

    log.info(f"Testing on {len(problems)} examples")

    if test_indices is not None:
        with open(out_dir / "resolved_test_indices.json", "w") as f:
            json.dump(test_indices, f)
    with open(out_dir / "checkpoint_used.txt", "w") as f:
        f.write(str(cp_path))

    model = load_causal_lm(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
        tokenizer=tokenizer,
    )
    model.eval()

    hf_proc = BiasLogitsProcessor(processor.delta.to(device))
    gen_config = GenerationConfig(max_new_tokens=max_length, do_sample=False)
    # Under a chat template the model ends a turn with a special token rather than
    # the harness stop strings; halt on the model's eos and the turn-end marker.
    chat_stop_strings: list[str] = []
    if apply_chat_template:
        eos_ids = chat_template_eos_token_ids(tokenizer, model)
        if eos_ids:
            gen_config.eos_token_id = eos_ids
        chat_stop_strings = chat_template_stop_strings(tokenizer, model)

    predictions = []
    correct = 0
    total_reward = 0.0

    for problem in problems:
        prompt = build_prompt(problem["problem"], problem)
        stop_strings = get_stop_strings_for_prompt(prompt, problem)
        stop_strings = stop_strings + [s for s in chat_stop_strings if s not in stop_strings]
        ids = torch.tensor(
            [encode_prompt_ids(tokenizer, prompt, apply_chat_template=apply_chat_template)],
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=problem,
                input_ids=ids,
                stop_strings=stop_strings,
            )
            out = model.generate(
                ids, generation_config=gen_config,
                logits_processor=LogitsProcessorList([hf_proc]),
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )
        gen_ids = out[0, ids.shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        num_tokens = gen_ids.shape[0]
        c = compute_correctness(
            gen_text, problem["solution"], problem=problem, math_scorer=math_scorer
        )
        r = compute_reward(
            gen_text,
            problem["solution"],
            reward_mode,
            max_length,
            num_tokens,
            lambda_c,
            lambda_l,
            problem=problem,
            math_scorer=math_scorer,
        )
        correct += c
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
    metrics = {
        "exact_match": correct / max(n, 1),
        "correct": correct,
        "total": n,
        "mean_reward": total_reward / max(n, 1),
        "reward_mode": reward_mode,
        "max_length": max_length,
        "checkpoint": str(cp_path),
    }

    if has_logz:
        logz_delta = ckpt_data["delta_logz"]
        if not isinstance(logz_delta, torch.Tensor):
            logz_delta = torch.tensor(logz_delta)
        hf_proc_logz = BiasLogitsProcessor(logz_delta.float().to(device))

        logz_correct = 0
        logz_total_reward = 0.0
        for problem in problems:
            prompt = build_prompt(problem["problem"], problem)
            stop_strings = get_stop_strings_for_prompt(prompt, problem)
            stop_strings = stop_strings + [s for s in chat_stop_strings if s not in stop_strings]
            ids = torch.tensor(
                [encode_prompt_ids(tokenizer, prompt, apply_chat_template=apply_chat_template)],
                dtype=torch.long,
                device=device,
            )
            with torch.no_grad():
                extra_generate_kwargs = build_hendrycks_generate_kwargs(
                    tokenizer=tokenizer,
                    problem=problem,
                    input_ids=ids,
                    stop_strings=stop_strings,
                )
                out = model.generate(
                    ids, generation_config=gen_config,
                    logits_processor=LogitsProcessorList([hf_proc_logz]),
                    pad_token_id=tokenizer.pad_token_id,
                    **extra_generate_kwargs,
                )
            gen_ids_lz = out[0, ids.shape[1]:]
            gen_text_lz = tokenizer.decode(gen_ids_lz, skip_special_tokens=True)
            num_tok_lz = gen_ids_lz.shape[0]
            c_lz = compute_correctness(
                gen_text_lz, problem["solution"], problem=problem, math_scorer=math_scorer
            )
            r_lz = compute_reward(
                gen_text_lz,
                problem["solution"],
                reward_mode,
                max_length,
                num_tok_lz,
                lambda_c,
                lambda_l,
                problem=problem,
                math_scorer=math_scorer,
            )
            logz_correct += c_lz
            logz_total_reward += r_lz
        metrics["exact_match_logz"] = logz_correct / max(n, 1)
        metrics["correct_logz"] = logz_correct
        metrics["mean_reward_logz"] = logz_total_reward / max(n, 1)
        log.info(f"logZ: exact_match={metrics['exact_match_logz']:.4f} ({int(logz_correct)}/{n})")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    with jsonlines.open(str(out_dir / "predictions.jsonl"), mode="w") as w:
        for p in predictions:
            w.write(p)

    save_metadata(out_dir / "metadata.json", {
        "model_name": model_name,
        "checkpoint": str(cp_path),
        "test_indices": test_indices,
        "split_yaml": split_yaml,
        "reward_mode": reward_mode,
        "max_length": max_length,
        "apply_chat_template": bool(apply_chat_template),
        "math_scorer": math_scorer,
        "timestamp": timestamp,
    })

    print(f"\n=== Test Evaluation ===")
    print(f"Checkpoint: {cp_path}")
    print(f"Test problems: {n} (indices={test_indices})" if test_indices else f"Test problems: {n} (from split YAML)")
    print(f"Exact match: {metrics['exact_match']:.4f} ({int(correct)}/{n})")
    print(f"Mean reward: {metrics['mean_reward']:.4f}")
    if has_logz:
        print(f"Exact match (logZ): {metrics['exact_match_logz']:.4f} ({int(metrics['correct_logz'])}/{n})")
        print(f"Mean reward (logZ): {metrics['mean_reward_logz']:.4f}")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
