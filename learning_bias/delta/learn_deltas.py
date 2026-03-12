#!/usr/bin/env python3
"""Full-vocabulary Monte Carlo delta estimation for MATH.

Computes:
  estimate[a] = (1/tau) * (1/N) * sum_i( (1/M) * sum_m( r(h_{i,m}, a, y_>^{i,m}) ) )

for every token a in {0, ..., |V|-1}.

N = number of resolved training examples
M = CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE
tau = CONFIG_DELTA_TAU
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import jsonlines
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_checkpoint, save_metadata
from config_loader import get_bool, get_float, get_int, get_str, load_config
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from reward import SUPPORTED_REWARD_MODES, compute_reward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()

    tau = get_float(cfg, "DELTA_TAU", 1.0)
    M = get_int(cfg, "DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE", 2)
    K = get_int(cfg, "DELTA_SAMPLED_VOCAB_SIZE", 0)
    reward_mode = get_str(cfg, "DELTA_REWARD_MODE", "correctness")
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    seed = get_int(cfg, "DELTA_SEED", 42)
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    checkpoint_every = get_int(cfg, "DELTA_CHECKPOINT_EVERY", 50)
    output_dir = get_str(cfg, "DELTA_OUTPUT_DIR", "delta/outputs")
    max_steps = get_int(cfg, "DELTA_MAX_STEPS", 1000)
    resume_path = get_str(cfg, "DELTA_RESUME_PATH", "")
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Validation curve config
    val_enable = get_bool(cfg, "VAL_CURVE_ENABLE", False)
    val_sample_size = get_int(cfg, "VAL_CURVE_SAMPLE_SIZE", 20)
    val_eval_every = get_int(cfg, "VAL_CURVE_EVAL_EVERY", 5)

    if tau <= 0:
        raise ValueError(f"DELTA_TAU must be > 0, got {tau}")
    if M <= 0:
        raise ValueError(f"DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE must be > 0, got {M}")
    if reward_mode not in SUPPORTED_REWARD_MODES:
        raise ValueError(f"Unsupported reward mode: {reward_mode}")
    if max_length <= 0:
        raise ValueError(f"DELTA_MAX_LENGTH must be > 0, got {max_length}")

    # Load training problems
    if split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, "train")
    else:
        test_indices_str = get_str(cfg, "TEST_INDICES")
        if not test_indices_str:
            raise ValueError(
                "No SPLIT_YAML_PATH and CONFIG_TEST_INDICES is empty; "
                "one is required for learn-deltas."
            )
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems(task="minerva_math", split="test", indices=test_indices)

    N = len(problems)
    K_label = K if K > 0 else "all"
    log.info(f"N={N} training examples, M={M} positions/example, K={K_label} vocab tokens, tau={tau}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load model and tokenizer
    log.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=trust_remote,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()
    vocab_size = tokenizer.vocab_size
    log.info(f"Vocabulary size: {vocab_size}")

    gen_config = GenerationConfig(
        max_new_tokens=max_length,
        do_sample=False,
        temperature=1.0,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load validation problems
    val_problems: list[dict] = []
    if val_enable:
        if split_yaml and Path(split_yaml).exists():
            all_val = load_problems_from_yaml(split_yaml, "valid")
        else:
            log.warning("VAL_CURVE_ENABLE=y but no SPLIT_YAML_PATH; skipping val curve")
            val_enable = False
            all_val = []
        if val_enable and all_val:
            if val_sample_size > 0 and val_sample_size < len(all_val):
                val_problems = random.sample(all_val, val_sample_size)
            else:
                val_problems = all_val
            log.info(f"Validation curve: {len(val_problems)} problems, eval every {val_eval_every} steps")

    # Setup output
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_name = get_str(cfg, "RUN_NAME", "") or f"learn_deltas_{timestamp}"
    run_dir = Path(output_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "tau": tau,
        "N": N,
        "M": M,
        "K": K,
        "vocab_size": vocab_size,
        "reward_mode": reward_mode,
        "max_length": max_length,
        "seed": seed,
        "model_name": model_name,
        "timestamp": timestamp,
    }
    save_metadata(run_dir / "metadata.json", meta)

    # PlotWriter for learning curves
    from plot_writer import PlotWriter
    plot_dir = run_dir / "plots"
    pdflatex = get_str(cfg, "REINFORCE_PDFLATEX_BIN", "pdflatex")
    plot_writer = PlotWriter(str(plot_dir), pdflatex)

    # Initialize delta estimate
    delta_estimate = np.zeros(vocab_size, dtype=np.float64)
    if resume_path and Path(resume_path).exists():
        log.info(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        delta_estimate = ckpt["delta"].numpy().astype(np.float64)

    log_path = run_dir / "train_log.jsonl"
    log_writer = jsonlines.open(str(log_path), mode="a")

    # --- Main estimation loop ---
    step = 0
    t0 = time.time()

    for step in tqdm(range(1, max_steps + 1), desc="learn-deltas"):
        example_idx = (step - 1) % N
        problem = problems[example_idx]
        prompt_text = f"Problem: {problem['problem']}\nAnswer:"

        prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

        with torch.no_grad():
            trajectory = model.generate(
                prompt_ids,
                generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = trajectory[0, prompt_ids.shape[1] :]
        traj_len = gen_ids.shape[0]

        if traj_len < 1:
            log.warning(f"Step {step}: empty trajectory, skipping")
            continue

        positions = sorted(random.sample(range(traj_len), min(M, traj_len)))

        step_estimates = np.zeros(vocab_size, dtype=np.float64)
        positions_done = 0

        for pos in positions:
            context_ids = torch.cat(
                [prompt_ids[0], gen_ids[:pos]]
            ).unsqueeze(0)

            if K > 0 and K < vocab_size:
                sampled_tokens = sorted(random.sample(range(vocab_size), K))
            else:
                sampled_tokens = list(range(vocab_size))

            chunk_size = 8
            for chunk_start in range(0, len(sampled_tokens), chunk_size):
                chunk_ids = sampled_tokens[chunk_start:chunk_start + chunk_size]
                batch_size_a = len(chunk_ids)

                forced_tokens = torch.tensor(chunk_ids, device=device)
                context_expanded = context_ids.expand(batch_size_a, -1)
                input_ids = torch.cat(
                    [context_expanded, forced_tokens.unsqueeze(1)], dim=1
                )

                attention_mask = torch.ones_like(input_ids)

                with torch.no_grad():
                    continuations = model.generate(
                        input_ids,
                        generation_config=gen_config,
                        attention_mask=attention_mask,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                for j in range(batch_size_a):
                    gen_part = continuations[j, input_ids.shape[1] :]
                    gen_text = tokenizer.decode(gen_part, skip_special_tokens=True)
                    num_tokens = gen_part.shape[0]

                    r = compute_reward(
                        gen_text,
                        problem["solution"],
                        reward_mode,
                        max_length,
                        num_tokens,
                    )
                    step_estimates[chunk_ids[j]] += r

            positions_done += 1

        if positions_done > 0:
            step_estimates /= positions_done

        alpha = 1.0 / step
        delta_estimate = (1.0 - alpha) * delta_estimate + alpha * step_estimates

        scaled = delta_estimate / tau

        elapsed = time.time() - t0
        log_entry = {
            "step": step,
            "example_idx": example_idx,
            "positions_done": positions_done,
            "delta_mean": float(np.mean(scaled)),
            "delta_std": float(np.std(scaled)),
            "delta_max_abs": float(np.max(np.abs(scaled))),
            "elapsed_s": elapsed,
        }

        # Validation curve
        if val_enable and val_problems and step % val_eval_every == 0:
            from val_evaluator import evaluate_validation
            bias_tensor = torch.from_numpy(scaled).float()
            val_metrics = evaluate_validation(
                model, tokenizer, bias_tensor, val_problems,
                max_gen_tokens=max_length, reward_mode=reward_mode,
                max_length=max_length,
            )
            log_entry.update(val_metrics)
            log.info(
                f"Step {step} val: correctness={val_metrics['val_correctness']:.4f} "
                f"({val_metrics['val_num_correct']}/{val_metrics['val_total']})"
            )

        log_writer.write(log_entry)

        # Update plots whenever val metrics are present
        if val_enable and val_problems and step % val_eval_every == 0:
            plot_writer.update_tex(str(log_path), step)
            plot_writer.compile_pdf(step)

        # Checkpoint
        if step % checkpoint_every == 0:
            cp_path = ckpt_dir / f"checkpoint_step_{step:06d}.pt"
            save_checkpoint(
                cp_path,
                step=step,
                delta=torch.from_numpy(scaled).float(),
                metadata=meta | {"step": step, "elapsed_s": elapsed},
            )
            log.info(f"Saved checkpoint at step {step}: {cp_path}")

    # Final checkpoint
    final_path = ckpt_dir / "checkpoint_final.pt"
    scaled_final = delta_estimate / tau
    save_checkpoint(
        final_path,
        step=step,
        delta=torch.from_numpy(scaled_final).float(),
        metadata=meta | {"step": step, "elapsed_s": time.time() - t0},
    )
    log.info(f"Saved final checkpoint: {final_path}")

    log_writer.close()
    log.info("learn-deltas complete.")


if __name__ == "__main__":
    main()
