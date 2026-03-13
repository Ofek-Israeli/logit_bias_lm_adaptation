#!/usr/bin/env python3
"""REINFORCE gradient ascent for a global logit-bias vector delta.

Policy:  p_delta(y_t | h_t) = softmax(logits(h_t) + delta)[y_t]

Gradient estimator:
  (1/BN) sum_i sum_m r(y^{i,m}) sum_t (e_{y_t} - p_delta(.|y_{<t},x_i))

Update: delta <- delta + eta * grad_hat
"""

from __future__ import annotations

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
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import prune_checkpoints, save_checkpoint, save_metadata
from config_loader import get_bool, get_float, get_int, get_reward_mode, get_str, load_config
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from minerva_prompt import build_prompt
from reinforce_common import export_bias_vector, sample_trajectories

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    N_traj = get_int(cfg, "REINFORCE_NUM_TRAJECTORIES", 4)
    lr = get_float(cfg, "REINFORCE_LR", 0.001)
    B = get_int(cfg, "REINFORCE_BATCH_SIZE", 1)
    num_steps = get_int(cfg, "REINFORCE_NUM_STEPS", 100)
    max_gen = get_int(cfg, "REINFORCE_MAX_GEN_TOKENS", 256)
    temperature = get_float(cfg, "REINFORCE_TEMPERATURE", 1.0)
    top_p = get_float(cfg, "REINFORCE_TOP_P", 1.0)
    top_k = get_int(cfg, "REINFORCE_TOP_K", 0)
    seed = get_int(cfg, "REINFORCE_SEED", 42)
    reward_fn = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    save_every = get_int(cfg, "VAL_CHECKPOINT_EVERY", 50)
    init_mode = get_str(cfg, "REINFORCE_DELTAS_INIT", "zeros")
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    plot_enable = get_bool(cfg, "REINFORCE_PLOT_ENABLE", True)
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Validation & checkpoints config
    val_enable = get_bool(cfg, "VAL_CURVE_ENABLE", False)
    val_save_best = get_bool(cfg, "VAL_SAVE_BEST", True)
    val_keep_last = get_int(cfg, "VAL_KEEP_LAST", 0)

    encoder_enable = get_bool(cfg, "ENCODER_ENABLE", False)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load training problems
    if split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, "train")
    else:
        test_indices_str = get_str(cfg, "TEST_INDICES")
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems("minerva_math", "test", test_indices)

    log.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
    )
    model.eval()
    vocab_size = tokenizer.vocab_size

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
            val_problems = all_val
            log.info(f"Validation curve: {len(val_problems)} problems, eval at each checkpoint")

    # Initialize delta
    if init_mode == "zeros":
        delta = torch.zeros(vocab_size, dtype=torch.float32)
    elif init_mode == "random_small_init":
        delta = torch.randn(vocab_size, dtype=torch.float32) * 0.01
    elif init_mode == "from_file":
        resume = get_str(cfg, "DELTA_RESUME_PATH")
        delta = torch.load(resume, map_location="cpu")["delta"].float()
    else:
        raise ValueError(f"Unknown init mode: {init_mode}")

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = Path(output_dir) / f"reinforce_deltas_{timestamp}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = run_dir / "metrics_history.jsonl"
    metrics_writer = jsonlines.open(str(metrics_path), mode="a")

    plot_writer = None
    if plot_enable:
        from plot_writer import PlotWriter
        plot_dir = run_dir / get_str(cfg, "REINFORCE_PLOT_DIR", "plots")
        pdflatex = get_str(cfg, "REINFORCE_PDFLATEX_BIN", "pdflatex") or "pdflatex"
        plot_writer = PlotWriter(str(plot_dir), pdflatex)

    # Encoder setup (if enabled)
    ffn = None
    ffn_optimizer = None
    reduced_t = None
    enc_max_epochs = 1000
    enc_convergence = 1e-6
    if encoder_enable:
        from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
        from pca_embeddings import extract_and_reduce

        pca_enable = get_bool(cfg, "ENCODER_PCA_ENABLE", True)
        pca_dim = get_int(cfg, "ENCODER_PCA_DIM", 128)
        pca_whiten = get_bool(cfg, "ENCODER_PCA_WHITEN", False)
        pca_seed = get_int(cfg, "ENCODER_PCA_RANDOM_STATE", 42)
        hidden_dims_str = get_str(cfg, "ENCODER_FFN_HIDDEN_DIMS", "256,64")
        activation_enc = get_str(cfg, "ENCODER_FFN_ACTIVATION", "ReLU")
        dropout_enc = get_float(cfg, "ENCODER_FFN_DROPOUT", 0.0)
        use_layernorm = get_bool(cfg, "ENCODER_FFN_USE_LAYERNORM", False)
        enc_optimizer_name = get_str(cfg, "ENCODER_OPTIMIZER", "Adam")
        enc_lr = get_float(cfg, "ENCODER_LR", 0.001)
        enc_weight_decay = get_float(cfg, "ENCODER_WEIGHT_DECAY", 0.0)
        enc_convergence = get_float(cfg, "ENCODER_CONVERGENCE_THRESHOLD", 1e-6)
        enc_max_epochs = get_int(cfg, "ENCODER_MAX_EPOCHS", 1000)

        log.info("Extracting token embeddings for encoder...")
        reduced, pca, raw_emb = extract_and_reduce(
            model_name, pca_enable, pca_dim, pca_whiten, pca_seed,
            device="cpu", trust_remote_code=trust_remote,
        )
        reduced = reduced[:vocab_size]
        input_dim = reduced.shape[1]
        reduced_t = torch.from_numpy(reduced).float().to(device)
        log.info(f"Embeddings truncated to vocab_size={vocab_size}, input_dim={input_dim}")

        hidden_dims = parse_hidden_dims(hidden_dims_str)
        ffn = TokenBiasFFN(input_dim, hidden_dims, activation_enc, dropout_enc, use_layernorm).to(device)
        OptimizerClass = getattr(torch.optim, enc_optimizer_name)
        ffn_optimizer = OptimizerClass(ffn.parameters(), lr=enc_lr, weight_decay=enc_weight_decay)
        log.info(f"Encoder FFN: {ffn}")

    save_metadata(run_dir / "metadata.json", {
        "model_name": model_name, "vocab_size": vocab_size,
        "N_traj": N_traj, "B": B, "lr": lr, "num_steps": num_steps,
        "max_gen": max_gen, "temperature": temperature, "reward_fn": reward_fn,
        "init_mode": init_mode, "seed": seed,
        "encoder_enable": encoder_enable,
        "timestamp": timestamp,
    })

    best_val_correctness = -1.0
    t0 = time.time()

    for step in tqdm(range(1, num_steps + 1), desc="reinforce-deltas"):
        # Sample B prompts (cycle through problems)
        batch_problems = [problems[(step * B + b) % len(problems)] for b in range(B)]
        grad_accum = torch.zeros(vocab_size, dtype=torch.float64)

        all_rewards = []
        all_correctness = []
        all_lengths = []
        all_log_probs = []

        for problem in batch_problems:
            prompt_text = build_prompt(problem["problem"])
            prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

            trajectories = sample_trajectories(
                model, tokenizer, prompt_ids, delta.to(device),
                N_traj, max_gen, temperature, top_p, top_k,
                problem["solution"], reward_fn, max_gen,
                lambda_c, lambda_l,
            )

            for traj in trajectories:
                all_rewards.append(traj.reward)
                all_correctness.append(traj.correctness)
                all_lengths.append(traj.num_tokens)
                all_log_probs.append(traj.log_probs.mean().item())

                # REINFORCE gradient: r * sum_t (e_{y_t} - p(.|h_t))
                for t_idx in range(traj.num_tokens):
                    logits_t = traj.full_logits[t_idx]
                    p_t = F.softmax(logits_t, dim=-1).double()
                    e_yt = torch.zeros(vocab_size, dtype=torch.float64)
                    e_yt[traj.token_ids[t_idx].item()] = 1.0
                    grad_accum += traj.reward * (e_yt - p_t.cpu())

        # Average over B*N
        grad_accum /= B * N_traj

        # Gradient ascent
        delta += lr * grad_accum.float()

        # Metrics
        grad_norm = float(torch.norm(grad_accum.float()))
        update_norm = float(lr * grad_norm)
        mean_reward = float(np.mean(all_rewards))
        std_reward = float(np.std(all_rewards))
        correctness_rate = float(np.mean(all_correctness))
        length_rate = float(np.mean(all_lengths)) / max_gen
        mean_gen_length = float(np.mean(all_lengths))
        frac_hit_cap = float(np.mean([1.0 if l >= max_gen else 0.0 for l in all_lengths]))

        entry = {
            "step": step,
            "mean_reward": mean_reward,
            "reward_std": std_reward,
            "correctness_rate": correctness_rate,
            "length_rate": length_rate,
            "mean_gen_length": mean_gen_length,
            "frac_hit_cap": frac_hit_cap,
            "mean_log_prob": float(np.mean(all_log_probs)) if all_log_probs else 0.0,
            "grad_norm": grad_norm,
            "update_norm": update_norm,
            "param_norm": float(torch.norm(delta)),
            "max_abs_param": float(torch.max(torch.abs(delta))),
            "elapsed_s": time.time() - t0,
        }

        # Checkpoint + FFN training + validation (tied together)
        if step % save_every == 0:
            cp = ckpt_dir / f"checkpoint_step_{step:06d}.pt"
            save_checkpoint(cp, step, delta, {"step": step, "reward": mean_reward})
            log.info(f"Step {step}: reward={mean_reward:.4f}, correctness={correctness_rate:.4f}")

            ffn_delta_tensor = None
            if encoder_enable and ffn is not None:
                targets_t = delta.float().to(device)
                criterion = torch.nn.MSELoss()
                ffn.train()
                for _ep in range(enc_max_epochs):
                    pred = ffn(reduced_t).squeeze(-1)
                    loss = criterion(pred, targets_t)
                    ffn_optimizer.zero_grad()
                    loss.backward()
                    ffn_optimizer.step()
                    if loss.item() < enc_convergence:
                        break
                enc_loss = loss.item()
                ffn.eval()
                ffn_delta_tensor = materialize_bias_vector(ffn, reduced_t)
                ffn_cp = ckpt_dir / f"checkpoint_step_{step:06d}_ffn.pt"
                torch.save({
                    "step": step, "model_state": ffn.state_dict(),
                    "ffn_delta": ffn_delta_tensor, "encoder_loss": enc_loss,
                }, ffn_cp)
                entry["encoder_loss"] = enc_loss
                log.info(f"  FFN trained (loss={enc_loss:.6f})")

            if val_enable and val_problems:
                from val_evaluator import evaluate_validation
                val_metrics = evaluate_validation(
                    model, tokenizer, delta, val_problems,
                    max_gen_tokens=max_gen, reward_mode=reward_fn,
                    max_length=max_gen,
                    lambda_correctness=lambda_c, lambda_length=lambda_l,
                )
                entry.update(val_metrics)
                log.info(
                    f"Step {step} val (raw): correctness={val_metrics['val_correctness']:.4f} "
                    f"({val_metrics['val_num_correct']}/{val_metrics['val_total']})"
                )

                if val_save_best and val_metrics["val_correctness"] > best_val_correctness:
                    best_val_correctness = val_metrics["val_correctness"]
                    save_checkpoint(
                        ckpt_dir / "checkpoint_best.pt", step, delta,
                        {"step": step, "val_correctness": best_val_correctness},
                    )
                    log.info(f"New best checkpoint at step {step} (val_correctness={best_val_correctness:.4f})")

                if encoder_enable and ffn_delta_tensor is not None:
                    val_metrics_ffn = evaluate_validation(
                        model, tokenizer, ffn_delta_tensor, val_problems,
                        max_gen_tokens=max_gen, reward_mode=reward_fn,
                        max_length=max_gen,
                        lambda_correctness=lambda_c, lambda_length=lambda_l,
                    )
                    entry["val_correctness_ffn"] = val_metrics_ffn["val_correctness"]
                    entry["val_mean_reward_ffn"] = val_metrics_ffn["val_mean_reward"]
                    entry["val_num_correct_ffn"] = val_metrics_ffn["val_num_correct"]
                    log.info(
                        f"Step {step} val (FFN): correctness={val_metrics_ffn['val_correctness']:.4f} "
                        f"({val_metrics_ffn['val_num_correct']}/{val_metrics_ffn['val_total']})"
                    )

                metrics_writer.write(entry)
                metrics_writer._fp.flush()

                if plot_writer:
                    plot_writer.update_tex(str(metrics_path), step)
                    plot_writer.compile_pdf(step)
            else:
                metrics_writer.write(entry)
                metrics_writer._fp.flush()

            if val_keep_last > 0:
                prune_checkpoints(ckpt_dir, val_keep_last)
        else:
            metrics_writer.write(entry)
            metrics_writer._fp.flush()

    # Final
    metrics_writer.close()
    final_path = ckpt_dir / "checkpoint_final.pt"
    save_checkpoint(final_path, step, delta, {"step": step})
    export_bias_vector(delta, str(run_dir / "delta_final.npy"))
    log.info(f"reinforce-deltas complete. Artifacts in {run_dir}")


if __name__ == "__main__":
    main()
