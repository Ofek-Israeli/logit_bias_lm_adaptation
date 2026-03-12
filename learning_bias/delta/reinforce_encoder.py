#!/usr/bin/env python3
"""REINFORCE gradient ascent for a PCA+FFN encoder-induced bias model.

Policy:  p_theta(y_t|h_t) = softmax(logits(h_t) + b_theta(.))[y_t]
where    b_theta(a) = FFN_theta(P(E_a))

Gradient estimator:
  (1/BN) sum_i sum_m r(y^{i,m}) sum_t (
    nabla_theta b_theta(y_t) - sum_b p_theta(b|h_t) nabla_theta b_theta(b)
  )

Update: theta <- theta + eta * grad_hat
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
from checkpoint_utils import save_checkpoint, save_metadata
from config_loader import get_bool, get_float, get_int, get_str, load_config
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
from pca_embeddings import extract_and_reduce, save_pca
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
    reward_fn = get_str(cfg, "REINFORCE_REWARD_FN", "correctness")
    save_every = get_int(cfg, "REINFORCE_SAVE_EVERY", 10)
    plot_enable = get_bool(cfg, "REINFORCE_PLOT_ENABLE", True)
    plot_tex_every = get_int(cfg, "REINFORCE_PLOT_TEX_EVERY", 5)
    plot_pdf_every = get_int(cfg, "REINFORCE_PLOT_PDF_EVERY", 25)
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Validation curve config
    val_enable = get_bool(cfg, "VAL_CURVE_ENABLE", False)
    val_sample_size = get_int(cfg, "VAL_CURVE_SAMPLE_SIZE", 20)
    val_eval_every = get_int(cfg, "VAL_CURVE_EVAL_EVERY", 5)

    pca_enable = get_bool(cfg, "REINFORCE_ENCODER_PCA_ENABLE", True)
    pca_dim = get_int(cfg, "REINFORCE_ENCODER_PCA_DIM", 128)
    emb_source = get_str(cfg, "REINFORCE_ENCODER_EMBEDDING_SOURCE", "input_embedding")
    hidden_dims_str = get_str(cfg, "REINFORCE_ENCODER_HIDDEN_DIMS", "256,128")
    activation = get_str(cfg, "REINFORCE_ENCODER_ACTIVATION", "GELU")
    dropout = get_float(cfg, "REINFORCE_ENCODER_DROPOUT", 0.0)
    output_path = get_str(cfg, "REINFORCE_ENCODER_OUTPUT_PATH", "delta/outputs/reinforce_encoder")
    ckpt_dir_str = get_str(cfg, "REINFORCE_ENCODER_CHECKPOINT_DIR", "delta/outputs/reinforce_encoder/checkpoints")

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

    # Extract embeddings + optional PCA
    log.info("Extracting token embeddings...")
    reduced, pca, raw_emb = extract_and_reduce(
        model_name, pca_enable, pca_dim, device="cpu",
        trust_remote_code=trust_remote, source=emb_source,
    )
    vocab_size = reduced.shape[0]
    input_dim = reduced.shape[1]
    reduced_t = torch.from_numpy(reduced).float().to(device)

    # Load LLM for generation
    log.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
    )
    model.eval()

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

    # Build FFN
    hidden_dims = parse_hidden_dims(hidden_dims_str)
    ffn = TokenBiasFFN(input_dim, hidden_dims, activation, dropout).to(device)
    optimizer = torch.optim.Adam(ffn.parameters(), lr=lr)
    log.info(f"FFN: {ffn}")

    # Setup output
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = Path(output_path) / timestamp
    ckpt_dir = Path(ckpt_dir_str) if ckpt_dir_str else run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    if pca is not None:
        save_pca(pca, run_dir / "pca.joblib")
    np.save(run_dir / "reduced_embeddings.npy", reduced)

    metrics_path = run_dir / "metrics_history.jsonl"
    metrics_writer = jsonlines.open(str(metrics_path), mode="a")

    plot_writer = None
    if plot_enable:
        from plot_writer import PlotWriter
        plot_dir = run_dir / get_str(cfg, "REINFORCE_PLOT_DIR", "plots")
        pdflatex = get_str(cfg, "REINFORCE_PDFLATEX_BIN", "pdflatex")
        plot_writer = PlotWriter(str(plot_dir), pdflatex)

    save_metadata(run_dir / "metadata.json", {
        "model_name": model_name, "vocab_size": vocab_size, "input_dim": input_dim,
        "pca_enable": pca_enable, "pca_dim": pca_dim,
        "hidden_dims": hidden_dims_str, "activation": activation,
        "N_traj": N_traj, "B": B, "lr": lr, "num_steps": num_steps,
        "max_gen": max_gen, "reward_fn": reward_fn, "seed": seed,
        "test_indices": test_indices, "timestamp": timestamp,
    })

    t0 = time.time()

    for step in tqdm(range(1, num_steps + 1), desc="reinforce-encoder"):
        batch_problems = [problems[(step * B + b) % len(problems)] for b in range(B)]

        # Materialize current bias from FFN
        ffn.eval()
        bias = materialize_bias_vector(ffn, reduced_t).to(device)

        all_rewards, all_correctness, all_lengths, all_log_probs = [], [], [], []

        # Collect trajectories and compute pseudo-loss for autograd
        optimizer.zero_grad()
        pseudo_loss = torch.tensor(0.0, device=device, requires_grad=True)

        for problem in batch_problems:
            prompt_text = f"Problem: {problem['problem']}\nAnswer:"
            prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

            trajectories = sample_trajectories(
                model, tokenizer, prompt_ids, bias.detach(),
                N_traj, max_gen, temperature, top_p, top_k,
                problem["solution"], reward_fn, max_gen,
            )

            for traj in trajectories:
                all_rewards.append(traj.reward)
                all_correctness.append(traj.correctness)
                all_lengths.append(traj.num_tokens)
                all_log_probs.append(traj.log_probs.mean().item())

                # Compute REINFORCE pseudo-loss for this trajectory
                # loss = -r * sum_t log p_theta(y_t|h_t)
                # where log p_theta(y_t|h_t) uses the FFN-produced bias
                ffn.train()
                bias_live = ffn(reduced_t).squeeze(-1)

                traj_log_prob = torch.tensor(0.0, device=device)
                for t_idx in range(traj.num_tokens):
                    logits_t = traj.full_logits[t_idx].to(device)
                    raw_logits = logits_t - bias.detach().to(device)
                    biased_logits = raw_logits + bias_live
                    lp = F.log_softmax(biased_logits, dim=-1)
                    traj_log_prob = traj_log_prob + lp[traj.token_ids[t_idx].item()]

                pseudo_loss = pseudo_loss + (-traj.reward * traj_log_prob)

        pseudo_loss = pseudo_loss / (B * N_traj)
        pseudo_loss.backward()

        # Gradient ascent: negate because we minimized -J
        # But optimizer.step() does gradient descent, and our loss is -J,
        # so a standard optimizer.step() actually does ascent on J.
        optimizer.step()

        # Metrics
        mean_reward = float(np.mean(all_rewards))
        entry = {
            "step": step,
            "mean_reward": mean_reward,
            "reward_std": float(np.std(all_rewards)),
            "correctness_rate": float(np.mean(all_correctness)),
            "length_rate": float(np.mean(all_lengths)) / max_gen,
            "mean_gen_length": float(np.mean(all_lengths)),
            "frac_hit_cap": float(np.mean([1.0 if l >= max_gen else 0.0 for l in all_lengths])),
            "mean_log_prob": float(np.mean(all_log_probs)) if all_log_probs else 0.0,
            "param_norm": float(sum(p.norm().item() for p in ffn.parameters())),
            "exported_bias_mean": float(bias.mean()),
            "exported_bias_std": float(bias.std()),
            "exported_bias_max_abs": float(bias.abs().max()),
            "elapsed_s": time.time() - t0,
        }

        # Validation curve
        if val_enable and val_problems and step % val_eval_every == 0:
            from val_evaluator import evaluate_validation
            ffn.eval()
            val_bias = materialize_bias_vector(ffn, reduced_t)
            val_metrics = evaluate_validation(
                model, tokenizer, val_bias, val_problems,
                max_gen_tokens=max_gen, reward_mode=reward_fn,
                max_length=max_gen,
            )
            entry.update(val_metrics)
            log.info(
                f"Step {step} val: correctness={val_metrics['val_correctness']:.4f} "
                f"({val_metrics['val_num_correct']}/{val_metrics['val_total']})"
            )

        metrics_writer.write(entry)

        if plot_writer and step % plot_tex_every == 0:
            plot_writer.update_tex(str(metrics_path), step)
        if plot_writer and step % plot_pdf_every == 0:
            plot_writer.compile_pdf(step)
        if val_enable and val_problems and step % val_eval_every == 0:
            plot_writer.update_tex(str(metrics_path), step)
            plot_writer.compile_pdf(step)

        if step % save_every == 0:
            # Save FFN checkpoint + exported bias
            cp = ckpt_dir / f"checkpoint_step_{step:06d}.pt"
            ffn.eval()
            exported = materialize_bias_vector(ffn, reduced_t)
            torch.save({
                "step": step, "model_state": ffn.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "exported_bias": exported, "reward": mean_reward,
            }, cp)
            # Also save as standard delta checkpoint for eval compatibility
            save_checkpoint(
                cp.with_name(cp.stem + "_delta.pt"),
                step, exported,
                {"step": step, "type": "reinforce_encoder", "reward": mean_reward},
            )
            log.info(f"Step {step}: reward={mean_reward:.4f}")

    metrics_writer.close()

    # Final export
    ffn.eval()
    final_bias = materialize_bias_vector(ffn, reduced_t)
    export_bias_vector(final_bias, str(run_dir / "bias_final.npy"))
    save_checkpoint(
        ckpt_dir / "checkpoint_final.pt", step, final_bias,
        {"step": step, "type": "reinforce_encoder"},
    )
    torch.save(ffn.state_dict(), run_dir / "ffn_final.pt")
    log.info(f"reinforce-encoder complete. Artifacts in {run_dir}")


if __name__ == "__main__":
    main()
