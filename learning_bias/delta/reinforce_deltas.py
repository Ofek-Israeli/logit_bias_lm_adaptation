#!/usr/bin/env python3
"""REINFORCE gradient ascent for a global logit-bias vector delta.

Policy:  p_delta(y_t | h_t) = softmax(logits(h_t) + delta)[y_t]

Gradient estimator:
  (1/BN) sum_i sum_m r(y^{i,m}) sum_t (e_{y_t} - p_delta(.|y_{<t},x_i))

Update: delta <- delta + eta * grad_hat
"""

from __future__ import annotations

import bisect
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
from checkpoint_utils import (
    compute_checkpoint_schedule,
    discover_latest_state,
    prune_checkpoints,
    save_checkpoint,
    save_metadata,
)
from config_loader import (
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    require_designation,
    verify_resume_split_yaml_matches_from_checkpoint,
    verify_resume_split_yaml_matches,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from reinforce_common import center_delta, export_bias_vector, sample_trajectories

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _write_predictions(predictions: list[dict], path) -> None:
    """Write per-problem prediction dicts to a JSONL file."""
    with jsonlines.open(str(path), mode="w") as w:
        for p in predictions:
            w.write(p)


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "reinforce-deltas")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0]
    multi_gpu = len(devices) > 1
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    N_traj = get_int(cfg, "REINFORCE_NUM_TRAJECTORIES", 4)
    lr = get_float(cfg, "REINFORCE_LR", 0.001)
    delta_l2_coef = get_float(cfg, "DELTA_L2_COEF", 0.0)
    B = get_int(cfg, "REINFORCE_BATCH_SIZE", 1)
    num_epochs = get_int(cfg, "REINFORCE_NUM_EPOCHS", 1)
    max_gen = get_int(cfg, "REINFORCE_MAX_GEN_TOKENS", 256)
    temperature = get_float(cfg, "REINFORCE_TEMPERATURE", 1.0)
    top_p = get_float(cfg, "REINFORCE_TOP_P", 1.0)
    top_k = get_int(cfg, "REINFORCE_TOP_K", 0)
    seed = get_int(cfg, "REINFORCE_SEED", 42)
    reward_fn = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    init_mode = get_str(cfg, "REINFORCE_DELTAS_INIT", "zeros")
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    plot_enable = get_bool(cfg, "REINFORCE_PLOT_ENABLE", True)
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Validation & checkpoints config
    num_checkpoints = get_int(cfg, "VAL_NUM_CHECKPOINTS", 5)
    val_enable = get_bool(cfg, "VAL_CURVE_ENABLE", False)
    val_save_best = get_bool(cfg, "VAL_SAVE_BEST", True)
    val_keep_last = get_int(cfg, "VAL_KEEP_LAST", 0)

    raw_vector_enable = get_bool(cfg, "RAW_VECTOR_ENABLE", True)
    encoder_enable = get_bool(cfg, "ENCODER_ENABLE", False)

    cluster_tied = get_bool(cfg, "CLUSTER_TIED", False)
    cluster_map_path = get_str(cfg, "CLUSTER_MAP_PATH", "")
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load training problems
    if split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, "train")
    else:
        test_indices_str = get_str(cfg, "TEST_INDICES")
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems(
            task="minerva_math",
            split="test",
            indices=test_indices,
        )

    log.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    pool = None
    model = None
    if multi_gpu:
        from gpu_worker_pool import GPUWorkerPool
        pool = GPUWorkerPool(devices, model_name, trust_remote)
        log.info(f"Multi-GPU mode: {len(devices)} workers on {devices}")
    else:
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
            val_problems = all_val
            log.info(f"Validation curve: {len(val_problems)} problems, eval at each checkpoint")

    # Cluster-tied setup
    cluster_map_tensor = None
    cluster_sizes = None
    K = 0
    if cluster_tied:
        if not cluster_map_path or not Path(cluster_map_path).exists():
            raise FileNotFoundError(
                f"REINFORCE_CLUSTER_TIED=y but cluster map not found: {cluster_map_path!r}"
            )
        cluster_map_np = np.load(cluster_map_path).astype(np.int64)
        if cluster_map_np.shape[0] < vocab_size:
            raise ValueError(
                f"Cluster map size {cluster_map_np.shape[0]} != vocab_size {vocab_size}"
            )
        if cluster_map_np.shape[0] > vocab_size:
            log.warning(
                "Cluster map has %s entries but tokenizer vocab_size is %s; "
                "trimming cluster map to first vocab_size entries.",
                cluster_map_np.shape[0],
                vocab_size,
            )
            cluster_map_np = cluster_map_np[:vocab_size]
        cluster_map_tensor = torch.from_numpy(cluster_map_np).long()
        K = int(cluster_map_np.max()) + 1
        cluster_sizes = torch.bincount(cluster_map_tensor, minlength=K).float()
        log.info(f"Cluster-tied mode: K={K} clusters from {cluster_map_path}")

    # Initialize parameters
    delta_raw = None
    if encoder_enable:
        delta = torch.zeros(vocab_size, dtype=torch.float32)
        log.info("FFN-in-loop mode: delta will be derived from FFN after setup")
    elif cluster_tied:
        beta = torch.zeros(K, dtype=torch.float32)
        delta = beta[cluster_map_tensor]
        if raw_vector_enable:
            delta_raw = torch.zeros(vocab_size, dtype=torch.float32)
    elif init_mode == "zeros":
        delta = torch.zeros(vocab_size, dtype=torch.float32)
    elif init_mode == "random_small_init":
        delta = torch.randn(vocab_size, dtype=torch.float32) * 0.01
    elif init_mode == "from_file":
        resume = get_str(cfg, "DELTA_RESUME_PATH")
        delta = torch.load(resume, map_location="cpu")["delta"].float()
    else:
        raise ValueError(f"Unknown init mode: {init_mode}")

    resume_run_dir = get_str(cfg, "RESUME_RUN_DIR", "")
    if resume_run_dir and not Path(resume_run_dir).exists():
        raise FileNotFoundError(f"RESUME_RUN_DIR does not exist: {resume_run_dir}")
    if resume_run_dir and Path(resume_run_dir).exists():
        run_dir = Path(resume_run_dir)
        timestamp = run_dir.name
        log.info(f"Resuming into existing run directory: {run_dir}")
        verify_resume_split_yaml_matches(run_dir, split_yaml)
    else:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        run_name = get_str(cfg, "RUN_NAME", "") or "reinforce_deltas"
        run_dir = Path(output_dir) / run_name / timestamp
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = write_config_snapshot(run_dir)
    log.info(f"Saved config snapshot: {config_snapshot}")
    split_snapshot = write_split_yaml_snapshot(run_dir, split_yaml)
    log.info(f"Saved split YAML snapshot: {split_snapshot}")

    metrics_path = run_dir / "metrics_history.jsonl"
    jsonl_mode = "a" if resume_run_dir and Path(resume_run_dir).exists() else "w"
    metrics_writer = jsonlines.open(str(metrics_path), mode=jsonl_mode)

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
    if encoder_enable:
        from encoder_model import TokenBiasFFN, materialize_bias_vector, materialize_bias_vector_differentiable, parse_hidden_dims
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
        enc_weight_decay = get_float(cfg, "ENCODER_WEIGHT_DECAY", 0.0)
        grad_clip_norm = get_float(cfg, "ENCODER_GRAD_CLIP_NORM", 1.0)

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
        ffn_optimizer = OptimizerClass(ffn.parameters(), lr=lr, weight_decay=enc_weight_decay)
        log.info(f"Encoder FFN: {ffn}")
        log.info(f"FFN optimizer: {enc_optimizer_name}, lr={lr} (from REINFORCE_LR), weight_decay={enc_weight_decay}")

    if encoder_enable and ffn is not None:
        delta = materialize_bias_vector(ffn, reduced_t, center=mean_zero).detach()
        log.info(f"FFN-in-loop: initial delta materialized, mean={delta.mean().item():.2e}")

    save_metadata(run_dir / "metadata.json", {
        "model_name": model_name, "vocab_size": vocab_size,
        "N_traj": N_traj, "B": B, "lr": lr, "num_epochs": num_epochs,
        "delta_l2_coef": delta_l2_coef,
        "max_gen": max_gen, "temperature": temperature, "reward_fn": reward_fn,
        "init_mode": init_mode, "seed": seed,
        "encoder_enable": encoder_enable,
        "cluster_tied": cluster_tied, "K": K,
        "cluster_map_path": cluster_map_path,
        "timestamp": timestamp,
    })

    best_val_correctness = -1.0
    cumulative_reward_evals = 0
    start_step = 1

    steps_per_epoch = (len(problems) + B - 1) // B

    total_planned_evals = num_epochs * len(problems) * N_traj
    checkpoint_thresholds = compute_checkpoint_schedule(total_planned_evals, num_checkpoints)

    # ---- Auto-resume from latest state checkpoint ----
    # DELTA_RESUME_PATH with init_mode="from_file" is for seeding, not resuming.
    resume_state_path = ""
    if init_mode != "from_file":
        resume_state_path = get_str(cfg, "DELTA_RESUME_PATH", "")
        if resume_state_path:
            verify_resume_split_yaml_matches_from_checkpoint(resume_state_path, split_yaml)
    if not resume_state_path:
        latest = discover_latest_state(ckpt_dir)
        if latest is not None:
            resume_state_path = str(latest)
            log.info(f"Auto-discovered resume checkpoint: {resume_state_path}")

    if resume_state_path and Path(resume_state_path).exists():
        log.info(f"Resuming from {resume_state_path}")
        ckpt = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        start_step = int(ckpt["step"]) + 1
        cumulative_reward_evals = int(ckpt.get("cumulative_reward_evals", 0))
        best_val_correctness = float(ckpt.get("best_val_correctness", -1.0))
        if encoder_enable and "ffn_state" in ckpt:
            ffn.load_state_dict(ckpt["ffn_state"])
            if "ffn_optimizer_state" in ckpt:
                ffn_optimizer.load_state_dict(ckpt["ffn_optimizer_state"])
            delta = materialize_bias_vector(ffn, reduced_t, center=mean_zero).detach()
        elif cluster_tied:
            if "beta" in ckpt:
                beta = ckpt["beta"].float()
                delta = beta[cluster_map_tensor]
            if raw_vector_enable and "delta_raw" in ckpt:
                delta_raw = ckpt["delta_raw"].float()
        elif "delta" in ckpt:
            delta = ckpt["delta"].float()
        log.info(f"Resumed: start_step={start_step}, "
                 f"cumulative_reward_evals={cumulative_reward_evals}, "
                 f"best_val_correctness={best_val_correctness:.4f}")

    checkpoint_idx = bisect.bisect_right(checkpoint_thresholds, cumulative_reward_evals)
    next_checkpoint_at = (
        checkpoint_thresholds[checkpoint_idx]
        if checkpoint_idx < len(checkpoint_thresholds)
        else float("inf")
    )
    log.info(f"Training: {num_epochs} epochs, {steps_per_epoch} steps/epoch, "
             f"{len(problems)} problems, B={B}")
    log.info(f"Checkpoint schedule: {num_checkpoints} checkpoints at evals "
             f"{checkpoint_thresholds} (total_planned={total_planned_evals})")

    # ---- Validation helper (routes to pool or single-GPU) ----
    from val_evaluator import evaluate_validation

    def _eval_val(bias, problems, collect_preds=False):
        if pool is not None:
            return pool.evaluate_validation_distributed(
                bias, problems, max_gen_tokens=max_gen, reward_mode=reward_fn,
                max_length=max_gen, lambda_correctness=lambda_c,
                lambda_length=lambda_l, collect_predictions=collect_preds,
            )
        return evaluate_validation(
            model, tokenizer, bias, problems,
            max_gen_tokens=max_gen, reward_mode=reward_fn,
            max_length=max_gen, lambda_correctness=lambda_c,
            lambda_length=lambda_l, collect_predictions=collect_preds,
        )

    # ---- Startup validation: baseline (fresh) or resumed checkpoint ----
    if val_enable and val_problems:

        if start_step == 1:
            zero_bias = torch.zeros(vocab_size, dtype=torch.float32)
            baseline_metrics = _eval_val(zero_bias, val_problems, collect_preds=True)
            _write_predictions(baseline_metrics.pop("predictions"), run_dir / "val_predictions_step_0_baseline.jsonl")
            log.info(
                f"Checkpoint 0 baseline: correctness={baseline_metrics['val_correctness']:.4f} "
                f"({baseline_metrics['val_num_correct']}/{baseline_metrics['val_total']})"
            )
            baseline_entry = {"step": 0, "epoch": 0, "cumulative_reward_evals": 0,
                              "checkpoint": 0, "tag": "checkpoint_0_baseline"}
            baseline_entry.update(baseline_metrics)
            _bv = baseline_metrics["val_correctness"]
            _br = baseline_metrics["val_mean_reward"]
            _bl = baseline_metrics["val_mean_gen_length"]
            _bn = baseline_metrics["val_num_correct"]
            _active_suffixes = []
            if cluster_tied:
                _active_suffixes.append("_cluster")
            if encoder_enable:
                _active_suffixes.append("_ffn")
            for _sfx in _active_suffixes:
                baseline_entry[f"val_correctness{_sfx}"] = _bv
                baseline_entry[f"val_mean_reward{_sfx}"] = _br
                baseline_entry[f"val_mean_gen_length{_sfx}"] = _bl
                baseline_entry[f"val_num_correct{_sfx}"] = _bn
            metrics_writer.write(baseline_entry)
            metrics_writer._fp.flush()
        else:
            resumed_bias = delta_raw if (cluster_tied and raw_vector_enable) else delta
            resumed_bias = center_delta(resumed_bias) if mean_zero else resumed_bias
            resumed_metrics = _eval_val(resumed_bias, val_problems, collect_preds=True)
            resumed_step = start_step - 1
            _write_predictions(resumed_metrics.pop("predictions"), run_dir / f"val_predictions_step_{resumed_step}_resumed.jsonl")
            log.info(
                f"Step {resumed_step} val (resumed raw): "
                f"correctness={resumed_metrics['val_correctness']:.4f} "
                f"({resumed_metrics['val_num_correct']}/{resumed_metrics['val_total']})"
            )

    t0 = time.time()
    step = 0

    for epoch in range(1, num_epochs + 1):
        epoch_problems = list(problems)
        random.shuffle(epoch_problems)

        pbar = tqdm(range(steps_per_epoch), desc=f"epoch {epoch}/{num_epochs}")
        for step_in_epoch in pbar:
            step += 1
            if step < start_step:
                continue
            start = step_in_epoch * B
            batch_problems = epoch_problems[start : start + B]
            if not batch_problems:
                break

            grad_accum = torch.zeros(vocab_size, dtype=torch.float64)

            all_rewards = []
            all_correctness = []
            all_lengths = []
            all_log_probs = []

            # Materialize effective delta
            delta_diff = None
            delta_diff_l2 = None
            if encoder_enable:
                ffn.train()
                delta_diff = materialize_bias_vector_differentiable(ffn, reduced_t, center=mean_zero)
                if delta_l2_coef > 0:
                    # FFN class L2 is defined on raw FFN outputs over all vocab tokens.
                    delta_diff_l2 = materialize_bias_vector_differentiable(ffn, reduced_t, center=False)
                effective_delta = delta_diff.detach().cpu()
            else:
                effective_delta = center_delta(delta) if mean_zero else delta

            if pool is not None:
                pool_results = pool.sample_trajectories_distributed(
                    batch_problems, effective_delta,
                    N_traj, max_gen, temperature, top_p, top_k,
                    reward_fn, max_gen, lambda_c, lambda_l,
                )
                for pr in pool_results:
                    cumulative_reward_evals += pr["num_trajs"]
                    grad_accum += pr["grad_contrib"]
                    for ts in pr["traj_summaries"]:
                        all_rewards.append(ts["reward"])
                        all_correctness.append(ts["correctness"])
                        all_lengths.append(ts["num_tokens"])
                        all_log_probs.append(ts["mean_log_prob"])
            else:
                effective_delta_dev = effective_delta.to(device)
                for problem in batch_problems:
                    prompt_text = build_prompt(problem["problem"], problem)
                    stop_strings = get_stop_strings_for_prompt(prompt_text, problem)
                    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
                    trajs = sample_trajectories(
                        model, tokenizer, prompt_ids, effective_delta_dev,
                        N_traj, max_gen, temperature, top_p, top_k,
                        problem["solution"], reward_fn, max_gen,
                        lambda_c, lambda_l,
                        stop_strings=stop_strings,
                        problem=problem,
                    )
                    cumulative_reward_evals += len(trajs)

                    for traj in trajs:
                        all_rewards.append(traj.reward)
                        all_correctness.append(traj.correctness)
                        all_lengths.append(traj.num_tokens)
                        all_log_probs.append(traj.log_probs.mean().item())

                        logits_stack = torch.stack(traj.full_logits)  # [T, V]
                        p_all = F.softmax(logits_stack, dim=-1).double()  # [T, V]
                        e_all = torch.zeros(traj.num_tokens, vocab_size, dtype=torch.float64)
                        e_all[torch.arange(traj.num_tokens), traj.token_ids[:traj.num_tokens].long()] = 1.0
                        grad_accum += traj.reward * (e_all - p_all.cpu()).sum(dim=0)

            # Average over B*N
            grad_accum /= len(batch_problems) * N_traj

            # Parameter update
            l2_penalty = 0.0
            if encoder_enable:
                ffn_optimizer.zero_grad()
                grad_for_delta = grad_accum.float().to(device)
                delta_diff.backward(gradient=grad_for_delta)
                if delta_l2_coef > 0 and delta_diff_l2 is not None:
                    l2_penalty = float(torch.sum(delta_diff_l2.detach() ** 2).item())
                    l2_grad = (-2.0 * delta_l2_coef) * delta_diff_l2.detach()
                    delta_diff_l2.backward(gradient=l2_grad)
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(ffn.parameters(), grad_clip_norm)
                ffn_optimizer.step()
                delta = materialize_bias_vector(ffn, reduced_t, center=mean_zero).detach()
            elif cluster_tied:
                if mean_zero:
                    grad_accum -= grad_accum.mean()
                grad_beta = torch.zeros(K, dtype=torch.float64)
                grad_beta.scatter_add_(0, cluster_map_tensor.long(), grad_accum)
                if delta_l2_coef > 0:
                    l2_penalty = float(torch.sum(cluster_sizes * (beta ** 2)).item())
                    grad_beta -= (2.0 * delta_l2_coef) * (cluster_sizes.double() * beta.double())
                beta += lr * grad_beta.float()
                delta = beta[cluster_map_tensor]
                if raw_vector_enable:
                    grad_delta_raw = grad_accum
                    if delta_l2_coef > 0:
                        l2_penalty += float(torch.sum(delta_raw ** 2).item())
                        grad_delta_raw = grad_delta_raw - (2.0 * delta_l2_coef) * delta_raw.double()
                    delta_raw += lr * grad_delta_raw.float()
            else:
                if mean_zero:
                    grad_accum -= grad_accum.mean()
                grad_delta = grad_accum
                if delta_l2_coef > 0:
                    l2_penalty = float(torch.sum(delta ** 2).item())
                    grad_delta = grad_delta - (2.0 * delta_l2_coef) * delta.double()
                delta += lr * grad_delta.float()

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
                "epoch": epoch,
                "cumulative_reward_evals": cumulative_reward_evals,
                "mean_reward": mean_reward,
                "reward_std": std_reward,
                "correctness_rate": correctness_rate,
                "length_rate": length_rate,
                "mean_gen_length": mean_gen_length,
                "frac_hit_cap": frac_hit_cap,
                "mean_log_prob": float(np.mean(all_log_probs)) if all_log_probs else 0.0,
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "param_norm": float(torch.norm(beta if cluster_tied else delta)),
                "max_abs_param": float(torch.max(torch.abs(beta if cluster_tied else delta))),
                "delta_l2_coef": delta_l2_coef,
                "l2_penalty": l2_penalty,
                "elapsed_s": time.time() - t0,
            }
            if cluster_tied:
                entry["beta_norm"] = float(torch.norm(beta))
                entry["beta_max_abs"] = float(torch.max(torch.abs(beta)))
            if cluster_tied and raw_vector_enable:
                entry["delta_raw_norm"] = float(torch.norm(delta_raw))
                entry["delta_raw_max_abs"] = float(torch.max(torch.abs(delta_raw)))

            metrics_writer.write(entry)
            metrics_writer._fp.flush()

            # Checkpoint + FFN training + validation (by cumulative evals)
            if cumulative_reward_evals >= next_checkpoint_at:
                evals_tag = cumulative_reward_evals
                cp = ckpt_dir / f"checkpoint_evals_{evals_tag:08d}.pt"
                cp_meta = {"step": step, "epoch": epoch,
                           "cumulative_reward_evals": evals_tag,
                           "reward": mean_reward, "cluster_tied": cluster_tied,
                           "reward_mode": reward_fn,
                           "lambda_correctness": lambda_c,
                           "lambda_length": lambda_l,
                           "max_length": max_gen}
                if cluster_tied:
                    cp_meta["K"] = K
                    cp_meta["cluster_map_path"] = cluster_map_path
                save_checkpoint(cp, step, delta, cp_meta)
                if cluster_tied:
                    torch.save({"step": step, "epoch": epoch,
                                "cumulative_reward_evals": evals_tag,
                                "beta": beta, "K": K},
                               ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_beta.pt")
                if cluster_tied and raw_vector_enable:
                    torch.save({"step": step, "epoch": epoch,
                                "cumulative_reward_evals": evals_tag,
                                "delta_raw": delta_raw},
                               ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_raw.pt")
                state_dict = {
                    "step": step, "epoch": epoch,
                    "cumulative_reward_evals": evals_tag,
                    "best_val_correctness": best_val_correctness,
                }
                if encoder_enable:
                    state_dict["ffn_state"] = ffn.state_dict()
                    state_dict["ffn_optimizer_state"] = ffn_optimizer.state_dict()
                    state_dict["delta"] = delta
                elif cluster_tied:
                    state_dict["beta"] = beta
                    state_dict["K"] = K
                    if raw_vector_enable:
                        state_dict["delta_raw"] = delta_raw
                else:
                    state_dict["delta"] = delta
                torch.save(state_dict,
                           ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_state.pt")
                log.info(f"Step {step} (evals={evals_tag}): reward={mean_reward:.4f}, "
                         f"correctness={correctness_rate:.4f}")

                ffn_delta_tensor = None
                if encoder_enable and ffn is not None:
                    ffn.eval()
                    ffn_delta_tensor = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
                    ffn_cp = ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_ffn.pt"
                    torch.save({
                        "step": step, "epoch": epoch,
                        "cumulative_reward_evals": evals_tag,
                        "model_state": ffn.state_dict(),
                        "ffn_delta": ffn_delta_tensor,
                    }, ffn_cp)
                    log.info(f"  FFN checkpoint saved")

                if val_enable and val_problems:

                    best_candidate_correctness = -1.0
                    val_entry = {"step": step, "epoch": epoch,
                                 "cumulative_reward_evals": evals_tag}

                    if raw_vector_enable:
                        raw_bias = delta_raw if cluster_tied else delta
                        raw_bias = center_delta(raw_bias) if mean_zero else raw_bias
                        val_metrics = _eval_val(raw_bias, val_problems, collect_preds=True)
                        _write_predictions(val_metrics.pop("predictions"), run_dir / f"val_predictions_step_{step}_raw.jsonl")
                        val_entry.update(val_metrics)
                        best_candidate_correctness = val_metrics["val_correctness"]
                        log.info(
                            f"Step {step} val (raw): correctness={val_metrics['val_correctness']:.4f} "
                            f"({val_metrics['val_num_correct']}/{val_metrics['val_total']})"
                        )

                    if cluster_tied:
                        cluster_bias = center_delta(delta) if mean_zero else delta
                        val_metrics_cluster = _eval_val(cluster_bias, val_problems, collect_preds=True)
                        _write_predictions(val_metrics_cluster.pop("predictions"), run_dir / f"val_predictions_step_{step}_cluster.jsonl")
                        val_entry["val_correctness_cluster"] = val_metrics_cluster["val_correctness"]
                        val_entry["val_mean_reward_cluster"] = val_metrics_cluster["val_mean_reward"]
                        val_entry["val_mean_gen_length_cluster"] = val_metrics_cluster["val_mean_gen_length"]
                        val_entry["val_num_correct_cluster"] = val_metrics_cluster["val_num_correct"]
                        best_candidate_correctness = max(best_candidate_correctness, val_metrics_cluster["val_correctness"])
                        log.info(
                            f"Step {step} val (cluster): correctness={val_metrics_cluster['val_correctness']:.4f} "
                            f"({val_metrics_cluster['val_num_correct']}/{val_metrics_cluster['val_total']})"
                        )

                    if val_save_best and best_candidate_correctness > best_val_correctness:
                        best_val_correctness = best_candidate_correctness
                        best_meta = {"step": step, "epoch": epoch,
                                     "cumulative_reward_evals": evals_tag,
                                     "val_correctness": best_val_correctness,
                                     "reward_mode": reward_fn,
                                     "lambda_correctness": lambda_c,
                                     "lambda_length": lambda_l,
                                     "max_length": max_gen}
                        if cluster_tied:
                            best_meta["K"] = K
                            best_meta["cluster_map_path"] = cluster_map_path
                        save_checkpoint(
                            ckpt_dir / "checkpoint_best.pt", step, delta, best_meta,
                        )
                        if cluster_tied:
                            torch.save({"step": step, "epoch": epoch,
                                        "cumulative_reward_evals": evals_tag,
                                        "beta": beta, "K": K},
                                       ckpt_dir / "checkpoint_best_beta.pt")
                        if cluster_tied and raw_vector_enable:
                            torch.save({"step": step, "epoch": epoch,
                                        "cumulative_reward_evals": evals_tag,
                                        "delta_raw": delta_raw},
                                       ckpt_dir / "checkpoint_best_raw.pt")
                        log.info(f"New best checkpoint (evals={evals_tag}, val_correctness={best_val_correctness:.4f})")

                    if encoder_enable and ffn_delta_tensor is not None:
                        val_metrics_ffn = _eval_val(ffn_delta_tensor, val_problems, collect_preds=True)
                        _write_predictions(val_metrics_ffn.pop("predictions"), run_dir / f"val_predictions_step_{step}_ffn.jsonl")
                        val_entry["val_correctness_ffn"] = val_metrics_ffn["val_correctness"]
                        val_entry["val_mean_reward_ffn"] = val_metrics_ffn["val_mean_reward"]
                        val_entry["val_mean_gen_length_ffn"] = val_metrics_ffn["val_mean_gen_length"]
                        val_entry["val_num_correct_ffn"] = val_metrics_ffn["val_num_correct"]
                        log.info(
                            f"Step {step} val (FFN): correctness={val_metrics_ffn['val_correctness']:.4f} "
                            f"({val_metrics_ffn['val_num_correct']}/{val_metrics_ffn['val_total']})"
                        )

                    metrics_writer.write(val_entry)
                    metrics_writer._fp.flush()

                    if plot_writer:
                        plot_writer.update_tex(str(metrics_path), step)
                        plot_writer.compile_pdf(step)

                    # Re-save state with updated best_val_correctness
                    state_dict["best_val_correctness"] = best_val_correctness
                    torch.save(state_dict,
                               ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_state.pt")

                if val_keep_last > 0:
                    prune_checkpoints(ckpt_dir, val_keep_last)

                checkpoint_idx += 1
                next_checkpoint_at = (
                    checkpoint_thresholds[checkpoint_idx]
                    if checkpoint_idx < len(checkpoint_thresholds)
                    else float("inf")
                )

    # Final
    metrics_writer.close()
    final_path = ckpt_dir / "checkpoint_final.pt"
    final_meta = {"step": step, "epoch": num_epochs,
                  "cumulative_reward_evals": cumulative_reward_evals,
                  "cluster_tied": cluster_tied}
    if cluster_tied:
        final_meta["K"] = K
        final_meta["cluster_map_path"] = cluster_map_path
    save_checkpoint(final_path, step, delta, final_meta)
    export_bias_vector(delta, str(run_dir / "delta_final.npy"))
    if cluster_tied:
        torch.save({"step": step, "epoch": num_epochs,
                    "cumulative_reward_evals": cumulative_reward_evals,
                    "beta": beta, "K": K},
                   ckpt_dir / "checkpoint_final_beta.pt")
    if cluster_tied and raw_vector_enable:
        torch.save({"step": step, "epoch": num_epochs,
                    "cumulative_reward_evals": cumulative_reward_evals,
                    "delta_raw": delta_raw},
                   ckpt_dir / "checkpoint_final_raw.pt")
        export_bias_vector(delta_raw, str(run_dir / "delta_raw_final.npy"))
    if pool is not None:
        pool.shutdown()

    log.info(f"reinforce-deltas complete ({num_epochs} epochs, {step} steps, "
             f"{cumulative_reward_evals} evals). Artifacts in {run_dir}")


if __name__ == "__main__":
    main()
