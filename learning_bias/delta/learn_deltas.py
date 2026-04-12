#!/usr/bin/env python3
"""Full-vocabulary Monte Carlo delta estimation for MATH.

Implements the estimator:
  delta_hat[a] = (1/tau) * (1/sum_i T_i)
                 * sum_i sum_{t=1}^{T_i} (1/M) sum_{m=1}^{M} r(h_{i,t}, a, y_{>t}^{i,t,m})

When ENCODER_ENABLE=y, the FFN is trained on the raw deltas at each checkpoint
and both raw-delta and FFN-delta validation metrics are logged.
"""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonlines
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
import bisect

from checkpoint_utils import (
    compute_checkpoint_schedule,
    discover_latest_variant,
    discover_latest_state,
    prune_checkpoints,
    save_checkpoint,
    save_metadata,
)
from config_loader import (
    get_designation,
    get_delta_logz_estimator_mode,
    get_delta_logz_pipeline_mode,
    get_encoder_c_min,
    get_encoder_target_space,
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    verify_resume_split_yaml_matches_from_checkpoint,
    verify_resume_split_yaml_matches,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from dataset_artifacts import (
    CounterfactualExample,
    accumulate_raw_stats_from_examples,
    read_examples_jsonl,
)
from model_load_utils import load_causal_lm
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from reinforce_common import center_delta
from reward import SUPPORTED_REWARD_MODES, compute_reward
from z_pipeline import center_logz_to_delta, materialize_z_raw, reward_to_z, z_to_logz
from ffn_targets import build_ffn_targets, ffn_output_to_delta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _cluster_aggregate(scaled: np.ndarray, cluster_map: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-token scaled estimates to cluster betas; expand back to delta."""
    beta = np.zeros(K, dtype=np.float64)
    for k in range(K):
        mask = cluster_map == k
        if mask.any():
            beta[k] = np.mean(scaled[mask])
    delta = beta[cluster_map]
    return beta, delta


def _write_predictions(predictions: list[dict], path) -> None:
    """Write per-problem prediction dicts to a JSONL file."""
    with jsonlines.open(str(path), mode="w") as w:
        for p in predictions:
            w.write(p)


def _validate_and_filter_examples_for_required_prompts(
    examples: list[CounterfactualExample],
    required_prompt_to_indices: dict[str, list[int]],
) -> list[CounterfactualExample]:
    """Validate YAML->dataset coverage and keep only requested prompts.

    Coverage rule:
      - Error when any required prompt has zero rows in *examples*.
      - Extra prompts in *examples* are allowed and will be ignored.
    """
    if not required_prompt_to_indices:
        return examples

    present_prompts = {str(ex.prompt_text) for ex in examples}
    missing_prompts: list[str] = [
        prompt for prompt in required_prompt_to_indices.keys() if prompt not in present_prompts
    ]
    if missing_prompts:
        sample_lines: list[str] = []
        for prompt in missing_prompts[:5]:
            indices = required_prompt_to_indices.get(prompt, [])
            idx_text = ",".join(str(i) for i in indices[:3]) if indices else "?"
            preview = prompt.replace("\n", " ").strip()[:80]
            sample_lines.append(f"idx={idx_text} prompt={preview!r}")
        sample_text = "; ".join(sample_lines)
        raise ValueError(
            "Mismatch between SPLIT_YAML_PATH train subset and DELTA_DATASET_EXAMPLES_PATH: "
            f"{len(missing_prompts)} train prompts are missing from dataset rows. "
            f"Examples: {sample_text}"
        )

    required_prompts = set(required_prompt_to_indices.keys())
    return [ex for ex in examples if str(ex.prompt_text) in required_prompts]


def _train_ffn_to_convergence(
    ffn, optimizer, reduced_t, targets_t, visited_mask, device,
    max_epochs: int, convergence_threshold: float, delta_l2_coef: float = 0.0,
) -> float:
    """Train FFN on visited tokens only until convergence. Returns final loss."""
    ffn.train()
    final_loss = float("inf")
    n_visited = visited_mask.sum().item()
    if n_visited == 0:
        return final_loss
    for _ in range(max_epochs):
        pred = ffn(reduced_t).squeeze(-1)
        diff_sq = (pred - targets_t) ** 2
        mse_loss = (diff_sq * visited_mask).sum() / n_visited
        # FFN class regularization: sum_i FFN(embed_i)^2 over vocabulary.
        l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
        loss = mse_loss + (delta_l2_coef * l2_loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss < convergence_threshold:
            break
    return final_loss


def _build_ffn_resume_config(
    *,
    input_dim: int,
    hidden_dims: list[int],
    activation: str,
    dropout: float,
    use_layernorm: bool,
) -> dict[str, Any]:
    """Return a compact FFN config payload stored in checkpoint metadata."""
    return {
        "input_dim": int(input_dim),
        "hidden_dims": [int(x) for x in hidden_dims],
        "activation": str(activation),
        "dropout": float(dropout),
        "use_layernorm": bool(use_layernorm),
    }


def _try_warmstart_ffn(
    *,
    ckpt_path: Path | None,
    ffn,
    optimizer,
    expected_config: dict[str, Any],
    label: str,
) -> bool:
    """Warm-start FFN when checkpoint config is compatible.

    Returns True when weights were restored, False when reinitialized.
    """
    if ckpt_path is None:
        log.info(f"Resume ({label}): no prior FFN checkpoint found; starting with fresh FFN")
        return False

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        log.warning(f"Resume ({label}): invalid FFN checkpoint format at {ckpt_path}; reinitializing")
        return False

    saved_cfg = payload.get("ffn_config")
    if isinstance(saved_cfg, dict):
        for key in ("input_dim", "hidden_dims", "activation", "dropout", "use_layernorm"):
            if saved_cfg.get(key) != expected_config.get(key):
                log.info(
                    f"Resume ({label}): FFN config changed ({key}: "
                    f"{saved_cfg.get(key)!r} -> {expected_config.get(key)!r}); reinitializing"
                )
                return False

    try:
        ffn.load_state_dict(payload["model_state"], strict=True)
    except Exception as exc:
        log.info(f"Resume ({label}): FFN checkpoint incompatible ({exc}); reinitializing")
        return False

    if optimizer is not None and isinstance(payload.get("optimizer_state"), dict):
        try:
            optimizer.load_state_dict(payload["optimizer_state"])
        except Exception as exc:
            log.warning(f"Resume ({label}): failed to load optimizer state ({exc}); continuing without it")

    log.info(f"Resume ({label}): warm-started FFN from {ckpt_path.name}")
    return True


def main() -> None:
    cfg = load_config()
    designation = get_designation(cfg)
    file_driven_mode = designation == "learn-deltas-from-dataset"
    if designation not in {"learn-deltas", "learn-deltas-from-dataset"}:
        raise ValueError(
            "learn_deltas.py requires designation 'learn-deltas' or "
            f"'learn-deltas-from-dataset', but config has {designation!r}."
        )

    tau = get_float(cfg, "DELTA_TAU", 1.0)
    num_sampled_pos = get_int(cfg, "DELTA_NUM_SAMPLED_POSITIONS", 2)
    num_candidate_tok = get_int(cfg, "DELTA_NUM_CANDIDATE_TOKENS", 0)
    M = get_int(cfg, "DELTA_NUM_CONTINUATIONS", 1)
    cont_batch_size = get_int(cfg, "DELTA_CONTINUATION_BATCH_SIZE", 8)
    traj_batch_size = get_int(cfg, "DELTA_TRAJ_BATCH_SIZE", 4)
    continuation_temp = get_float(cfg, "REINFORCE_TEMPERATURE", 1.0)
    reward_mode = get_reward_mode(cfg)
    delta_l2_coef = get_float(cfg, "DELTA_L2_COEF", 0.0)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    seed = get_int(cfg, "DELTA_SEED", 42)
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    compute_device = devices[0] if devices else "cuda:0"
    multi_gpu = len(devices) > 1
    delta_model_device_map = get_str(cfg, "DELTA_MODEL_DEVICE_MAP", "").strip()
    use_worker_pool = multi_gpu and not delta_model_device_map
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    num_checkpoints = get_int(cfg, "VAL_NUM_CHECKPOINTS", 5)
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    num_epochs = get_int(cfg, "DELTA_NUM_EPOCHS", 1)
    resume_path = get_str(cfg, "DELTA_RESUME_PATH", "")
    resume_run_dir = get_str(cfg, "RESUME_RUN_DIR", "").strip()
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")
    dataset_examples_path_cfg = get_str(cfg, "DELTA_DATASET_EXAMPLES_PATH", "").strip()

    val_enable = get_bool(cfg, "VAL_CURVE_ENABLE", False)
    val_save_best = get_bool(cfg, "VAL_SAVE_BEST", True)
    val_keep_last = get_int(cfg, "VAL_KEEP_LAST", 0)

    raw_vector_enable = get_bool(cfg, "RAW_VECTOR_ENABLE", True)
    encoder_enable = get_bool(cfg, "ENCODER_ENABLE", False)
    cluster_tied = get_bool(cfg, "CLUSTER_TIED", False)
    cluster_map_path = get_str(cfg, "CLUSTER_MAP_PATH", "")
    q_enable = get_bool(cfg, "DELTA_Q_ENABLE", True)
    logz_enable = get_bool(cfg, "DELTA_LOGZ_ENABLE", False)
    logz_estimator_mode = get_delta_logz_estimator_mode(cfg)
    pipeline_mode = get_delta_logz_pipeline_mode(cfg)
    encoder_target_space = get_encoder_target_space(cfg)
    encoder_c_min = get_encoder_c_min(cfg)
    dataset_materialize_enable = get_bool(cfg, "DELTA_DATASET_MATERIALIZE_ENABLE", False)
    dataset_output_dir = get_str(cfg, "DELTA_DATASET_OUTPUT_DIR", "").strip()
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)

    if tau <= 0:
        raise ValueError(f"DELTA_TAU must be > 0, got {tau}")
    if num_sampled_pos < 0:
        raise ValueError(f"DELTA_NUM_SAMPLED_POSITIONS must be >= 0, got {num_sampled_pos}")
    if M < 1:
        raise ValueError(f"DELTA_NUM_CONTINUATIONS must be >= 1, got {M}")
    if reward_mode not in SUPPORTED_REWARD_MODES:
        raise ValueError(f"Unsupported reward mode: {reward_mode}")
    if max_length <= 0:
        raise ValueError(f"DELTA_MAX_LENGTH must be > 0, got {max_length}")
    if not q_enable and not logz_enable:
        raise ValueError("At least one of DELTA_Q_ENABLE and DELTA_LOGZ_ENABLE must be set")
    if logz_estimator_mode not in {"original", "delta_bias_corrected"}:
        raise ValueError(f"Unsupported DELTA_LOGZ estimator mode: {logz_estimator_mode!r}")
    if resume_path and not Path(resume_path).exists():
        raise FileNotFoundError(f"DELTA_RESUME_PATH does not exist: {resume_path}")
    if resume_path and not file_driven_mode:
        verify_resume_split_yaml_matches_from_checkpoint(resume_path, split_yaml)
    if resume_run_dir and not Path(resume_run_dir).exists():
        raise FileNotFoundError(f"RESUME_RUN_DIR does not exist: {resume_run_dir}")

    # Load training problems for online mode only.
    problems: list[dict]
    if file_driven_mode:
        problems = []
    elif split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, "train")
    else:
        test_indices_str = get_str(cfg, "TEST_INDICES")
        if not test_indices_str:
            raise ValueError(
                "No SPLIT_YAML_PATH and TEST_INDICES is empty; "
                "one is required for learn-deltas."
            )
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems(
            task="minerva_math",
            split="test",
            indices=test_indices,
        )

    N = len(problems)
    V_label = num_candidate_tok if num_candidate_tok > 0 else "all"
    pos_label = num_sampled_pos if num_sampled_pos > 0 else "all"
    log.info(
        f"N={N} prompts, positions/prompt={pos_label}, "
        f"candidate_tokens={V_label}, M={M} continuations, tau={tau}"
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    log.info(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    model = None
    pool = None
    need_runtime_model = (not file_driven_mode) or val_enable
    if not need_runtime_model:
        use_worker_pool = False
        log.info("File-driven mode with validation disabled: skipping model load")
    elif use_worker_pool:
        from learn_delta_worker_pool import LearnDeltaWorkerPool

        pool = LearnDeltaWorkerPool(devices, model_name, trust_remote)
        log.info(f"Multi-GPU mode (learn-deltas): {len(devices)} workers on {devices}")
    else:
        model_device_map = delta_model_device_map or compute_device
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch.float16,
            device_map=model_device_map,
        )
        model.eval()
    vocab_size = tokenizer.vocab_size
    token_weight = (vocab_size / num_candidate_tok) if (0 < num_candidate_tok < vocab_size) else 1.0
    log.info(f"Vocabulary size: {vocab_size}")

    # Cluster-tied setup
    cluster_map_np = None
    K = 0
    if cluster_tied:
        if not cluster_map_path or not Path(cluster_map_path).exists():
            raise FileNotFoundError(
                f"CLUSTER_TIED=y but cluster map not found: {cluster_map_path!r}"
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
        K = int(cluster_map_np.max()) + 1
        log.info(f"Cluster-tied mode: K={K} clusters from {cluster_map_path}")

    gen_config_traj = GenerationConfig(
        max_new_tokens=max_length, do_sample=False, temperature=1.0,
    )
    gen_config_cont = GenerationConfig(
        max_new_tokens=max_length, do_sample=True, temperature=continuation_temp,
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
            val_problems = all_val
            log.info(f"Validation curve: {len(val_problems)} problems, eval at each checkpoint")

    # Setup output
    resume_existing_run = bool(resume_run_dir and Path(resume_run_dir).exists())
    if resume_existing_run:
        run_dir = Path(resume_run_dir)
        timestamp = run_dir.name
        log.info(f"Resuming into existing run directory: {run_dir}")
        if split_yaml and not file_driven_mode:
            verify_resume_split_yaml_matches(run_dir, split_yaml)
    else:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        run_name = get_str(cfg, "RUN_NAME", "") or "learn_deltas"
        run_dir = Path(output_dir) / run_name / timestamp
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = write_config_snapshot(run_dir)
    log.info(f"Saved config snapshot: {config_snapshot}")
    if split_yaml and Path(split_yaml).exists():
        split_snapshot = write_split_yaml_snapshot(run_dir, split_yaml)
        log.info(f"Saved split YAML snapshot: {split_snapshot}")

    # Encoder setup (if enabled and the corresponding estimator is on)
    ffn = None
    ffn_optimizer = None
    ffn_resume_config = None
    reduced_t = None
    if encoder_enable and (q_enable or logz_enable):
        from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
        from pca_embeddings import extract_and_reduce

        pca_enable = get_bool(cfg, "ENCODER_PCA_ENABLE", True)
        pca_dim = get_int(cfg, "ENCODER_PCA_DIM", 128)
        pca_whiten = get_bool(cfg, "ENCODER_PCA_WHITEN", False)
        pca_seed = get_int(cfg, "ENCODER_PCA_RANDOM_STATE", 42)
        hidden_dims_str = get_str(cfg, "ENCODER_FFN_HIDDEN_DIMS", "256,64")
        activation = get_str(cfg, "ENCODER_FFN_ACTIVATION", "ReLU")
        dropout = get_float(cfg, "ENCODER_FFN_DROPOUT", 0.0)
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
        reduced_t = torch.from_numpy(reduced).float().to(compute_device)
        log.info(f"Embeddings truncated to vocab_size={vocab_size}, input_dim={input_dim}")

        hidden_dims = parse_hidden_dims(hidden_dims_str)
        ffn_resume_config = _build_ffn_resume_config(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
            use_layernorm=use_layernorm,
        )
        if q_enable:
            ffn = TokenBiasFFN(input_dim, hidden_dims, activation, dropout, use_layernorm).to(compute_device)
            OptimizerClass = getattr(torch.optim, enc_optimizer_name)
            ffn_optimizer = OptimizerClass(ffn.parameters(), lr=enc_lr, weight_decay=enc_weight_decay)
            log.info(f"Encoder FFN (Q): {ffn}")

    ffn_logz = None
    ffn_logz_optimizer = None
    if encoder_enable and logz_enable and reduced_t is not None:
        from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
        hidden_dims = parse_hidden_dims(hidden_dims_str)
        ffn_logz = TokenBiasFFN(input_dim, hidden_dims, activation, dropout, use_layernorm).to(compute_device)
        OptimizerClass = getattr(torch.optim, enc_optimizer_name)
        ffn_logz_optimizer = OptimizerClass(ffn_logz.parameters(), lr=enc_lr, weight_decay=enc_weight_decay)
        log.info(f"Encoder FFN (logZ): {ffn_logz}")

    meta = {
        "tau": tau, "N": N,
        "num_sampled_positions": num_sampled_pos,
        "num_candidate_tokens": num_candidate_tok,
        "M": M, "continuation_temperature": continuation_temp,
        "vocab_size": vocab_size, "reward_mode": reward_mode,
        "delta_l2_coef": delta_l2_coef,
        "max_length": max_length, "seed": seed,
        "model_name": model_name,
        "devices": devices,
        "multi_gpu": multi_gpu,
        "delta_model_device_map": delta_model_device_map,
        "use_worker_pool": use_worker_pool,
        "raw_vector_enable": raw_vector_enable, "encoder_enable": encoder_enable,
        "cluster_tied": cluster_tied, "K": K, "cluster_map_path": cluster_map_path,
        "q_enable": q_enable, "logz_enable": logz_enable, "timestamp": timestamp,
        "logz_estimator_mode": logz_estimator_mode,
        "pipeline_mode": pipeline_mode,
        "z_exp_formula": "exp_r_over_tau",
        "paper_faithful_mode": True,
        "value_domain": "delta",
        "delta_logz_domain": "delta",
        "ffn_target_space": encoder_target_space,
        "schema_version": "paper_logz_v1",
    }
    save_metadata(run_dir / "metadata.json", meta)

    from plot_writer import PlotWriter
    plot_dir = run_dir / "plots"
    pdflatex = get_str(cfg, "REINFORCE_PDFLATEX_BIN", "pdflatex") or "pdflatex"
    plot_writer = PlotWriter(str(plot_dir), pdflatex)

    best_val_correctness = -1.0

    pos_per_step = num_sampled_pos if num_sampled_pos > 0 else max_length
    tok_per_pos = num_candidate_tok if num_candidate_tok > 0 else vocab_size
    total_planned_evals = num_epochs * N * pos_per_step * tok_per_pos * M
    checkpoint_thresholds = compute_checkpoint_schedule(total_planned_evals, num_checkpoints)
    log.info(f"Training: {num_epochs} epochs, {N} problems/epoch")
    log.info(f"Checkpoint schedule: {num_checkpoints} checkpoints at evals "
             f"{checkpoint_thresholds} (total_planned={total_planned_evals})")

    # Validation helper (routes to worker pool or single model)
    from val_evaluator import evaluate_validation

    def _eval_val(bias, problems, collect_preds=False):
        if pool is not None:
            return pool.evaluate_validation_distributed(
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                collect_predictions=collect_preds,
            )
        return evaluate_validation(
            model,
            tokenizer,
            bias,
            problems,
            max_gen_tokens=max_length,
            reward_mode=reward_mode,
            max_length=max_length,
            lambda_correctness=lambda_c,
            lambda_length=lambda_l,
            collect_predictions=collect_preds,
        )

    # Accumulator for the estimator: numerator[a] and total_T
    numerator = np.zeros(vocab_size, dtype=np.float64) if q_enable else None
    sum_z = np.zeros(vocab_size, dtype=np.float64) if logz_enable else None
    count_z = np.zeros(vocab_size, dtype=np.float64) if logz_enable else None
    visited = np.zeros(vocab_size, dtype=np.bool_)
    total_T = 0
    cumulative_reward_evals = 0
    start_step = 1

    # Auto-discover latest state checkpoint when no explicit path is set.
    # Resume contract: estimator accumulators must continue exactly from a
    # state checkpoint; model-class outputs may follow current config.
    if not resume_path:
        latest = discover_latest_state(ckpt_dir)
        if latest is not None:
            resume_path = str(latest)
            log.info(f"Auto-discovered resume checkpoint: {resume_path}")
        elif resume_existing_run:
            raise FileNotFoundError(
                "RESUME_RUN_DIR is set but no checkpoint_evals_*_state.pt was found. "
                "Set DELTA_RESUME_PATH explicitly or ensure the run has state checkpoints."
            )

    if resume_path and Path(resume_path).exists():
        log.info(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        total_T = int(ckpt["total_T"])
        visited = ckpt["visited"].copy() if isinstance(ckpt["visited"], np.ndarray) else np.ones(vocab_size, dtype=np.bool_)
        start_step = int(ckpt["step"]) + 1
        if q_enable:
            if "numerator" in ckpt:
                numerator = ckpt["numerator"].copy() if isinstance(ckpt["numerator"], np.ndarray) else ckpt["numerator"]
            else:
                log.warning("Resuming with DELTA_Q_ENABLE=y but state file has no numerator; starting Q from zeros")
                numerator = np.zeros(vocab_size, dtype=np.float64)
        if logz_enable:
            if "sum_z" in ckpt and "count_z" in ckpt:
                sum_z = ckpt["sum_z"].copy() if isinstance(ckpt["sum_z"], np.ndarray) else ckpt["sum_z"]
                count_z = ckpt["count_z"].copy() if isinstance(ckpt["count_z"], np.ndarray) else ckpt["count_z"]
            elif "logz_numerator" in ckpt:
                # Compatibility resume path from legacy checkpoints.
                legacy_logz = ckpt["logz_numerator"].copy() if isinstance(ckpt["logz_numerator"], np.ndarray) else ckpt["logz_numerator"]
                sum_z = np.exp(np.asarray(legacy_logz, dtype=np.float64))
                count_z = np.ones(vocab_size, dtype=np.float64)
                log.warning("Resuming from legacy logz_numerator without raw Z stats; using compatibility bootstrap")
            else:
                log.warning("Resuming with DELTA_LOGZ_ENABLE=y but state file has no sum_z/count_z; starting Z stats from zeros")
                sum_z = np.zeros(vocab_size, dtype=np.float64)
                count_z = np.zeros(vocab_size, dtype=np.float64)
        cumulative_reward_evals = int(ckpt.get("cumulative_reward_evals", 0))
        log.info(f"Resumed: start_step={start_step}, total_T={total_T}, cumulative_reward_evals={cumulative_reward_evals}, visited={visited.sum()}/{vocab_size}")
    elif resume_existing_run:
        raise FileNotFoundError(
            "RESUME_RUN_DIR was provided but no valid resume state was loaded."
        )

    if start_step > 1 and encoder_enable and ffn_resume_config is not None:
        if q_enable and ffn is not None:
            ffn_ckpt = discover_latest_variant(ckpt_dir, "_ffn")
            _try_warmstart_ffn(
                ckpt_path=ffn_ckpt,
                ffn=ffn,
                optimizer=ffn_optimizer,
                expected_config=ffn_resume_config,
                label="Q",
            )
        if logz_enable and ffn_logz is not None:
            ffn_logz_ckpt = discover_latest_variant(ckpt_dir, "_ffn_logz")
            _try_warmstart_ffn(
                ckpt_path=ffn_logz_ckpt,
                ffn=ffn_logz,
                optimizer=ffn_logz_optimizer,
                expected_config=ffn_resume_config,
                label="logZ",
            )

    checkpoint_idx = bisect.bisect_right(checkpoint_thresholds, cumulative_reward_evals)
    next_checkpoint_at = (
        checkpoint_thresholds[checkpoint_idx]
        if checkpoint_idx < len(checkpoint_thresholds)
        else float("inf")
    )

    log_path = run_dir / "train_log.jsonl"
    jsonl_mode = "a" if resume_existing_run else "w"
    log_writer = jsonlines.open(str(log_path), mode=jsonl_mode)

    active_heads: list[str] = []
    if raw_vector_enable and q_enable:
        active_heads.append("raw_q")
    if raw_vector_enable and logz_enable:
        active_heads.append("raw_logz")
    if cluster_tied and q_enable:
        active_heads.append("cluster_q")
    if cluster_tied and logz_enable:
        active_heads.append("cluster_logz")
    if encoder_enable and q_enable:
        active_heads.append("ffn_q")
    if encoder_enable and logz_enable:
        active_heads.append("ffn_logz")
    log.info(
        f"Validation/model heads active from this point: {', '.join(active_heads) if active_heads else 'none'}"
    )

    # ---- Startup validation: baseline (fresh) or resumed checkpoint ----
    if val_enable and val_problems:
        if start_step == 1:
            zero_bias = torch.zeros(vocab_size, dtype=torch.float32)
            log.info(
                "Starting checkpoint-0 baseline validation on %d problems "
                "(this can take a while for large validation splits).",
                len(val_problems),
            )
            baseline_metrics = _eval_val(zero_bias, val_problems, collect_preds=True)
            _write_predictions(baseline_metrics.pop("predictions"), run_dir / "val_predictions_step_0_baseline.jsonl")
            log.info(
                f"Checkpoint 0 baseline: correctness={baseline_metrics['val_correctness']:.4f} "
                f"({baseline_metrics['val_num_correct']}/{baseline_metrics['val_total']})"
            )
            log.info("Checkpoint-0 baseline validation complete.")
            baseline_entry = {"step": 0, "epoch": 0, "cumulative_reward_evals": 0,
                              "checkpoint": 0, "tag": "checkpoint_0_baseline"}
            baseline_entry.update(baseline_metrics)
            _bv = baseline_metrics["val_correctness"]
            _br = baseline_metrics["val_mean_reward"]
            _bl = baseline_metrics["val_mean_gen_length"]
            _bn = baseline_metrics["val_num_correct"]
            _active_suffixes = []
            if logz_enable and raw_vector_enable:
                _active_suffixes.append("_logz")
            if logz_enable and cluster_tied:
                _active_suffixes.append("_cluster_logz")
            if logz_enable and encoder_enable:
                _active_suffixes.append("_ffn_logz")
            if q_enable and cluster_tied:
                _active_suffixes.append("_cluster")
            if q_enable and encoder_enable:
                _active_suffixes.append("_ffn")
            for _sfx in _active_suffixes:
                baseline_entry[f"val_correctness{_sfx}"] = _bv
                baseline_entry[f"val_mean_reward{_sfx}"] = _br
                baseline_entry[f"val_mean_gen_length{_sfx}"] = _bl
                baseline_entry[f"val_num_correct{_sfx}"] = _bn
            log_writer.write(baseline_entry)
            log_writer._fp.flush()
        else:
            resumed_step = start_step - 1
            if raw_vector_enable and q_enable and numerator is not None:
                resumed_delta = numerator / (tau * max(total_T, 1))
                resumed_bias = torch.from_numpy(resumed_delta).float()
                resumed_bias = center_delta(resumed_bias) if mean_zero else resumed_bias
                resumed_metrics = _eval_val(resumed_bias, val_problems, collect_preds=True)
                _write_predictions(
                    resumed_metrics.pop("predictions"),
                    run_dir / f"val_predictions_step_{resumed_step}_resumed_raw_q.jsonl",
                )
                log.info(
                    f"Step {resumed_step} val (resumed raw Q): "
                    f"correctness={resumed_metrics['val_correctness']:.4f} "
                    f"({resumed_metrics['val_num_correct']}/{resumed_metrics['val_total']})"
                )
            if raw_vector_enable and logz_enable and sum_z is not None and count_z is not None:
                resumed_z_raw, resumed_observed = materialize_z_raw(sum_z, count_z)
                resumed_logz = z_to_logz(
                    resumed_z_raw,
                    resumed_observed,
                )
                resumed_delta = center_logz_to_delta(
                    resumed_logz,
                    resumed_observed,
                )
                resumed_logz_bias = torch.from_numpy(resumed_delta).float()
                resumed_logz_bias = center_delta(resumed_logz_bias) if mean_zero else resumed_logz_bias
                resumed_logz_metrics = _eval_val(resumed_logz_bias, val_problems, collect_preds=True)
                _write_predictions(
                    resumed_logz_metrics.pop("predictions"),
                    run_dir / f"val_predictions_step_{resumed_step}_resumed_raw_logz.jsonl",
                )
                log.info(
                    f"Step {resumed_step} val (resumed raw logZ): "
                    f"correctness={resumed_logz_metrics['val_correctness']:.4f} "
                    f"({resumed_logz_metrics['val_num_correct']}/{resumed_logz_metrics['val_total']})"
                )

    if file_driven_mode:
        if num_epochs != 0:
            raise ValueError(
                "learn-deltas-from-dataset requires DELTA_NUM_EPOCHS=0 "
                "because this mode computes deltas directly from examples.jsonl."
            )
        if not dataset_examples_path_cfg:
            raise ValueError(
                "learn-deltas-from-dataset requires DELTA_DATASET_EXAMPLES_PATH "
                "to point to an examples.jsonl file."
            )
        examples_path = Path(dataset_examples_path_cfg).expanduser()
        if not examples_path.is_absolute():
            examples_path = (Path(__file__).resolve().parent.parent / examples_path).resolve()
        if not examples_path.exists():
            raise FileNotFoundError(
                f"DELTA_DATASET_EXAMPLES_PATH does not exist: {examples_path}"
            )
        if not examples_path.is_file():
            raise ValueError(
                f"DELTA_DATASET_EXAMPLES_PATH must be a file path: {examples_path}"
            )
        log.info("Loading file-driven counterfactual dataset from %s", examples_path)
        examples = read_examples_jsonl(examples_path)
        if split_yaml and Path(split_yaml).exists():
            train_subset = load_problems_from_yaml(split_yaml, "train")
            required_prompt_to_indices: dict[str, list[int]] = {}
            for prob in train_subset:
                prompt_text = build_prompt(prob["problem"], prob)
                idx = int(prob.get("index", -1))
                required_prompt_to_indices.setdefault(prompt_text, []).append(idx)
            before_count = len(examples)
            examples = _validate_and_filter_examples_for_required_prompts(
                examples,
                required_prompt_to_indices,
            )
            log.info(
                "File-driven split filter: kept %d/%d rows for %d YAML train prompts",
                len(examples),
                before_count,
                len(required_prompt_to_indices),
            )
        ds_sum_z, ds_count_z, ds_sum_r, ds_visited = accumulate_raw_stats_from_examples(
            examples,
            vocab_size=vocab_size,
            tau=tau,
        )
        if logz_enable and sum_z is not None and count_z is not None:
            sum_z += ds_sum_z
            count_z += ds_count_z
        if q_enable and numerator is not None:
            numerator += ds_sum_r
        visited |= ds_visited
        total_T += int(np.sum(ds_count_z))
        cumulative_reward_evals += int(np.sum(ds_count_z))
        log.info(
            "File-driven aggregation complete: rows=%d, observed=%d",
            int(np.sum(ds_count_z)),
            int(np.sum(ds_visited)),
        )
    elif pipeline_mode == "paper_z_first" and dataset_materialize_enable:
        dataset_dir = Path(dataset_output_dir) if dataset_output_dir else (run_dir / "counterfactual_dataset")
        examples_path = dataset_dir / "examples.jsonl"
        if examples_path.exists():
            log.info("Loading persisted counterfactual dataset from %s", examples_path)
            examples = read_examples_jsonl(examples_path)
            ds_sum_z, ds_count_z, ds_sum_r, ds_visited = accumulate_raw_stats_from_examples(
                examples,
                vocab_size=vocab_size,
                tau=tau,
            )
            if logz_enable and sum_z is not None and count_z is not None:
                sum_z += ds_sum_z
                count_z += ds_count_z
            if q_enable and numerator is not None:
                numerator += ds_sum_r
            visited |= ds_visited
            total_T += int(np.sum(ds_count_z))
            cumulative_reward_evals += int(np.sum(ds_count_z))
            # Dataset-first mode: use materialized dataset as canonical source.
            num_epochs = 0
            log.info("Dataset-first aggregation complete: rows=%d, observed=%d", int(np.sum(ds_count_z)), int(np.sum(ds_visited)))
        else:
            log.warning(
                "paper_z_first mode enabled but dataset not found at %s; falling back to online generation",
                examples_path,
            )

    step = 0
    t0 = time.time()

    orig_padding_side = tokenizer.padding_side
    need_buffer = logz_enable or (q_enable and M > 1 and logz_enable)
    logz_estimator_stats: dict[str, int] = {}

    def _is_cuda_oom(exc: BaseException) -> bool:
        return isinstance(exc, torch.OutOfMemoryError) or ("CUDA out of memory" in str(exc))

    def _generate_with_adaptive_batch(encoded_inputs: dict, gen_config, stop_strings: list[str]) -> torch.Tensor:
        """Run generation and split batch recursively on CUDA OOM."""
        input_ids = encoded_inputs["input_ids"]
        attention_mask = encoded_inputs.get("attention_mask")
        local_cfg = GenerationConfig(**gen_config.to_dict())
        try:
            with torch.no_grad():
                return model.generate(
                    **encoded_inputs,
                    generation_config=local_cfg,
                    pad_token_id=tokenizer.pad_token_id,
                    stop_strings=stop_strings,
                    tokenizer=tokenizer,
                )
        except Exception as e:
            if not _is_cuda_oom(e):
                raise
            batch_size = int(input_ids.shape[0])
            if batch_size <= 1:
                raise RuntimeError(
                    "CUDA OOM even with micro-batch size 1. Keeping CONFIG_DELTA_MAX_LENGTH fixed; "
                    "terminate and reduce config/model memory footprint."
                ) from e
            torch.cuda.empty_cache()
            mid = batch_size // 2
            log.warning(
                "CUDA OOM with generation batch size=%d; retrying with halves (%d + %d).",
                batch_size,
                mid,
                batch_size - mid,
            )
            left_inputs = {"input_ids": input_ids[:mid]}
            right_inputs = {"input_ids": input_ids[mid:]}
            if attention_mask is not None:
                left_inputs["attention_mask"] = attention_mask[:mid]
                right_inputs["attention_mask"] = attention_mask[mid:]
            left = _generate_with_adaptive_batch(left_inputs, gen_config, stop_strings)
            right = _generate_with_adaptive_batch(right_inputs, gen_config, stop_strings)
            # Recursive halves may have different output sequence lengths.
            max_len = max(int(left.shape[1]), int(right.shape[1]))
            if int(left.shape[1]) < max_len:
                pad = torch.full(
                    (left.shape[0], max_len - int(left.shape[1])),
                    tokenizer.pad_token_id,
                    device=left.device,
                    dtype=left.dtype,
                )
                left = torch.cat([left, pad], dim=1)
            if int(right.shape[1]) < max_len:
                pad = torch.full(
                    (right.shape[0], max_len - int(right.shape[1])),
                    tokenizer.pad_token_id,
                    device=right.device,
                    dtype=right.dtype,
                )
                right = torch.cat([right, pad], dim=1)
            return torch.cat([left, right], dim=0)

    for epoch in range(1, num_epochs + 1):
        epoch_problems = list(problems)
        random.shuffle(epoch_problems)

        pbar = tqdm(range(0, N, traj_batch_size), desc=f"epoch {epoch}/{num_epochs}")
        for batch_start in pbar:
            batch_problems = epoch_problems[batch_start:batch_start + traj_batch_size]
            batch_steps = []
            for _bi in range(len(batch_problems)):
                step += 1
                batch_steps.append(step)

            if batch_steps[-1] < start_step:
                continue
            skip_until = max(start_step, batch_steps[0])

            distributed_results_by_step: dict[int, dict] = {}
            if pool is not None:
                work_items = []
                for prob, s in zip(batch_problems, batch_steps):
                    if s >= skip_until:
                        work_items.append(
                            {
                                "step": s,
                                "problem": prob,
                                "rng_seed": (seed * 1_000_003) + s,
                            }
                        )
                if work_items:
                    distributed_results = pool.estimate_deltas_distributed(
                        work_items,
                        num_sampled_pos=num_sampled_pos,
                        num_candidate_tok=num_candidate_tok,
                        num_continuations=M,
                        cont_batch_size=cont_batch_size,
                        max_length=max_length,
                        continuation_temp=continuation_temp,
                        reward_mode=reward_mode,
                        lambda_c=lambda_c,
                        lambda_l=lambda_l,
                        tau=tau,
                        q_enable=q_enable,
                        logz_enable=logz_enable,
                        logz_estimator_mode=logz_estimator_mode,
                    )
                    distributed_results_by_step = {int(r["step"]): r for r in distributed_results}
            else:
                # --- Batched trajectory generation ---
                prompt_texts = [build_prompt(p["problem"], p) for p in batch_problems]
                tokenizer.padding_side = "left"
                encoded = tokenizer(
                    prompt_texts, return_tensors="pt", padding=True, truncation=False,
                ).to(compute_device)
                tokenizer.padding_side = orig_padding_side

                stop_strings = (
                    get_stop_strings_for_prompt(prompt_texts[0], batch_problems[0])
                    if prompt_texts
                    else ["Problem:"]
                )
                traj_outputs = _generate_with_adaptive_batch(
                    {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]},
                    gen_config_traj,
                    stop_strings,
                )

                prompt_lens = encoded["attention_mask"].sum(dim=1)

            # --- Process each problem individually ---
            for bi, (prob, s) in enumerate(zip(batch_problems, batch_steps)):
                if s < skip_until:
                    continue
                if pool is not None:
                    result = distributed_results_by_step.get(s)
                    if result is None:
                        raise RuntimeError(f"Missing distributed result for step {s}")
                    traj_len = int(result["traj_len"])
                    positions_sampled = int(result["positions_sampled"])
                    if traj_len < 1:
                        log.warning(f"Step {s}: empty trajectory, skipping")
                        continue
                    visited_ids = result["visited_token_ids"]
                    if visited_ids.size > 0:
                        visited[visited_ids] = True
                    cumulative_reward_evals += int(result["reward_evals"])
                    if q_enable and numerator is not None:
                        q_ids = result["q_token_ids"]
                        if q_ids.size > 0:
                            numerator[q_ids] += result["q_values"]
                    if logz_enable and sum_z is not None and count_z is not None:
                        z_ids = result["z_token_ids"]
                        if z_ids.size > 0:
                            sum_z[z_ids] += result["z_sum_values"]
                            count_z[z_ids] += result["z_count_values"]
                        worker_stats = result.get("logz_estimator_stats")
                        if isinstance(worker_stats, dict):
                            for k, v in worker_stats.items():
                                logz_estimator_stats[k] = int(logz_estimator_stats.get(k, 0)) + int(v)
                else:
                    plen = int(prompt_lens[bi])
                    gen_ids = traj_outputs[bi, plen:]
                    gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
                    traj_len = gen_ids.shape[0]

                    if traj_len < 1:
                        log.warning(f"Step {s}: empty trajectory, skipping")
                        continue

                    prompt_ids_i = encoded["input_ids"][bi, -plen:].unsqueeze(0)
                    problem_stop_strings = get_stop_strings_for_prompt(prompt_texts[bi], batch_problems[bi])

                    if num_sampled_pos > 0 and num_sampled_pos < traj_len:
                        S_i = sorted(random.sample(range(traj_len), num_sampled_pos))
                        weight = traj_len / len(S_i)
                    else:
                        S_i = list(range(traj_len))
                        weight = 1.0
                    positions_sampled = len(S_i)

                    # --- Collect all (position, candidate) pairs for batched continuation ---
                    all_input_rows = []
                    row_meta = []
                    for pos in S_i:
                        context_ids = torch.cat([prompt_ids_i[0], gen_ids[:pos]])

                        if num_candidate_tok > 0 and num_candidate_tok < vocab_size:
                            sampled_tokens = sorted(random.sample(range(vocab_size), num_candidate_tok))
                        else:
                            sampled_tokens = list(range(vocab_size))

                        for tok_id in sampled_tokens:
                            visited[tok_id] = True

                        for tok_id in sampled_tokens:
                            row = torch.cat([context_ids, torch.tensor([tok_id], device=compute_device)])
                            all_input_rows.append(row)
                            row_meta.append(tok_id)

                    if all_input_rows:
                        max_row_len = max(r.shape[0] for r in all_input_rows)
                        padded_rows = []
                        mask_rows = []
                        pad_id = tokenizer.pad_token_id
                        for row in all_input_rows:
                            pad_len = max_row_len - row.shape[0]
                            if pad_len > 0:
                                padded_rows.append(torch.cat([
                                    torch.full((pad_len,), pad_id, device=compute_device, dtype=row.dtype),
                                    row,
                                ]))
                                mask_rows.append(torch.cat([
                                    torch.zeros(pad_len, device=compute_device, dtype=torch.long),
                                    torch.ones(row.shape[0], device=compute_device, dtype=torch.long),
                                ]))
                            else:
                                padded_rows.append(row)
                                mask_rows.append(torch.ones(row.shape[0], device=compute_device, dtype=torch.long))

                        total_rows = len(padded_rows)
                        if need_buffer:
                            reward_buf = np.zeros((total_rows, M), dtype=np.float64)

                        for chunk_start in range(0, total_rows, cont_batch_size):
                            chunk_end = min(chunk_start + cont_batch_size, total_rows)
                            input_ids = torch.stack(padded_rows[chunk_start:chunk_end])
                            attention_mask = torch.stack(mask_rows[chunk_start:chunk_end])
                            batch_size_a = input_ids.shape[0]

                            for _m in range(M):
                                continuations = _generate_with_adaptive_batch(
                                    {"input_ids": input_ids, "attention_mask": attention_mask},
                                    gen_config_cont,
                                    problem_stop_strings,
                                )
                                for j in range(batch_size_a):
                                    abs_j = chunk_start + j
                                    gen_part = continuations[j, input_ids.shape[1]:]
                                    gen_text = tokenizer.decode(gen_part, skip_special_tokens=True)
                                    num_tokens = gen_part.shape[0]
                                    r = compute_reward(
                                        gen_text, prob["solution"],
                                        reward_mode, max_length, num_tokens,
                                        lambda_c, lambda_l,
                                        problem=prob,
                                    )
                                    cumulative_reward_evals += 1
                                    if need_buffer:
                                        reward_buf[abs_j, _m] = r
                                    else:
                                        # Horvitz-Thompson correction for token subsampling:
                                        # scale by 1/p where p = k/V when k<V.
                                        numerator[row_meta[abs_j]] += weight * token_weight * r / M

                        if need_buffer:
                            for j in range(total_rows):
                                tok = row_meta[j]
                                if q_enable:
                                    mean_r = np.mean(reward_buf[j])
                                    # Horvitz-Thompson correction for token subsampling.
                                    numerator[tok] += weight * token_weight * mean_r
                                if logz_enable and sum_z is not None and count_z is not None:
                                    z_vals = reward_to_z(reward_buf[j], tau=tau)
                                    # Horvitz-Thompson correction for token subsampling.
                                    sum_z[tok] += weight * token_weight * float(np.mean(z_vals))
                                    count_z[tok] += weight * token_weight

                total_T += traj_len

                delta_raw = numerator / (tau * max(total_T, 1)) if q_enable else None

                delta_logz_raw = None
                z_raw = None
                logz_raw = None
                observed_mask = None
                delta_logz_cluster = None
                if logz_enable and sum_z is not None and count_z is not None:
                    z_raw, observed_mask = materialize_z_raw(sum_z, count_z)
                    logz_raw = z_to_logz(
                        z_raw,
                        observed_mask,
                    )
                    delta_logz_raw = center_logz_to_delta(
                        logz_raw,
                        observed_mask,
                    )

                beta = None
                delta_cluster = None
                if cluster_tied and q_enable and delta_raw is not None:
                    beta, delta_cluster = _cluster_aggregate(delta_raw, cluster_map_np, K)
                if cluster_tied and logz_enable and delta_logz_raw is not None:
                    if pipeline_mode == "paper_z_first" and z_raw is not None:
                        _, z_tied = _cluster_aggregate(z_raw, cluster_map_np, K)
                        tied_logz = z_to_logz(
                            z_tied,
                            observed_mask if observed_mask is not None else np.ones_like(z_tied, dtype=bool),
                        )
                        delta_logz_cluster = center_logz_to_delta(
                            tied_logz,
                            observed_mask if observed_mask is not None else np.ones_like(z_tied, dtype=bool),
                        )
                    else:
                        _, delta_logz_cluster = _cluster_aggregate(delta_logz_raw, cluster_map_np, K)

                elapsed = time.time() - t0
                log_entry = {
                    "step": s,
                    "epoch": epoch,
                    "cumulative_reward_evals": cumulative_reward_evals,
                    "traj_len": traj_len,
                    "positions_sampled": positions_sampled,
                    "total_T": total_T,
                    "elapsed_s": elapsed,
                }
                if q_enable and delta_raw is not None:
                    log_entry["delta_mean"] = float(np.mean(delta_raw))
                    log_entry["delta_std"] = float(np.std(delta_raw))
                    log_entry["delta_max_abs"] = float(np.max(np.abs(delta_raw)))
                    if cluster_tied and delta_cluster is not None:
                        log_entry["delta_cluster_mean"] = float(np.mean(delta_cluster))
                        log_entry["delta_cluster_std"] = float(np.std(delta_cluster))
                        log_entry["beta_norm"] = float(np.linalg.norm(beta))
                        log_entry["beta_max_abs"] = float(np.max(np.abs(beta)))
                if logz_enable and delta_logz_raw is not None:
                    log_entry["delta_logz_mean"] = float(np.mean(delta_logz_raw))
                    log_entry["delta_logz_std"] = float(np.std(delta_logz_raw))
                    log_entry["delta_logz_max_abs"] = float(np.max(np.abs(delta_logz_raw)))
                    if observed_mask is not None:
                        log_entry["observed_support_size"] = int(np.sum(observed_mask))
                    if logz_estimator_stats:
                        log_entry["logz_estimator_fallback_total"] = int(sum(logz_estimator_stats.values()))
                    if cluster_tied and delta_logz_cluster is not None:
                        log_entry["delta_cluster_logz_mean"] = float(np.mean(delta_logz_cluster))
                        log_entry["delta_cluster_logz_std"] = float(np.std(delta_logz_cluster))

                # Checkpoint + validation + encoder (tied together)
                if cumulative_reward_evals >= next_checkpoint_at:
                    evals_tag = cumulative_reward_evals
                    cp_path = ckpt_dir / f"checkpoint_evals_{evals_tag:08d}.pt"
                    primary_delta = delta_raw if q_enable else delta_logz_raw
                    logz_tensor = torch.from_numpy(delta_logz_raw).float() if logz_enable and q_enable and delta_logz_raw is not None else None
                    z_tensor = torch.from_numpy(z_raw).float() if z_raw is not None else None
                    logz_raw_tensor = torch.from_numpy(logz_raw).float() if logz_raw is not None else None
                    save_checkpoint(
                        cp_path, step=s,
                        delta=torch.from_numpy(primary_delta).float(),
                        metadata=meta | {"step": s, "elapsed_s": elapsed, "total_T": total_T},
                        delta_logz=logz_tensor,
                        z_values=z_tensor,
                        logz_values=logz_raw_tensor,
                    )
                    if cluster_tied:
                        primary_cluster = delta_cluster if q_enable else delta_logz_cluster
                        if primary_cluster is not None:
                            logz_cluster_tensor = torch.from_numpy(delta_logz_cluster).float() if logz_enable and q_enable and delta_logz_cluster is not None else None
                            z_cluster_tensor = None
                            logz_cluster_raw_tensor = None
                            if logz_enable and pipeline_mode == "paper_z_first" and z_raw is not None:
                                _, z_tied_for_save = _cluster_aggregate(z_raw, cluster_map_np, K)
                                z_cluster_tensor = torch.from_numpy(z_tied_for_save).float()
                                logz_tied_for_save = z_to_logz(
                                    z_tied_for_save,
                                    observed_mask if observed_mask is not None else np.ones_like(z_tied_for_save, dtype=bool),
                                )
                                logz_cluster_raw_tensor = torch.from_numpy(logz_tied_for_save).float()
                            cluster_cp = cp_path.with_name(cp_path.stem + "_cluster.pt")
                            save_checkpoint(
                                cluster_cp, step=s,
                                delta=torch.from_numpy(primary_cluster).float(),
                                metadata=meta | {"step": s, "elapsed_s": elapsed,
                                                 "total_T": total_T, "model_class": "cluster",
                                                 "K": K, "cluster_map_path": cluster_map_path},
                                delta_logz=logz_cluster_tensor,
                                z_values=z_cluster_tensor,
                                logz_values=logz_cluster_raw_tensor,
                            )
                    state_path = cp_path.with_name(cp_path.stem + "_state.pt")
                    state_dict = {
                        "step": s,
                        "total_T": total_T,
                        "cumulative_reward_evals": cumulative_reward_evals,
                        "visited": visited,
                    }
                    if q_enable and numerator is not None:
                        state_dict["numerator"] = numerator
                    if cluster_tied and beta is not None:
                        state_dict["beta"] = beta
                    if logz_enable and sum_z is not None and count_z is not None:
                        state_dict["sum_z"] = sum_z
                        state_dict["count_z"] = count_z
                    torch.save(state_dict, state_path)
                    log.info(f"Saved checkpoint at step {s} (evals={evals_tag}): {cp_path}")

                    ffn_delta_tensor = None
                    if encoder_enable and q_enable and ffn is not None and delta_raw is not None:
                        targets_tensor = torch.from_numpy(delta_raw).float()
                        if mean_zero:
                            targets_tensor = center_delta(targets_tensor)
                        targets_t = targets_tensor.to(compute_device)
                        visited_mask = torch.from_numpy(visited).float().to(compute_device)
                        enc_loss = _train_ffn_to_convergence(
                            ffn, ffn_optimizer, reduced_t, targets_t, visited_mask, compute_device,
                            enc_max_epochs, enc_convergence, delta_l2_coef,
                        )
                        ffn.eval()
                        ffn_delta_tensor = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
                        ffn_cp = ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_ffn.pt"
                        torch.save({
                            "step": s, "model_state": ffn.state_dict(),
                            "ffn_delta": ffn_delta_tensor,
                            "encoder_loss": enc_loss,
                            "ffn_config": ffn_resume_config,
                            "optimizer_state": ffn_optimizer.state_dict() if ffn_optimizer is not None else None,
                        }, ffn_cp)
                        log_entry["encoder_loss"] = enc_loss
                        log.info(f"  FFN (Q) trained (loss={enc_loss:.6f})")

                    ffn_logz_delta_tensor = None
                    if encoder_enable and logz_enable and ffn_logz is not None and delta_logz_raw is not None:
                        if z_raw is None or observed_mask is None or count_z is None:
                            raise RuntimeError("logZ FFN requires z_raw/observed/count_z to be materialized")
                        targets_np, train_mask_np = build_ffn_targets(
                            target_space=encoder_target_space,
                            z_raw=z_raw,
                            observed_mask=observed_mask,
                            count_z=count_z,
                            c_min=encoder_c_min,
                        )
                        targets_logz_t = torch.from_numpy(targets_np).float().to(compute_device)
                        visited_mask = torch.from_numpy(train_mask_np.astype(np.float32)).to(compute_device)
                        enc_logz_loss = _train_ffn_to_convergence(
                            ffn_logz, ffn_logz_optimizer, reduced_t, targets_logz_t, visited_mask, compute_device,
                            enc_max_epochs, enc_convergence, delta_l2_coef,
                        )
                        ffn_logz.eval()
                        raw_ffn_output = materialize_bias_vector(ffn_logz, reduced_t, center=False)
                        ffn_logz_delta_tensor = ffn_output_to_delta(
                            raw_ffn_output,
                            target_space=encoder_target_space,
                            observed_mask=observed_mask,
                        )
                        if mean_zero:
                            ffn_logz_delta_tensor = center_delta(ffn_logz_delta_tensor)
                        ffn_logz_cp = ckpt_dir / f"checkpoint_evals_{evals_tag:08d}_ffn_logz.pt"
                        torch.save({
                            "step": s, "model_state": ffn_logz.state_dict(),
                            "ffn_delta_logz": ffn_logz_delta_tensor,
                            "encoder_logz_loss": enc_logz_loss,
                            "ffn_target_space": encoder_target_space,
                            "ffn_config": ffn_resume_config,
                            "optimizer_state": ffn_logz_optimizer.state_dict() if ffn_logz_optimizer is not None else None,
                        }, ffn_logz_cp)
                        log_entry["encoder_logz_loss"] = enc_logz_loss
                        log.info(f"  FFN (logZ) trained (loss={enc_logz_loss:.6f})")

                    if val_enable and val_problems:
                        if raw_vector_enable and q_enable and delta_raw is not None:
                            bias_tensor = torch.from_numpy(delta_raw).float()
                            bias_tensor = center_delta(bias_tensor) if mean_zero else bias_tensor
                            val_metrics = _eval_val(bias_tensor, val_problems, collect_preds=True)
                            _write_predictions(val_metrics.pop("predictions"), run_dir / f"val_predictions_step_{s}_raw_q.jsonl")
                            log_entry.update(val_metrics)
                            log.info(
                                f"Step {s} val (raw Q): correctness={val_metrics['val_correctness']:.4f} "
                                f"({val_metrics['val_num_correct']}/{val_metrics['val_total']})"
                            )

                            if val_save_best and val_metrics["val_correctness"] > best_val_correctness:
                                best_val_correctness = val_metrics["val_correctness"]
                                save_checkpoint(
                                    ckpt_dir / "checkpoint_best.pt", step=s,
                                    delta=torch.from_numpy(primary_delta).float(),
                                    metadata=meta | {"step": s, "val_correctness": best_val_correctness},
                                    delta_logz=logz_tensor,
                                    z_values=z_tensor,
                                    logz_values=logz_raw_tensor,
                                )
                                log.info(f"New best checkpoint at step {s} (val_correctness={best_val_correctness:.4f})")

                        if raw_vector_enable and logz_enable and delta_logz_raw is not None:
                            logz_bias = torch.from_numpy(delta_logz_raw).float()
                            logz_bias = center_delta(logz_bias) if mean_zero else logz_bias
                            val_metrics_logz = _eval_val(logz_bias, val_problems, collect_preds=True)
                            _write_predictions(val_metrics_logz.pop("predictions"), run_dir / f"val_predictions_step_{s}_raw_logz.jsonl")
                            log_entry["val_correctness_logz"] = val_metrics_logz["val_correctness"]
                            log_entry["val_mean_reward_logz"] = val_metrics_logz["val_mean_reward"]
                            log_entry["val_mean_gen_length_logz"] = val_metrics_logz["val_mean_gen_length"]
                            log_entry["val_num_correct_logz"] = val_metrics_logz["val_num_correct"]
                            log.info(
                                f"Step {s} val (raw logZ): correctness={val_metrics_logz['val_correctness']:.4f} "
                                f"({val_metrics_logz['val_num_correct']}/{val_metrics_logz['val_total']})"
                            )

                        if cluster_tied and q_enable and delta_cluster is not None:
                            cluster_bias = torch.from_numpy(delta_cluster).float()
                            cluster_bias = center_delta(cluster_bias) if mean_zero else cluster_bias
                            val_metrics_cluster = _eval_val(cluster_bias, val_problems, collect_preds=True)
                            _write_predictions(val_metrics_cluster.pop("predictions"), run_dir / f"val_predictions_step_{s}_cluster_q.jsonl")
                            log_entry["val_correctness_cluster"] = val_metrics_cluster["val_correctness"]
                            log_entry["val_mean_reward_cluster"] = val_metrics_cluster["val_mean_reward"]
                            log_entry["val_mean_gen_length_cluster"] = val_metrics_cluster["val_mean_gen_length"]
                            log_entry["val_num_correct_cluster"] = val_metrics_cluster["val_num_correct"]
                            log.info(
                                f"Step {s} val (cluster Q): correctness={val_metrics_cluster['val_correctness']:.4f} "
                                f"({val_metrics_cluster['val_num_correct']}/{val_metrics_cluster['val_total']})"
                            )

                        if cluster_tied and logz_enable and delta_logz_cluster is not None:
                            cluster_logz_bias = torch.from_numpy(delta_logz_cluster).float()
                            cluster_logz_bias = center_delta(cluster_logz_bias) if mean_zero else cluster_logz_bias
                            val_metrics_cluster_logz = _eval_val(cluster_logz_bias, val_problems, collect_preds=True)
                            _write_predictions(val_metrics_cluster_logz.pop("predictions"), run_dir / f"val_predictions_step_{s}_cluster_logz.jsonl")
                            log_entry["val_correctness_cluster_logz"] = val_metrics_cluster_logz["val_correctness"]
                            log_entry["val_mean_reward_cluster_logz"] = val_metrics_cluster_logz["val_mean_reward"]
                            log_entry["val_mean_gen_length_cluster_logz"] = val_metrics_cluster_logz["val_mean_gen_length"]
                            log_entry["val_num_correct_cluster_logz"] = val_metrics_cluster_logz["val_num_correct"]
                            log.info(
                                f"Step {s} val (cluster logZ): correctness={val_metrics_cluster_logz['val_correctness']:.4f} "
                                f"({val_metrics_cluster_logz['val_num_correct']}/{val_metrics_cluster_logz['val_total']})"
                            )

                        if encoder_enable and ffn_delta_tensor is not None:
                            val_metrics_ffn = _eval_val(ffn_delta_tensor, val_problems, collect_preds=True)
                            _write_predictions(val_metrics_ffn.pop("predictions"), run_dir / f"val_predictions_step_{s}_ffn_q.jsonl")
                            log_entry["val_correctness_ffn"] = val_metrics_ffn["val_correctness"]
                            log_entry["val_mean_reward_ffn"] = val_metrics_ffn["val_mean_reward"]
                            log_entry["val_mean_gen_length_ffn"] = val_metrics_ffn["val_mean_gen_length"]
                            log_entry["val_num_correct_ffn"] = val_metrics_ffn["val_num_correct"]
                            log.info(
                                f"Step {s} val (FFN Q): correctness={val_metrics_ffn['val_correctness']:.4f} "
                                f"({val_metrics_ffn['val_num_correct']}/{val_metrics_ffn['val_total']})"
                            )

                        if encoder_enable and logz_enable and ffn_logz_delta_tensor is not None:
                            val_metrics_ffn_logz = _eval_val(ffn_logz_delta_tensor, val_problems, collect_preds=True)
                            _write_predictions(val_metrics_ffn_logz.pop("predictions"), run_dir / f"val_predictions_step_{s}_ffn_logz.jsonl")
                            log_entry["val_correctness_ffn_logz"] = val_metrics_ffn_logz["val_correctness"]
                            log_entry["val_mean_reward_ffn_logz"] = val_metrics_ffn_logz["val_mean_reward"]
                            log_entry["val_mean_gen_length_ffn_logz"] = val_metrics_ffn_logz["val_mean_gen_length"]
                            log_entry["val_num_correct_ffn_logz"] = val_metrics_ffn_logz["val_num_correct"]
                            log.info(
                                f"Step {s} val (FFN logZ): correctness={val_metrics_ffn_logz['val_correctness']:.4f} "
                                f"({val_metrics_ffn_logz['val_num_correct']}/{val_metrics_ffn_logz['val_total']})"
                            )

                        if "val_correctness" not in log_entry:
                            for suffix in ("_logz", "_cluster_logz", "_ffn_logz",
                                           "_cluster", "_ffn"):
                                key = f"val_correctness{suffix}"
                                if key in log_entry:
                                    log_entry["val_correctness"] = log_entry[key]
                                    log_entry["val_mean_reward"] = log_entry[f"val_mean_reward{suffix}"]
                                    log_entry["val_mean_gen_length"] = log_entry[f"val_mean_gen_length{suffix}"]
                                    log_entry["val_num_correct"] = log_entry[f"val_num_correct{suffix}"]
                                    break

                        log_writer.write(log_entry)
                        log_writer._fp.flush()

                        plot_writer.update_tex(str(log_path), s)
                        plot_writer.compile_pdf(s)
                    else:
                        log_writer.write(log_entry)
                        log_writer._fp.flush()

                    if val_keep_last > 0:
                        prune_checkpoints(ckpt_dir, val_keep_last)

                    checkpoint_idx += 1
                    next_checkpoint_at = (
                        checkpoint_thresholds[checkpoint_idx]
                        if checkpoint_idx < len(checkpoint_thresholds)
                        else float("inf")
                    )
                else:
                    log_writer.write(log_entry)
                    log_writer._fp.flush()

            pbar.set_postfix(step=step, evals=cumulative_reward_evals)

    # Final checkpoint
    final_path = ckpt_dir / "checkpoint_final.pt"
    delta_raw_final = numerator / (tau * max(total_T, 1)) if q_enable and numerator is not None else None
    delta_logz_raw_final = None
    z_raw_final = None
    logz_raw_final = None
    observed_final = None
    logz_final_tensor = None
    if logz_enable and sum_z is not None and count_z is not None:
        z_raw_final, observed_final = materialize_z_raw(sum_z, count_z)
        logz_raw_final = z_to_logz(
            z_raw_final,
            observed_final,
        )
        delta_logz_raw_final = center_logz_to_delta(
            logz_raw_final,
            observed_final,
        )
        logz_final_tensor = torch.from_numpy(delta_logz_raw_final).float()
    primary_delta_final = delta_raw_final if q_enable else delta_logz_raw_final
    z_final_tensor = torch.from_numpy(z_raw_final).float() if z_raw_final is not None else None
    logz_raw_final_tensor = torch.from_numpy(logz_raw_final).float() if logz_raw_final is not None else None
    save_checkpoint(
        final_path, step=step,
        delta=torch.from_numpy(primary_delta_final).float(),
        metadata=meta | {"step": step, "elapsed_s": time.time() - t0, "total_T": total_T},
        delta_logz=logz_final_tensor if logz_enable and q_enable else None,
        z_values=z_final_tensor,
        logz_values=logz_raw_final_tensor,
    )

    beta_final = None
    if cluster_tied:
        primary_cluster_final = None
        logz_cluster_final_tensor = None
        if q_enable and delta_raw_final is not None:
            beta_final, delta_cluster_final = _cluster_aggregate(delta_raw_final, cluster_map_np, K)
            primary_cluster_final = delta_cluster_final
        if logz_enable and delta_logz_raw_final is not None:
            if pipeline_mode == "paper_z_first" and z_raw_final is not None:
                _, z_tied_final = _cluster_aggregate(z_raw_final, cluster_map_np, K)
                tied_logz_final = z_to_logz(
                    z_tied_final,
                    observed_final if observed_final is not None else np.ones_like(z_tied_final, dtype=bool),
                )
                delta_logz_cluster_final = center_logz_to_delta(
                    tied_logz_final,
                    observed_final if observed_final is not None else np.ones_like(z_tied_final, dtype=bool),
                )
            else:
                _, delta_logz_cluster_final = _cluster_aggregate(delta_logz_raw_final, cluster_map_np, K)
            if q_enable:
                logz_cluster_final_tensor = torch.from_numpy(delta_logz_cluster_final).float()
            else:
                primary_cluster_final = delta_logz_cluster_final
        if primary_cluster_final is not None:
            z_cluster_final_tensor = None
            logz_cluster_raw_final_tensor = None
            if logz_enable and pipeline_mode == "paper_z_first" and z_raw_final is not None:
                _, z_tied_for_save_final = _cluster_aggregate(z_raw_final, cluster_map_np, K)
                z_cluster_final_tensor = torch.from_numpy(z_tied_for_save_final).float()
                logz_tied_for_save_final = z_to_logz(
                    z_tied_for_save_final,
                    observed_final if observed_final is not None else np.ones_like(z_tied_for_save_final, dtype=bool),
                )
                logz_cluster_raw_final_tensor = torch.from_numpy(logz_tied_for_save_final).float()
            save_checkpoint(
                ckpt_dir / "checkpoint_final_cluster.pt", step=step,
                delta=torch.from_numpy(primary_cluster_final).float(),
                metadata=meta | {"step": step, "elapsed_s": time.time() - t0,
                                 "total_T": total_T, "model_class": "cluster",
                                 "K": K, "cluster_map_path": cluster_map_path},
                delta_logz=logz_cluster_final_tensor,
                z_values=z_cluster_final_tensor,
                logz_values=logz_cluster_raw_final_tensor,
            )

    final_state = {
        "step": step,
        "total_T": total_T,
        "cumulative_reward_evals": cumulative_reward_evals,
        "visited": visited,
        "logz_estimator_mode": logz_estimator_mode,
        "logz_estimator_stats": dict(logz_estimator_stats),
    }
    if q_enable and numerator is not None:
        final_state["numerator"] = numerator
    if cluster_tied and beta_final is not None:
        final_state["beta"] = beta_final
    if logz_enable and sum_z is not None and count_z is not None:
        final_state["sum_z"] = sum_z
        final_state["count_z"] = count_z
    torch.save(final_state, ckpt_dir / "checkpoint_final_state.pt")
    log.info(f"Saved final checkpoint: {final_path}")

    if pool is not None:
        pool.shutdown()

    log_writer.close()
    log.info(f"learn-deltas complete ({num_epochs} epochs, {step} steps, "
             f"{cumulative_reward_evals} reward evals).")


if __name__ == "__main__":
    main()
