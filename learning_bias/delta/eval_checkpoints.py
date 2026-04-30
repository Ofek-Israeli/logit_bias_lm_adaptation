#!/usr/bin/env python3
"""Evaluate checkpoints on a configured validation subset.

Supports two modes:
1) Standard mode (existing): evaluate checkpoint delta vectors directly.
2) LogZ-only mode: consume stored checkpoint ``delta_logz`` tensors and
   evaluate raw/FFN/cluster heads without recomputing rollouts.
   For historical logZ-only runs that only persisted ``delta``, this mode
   falls back to ``delta`` when metadata/config indicates logZ-only training.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessorList,
)

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import discover_checkpoints, extract_step, save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    require_split_yaml_path,
    validate_runtime_config,
    write_split_yaml_snapshot,
    write_config_snapshot,
)
from dataset_subset import load_problems_from_yaml
from hendrycks_stop import build_hendrycks_generate_kwargs
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from model_load_utils import load_causal_lm
from reinforce_common import BiasLogitsProcessor, center_delta
from reward import compute_correctness
from val_evaluator import evaluate_validation
from verify_vllm_delta_processor import verify_processor
from vllm_delta_processor import DeltaLogitsProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _evaluate_with_bias(
    model,
    tokenizer,
    bias: torch.Tensor,
    problems: list[dict],
    max_length: int,
) -> dict:
    """Evaluate problems using a pre-loaded model with a given bias vector."""
    device = next(model.parameters()).device
    hf_proc = BiasLogitsProcessor(bias.to(device))
    gen_config = GenerationConfig(max_new_tokens=max_length, do_sample=False)

    correct = 0
    total = 0
    for problem in problems:
        prompt = build_prompt(problem["problem"], problem)
        stop_strings = get_stop_strings_for_prompt(prompt, problem)
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=problem,
                input_ids=ids,
                stop_strings=stop_strings,
            )
            out = model.generate(
                ids,
                generation_config=gen_config,
                logits_processor=LogitsProcessorList([hf_proc]),
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )
        gen_text = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
        correct += compute_correctness(gen_text, problem["solution"], problem=problem)
        total += 1

    return {
        "exact_match": correct / max(total, 1),
        "correct": correct,
        "total": total,
    }


def _write_predictions(predictions: list[dict], path: Path) -> None:
    with jsonlines.open(str(path), mode="w") as w:
        for p in predictions:
            w.write(p)


def _cluster_aggregate(values: np.ndarray, cluster_map: np.ndarray, k: int) -> np.ndarray:
    beta = np.zeros(k, dtype=np.float64)
    for i in range(k):
        mask = cluster_map == i
        if mask.any():
            beta[i] = float(np.mean(values[mask]))
    return beta[cluster_map]


def _train_ffn_to_convergence(
    ffn,
    optimizer,
    reduced_t: torch.Tensor,
    targets_t: torch.Tensor,
    visited_mask: torch.Tensor,
    max_epochs: int,
    convergence_threshold: float,
    delta_l2_coef: float = 0.0,
) -> tuple[float, float, float]:
    ffn.train()
    final_total_loss = float("inf")
    final_mse_loss = float("inf")
    final_l2_loss = 0.0
    n_visited = visited_mask.sum().item()
    if n_visited == 0:
        return final_total_loss, final_mse_loss, final_l2_loss
    for _ in range(max_epochs):
        pred = ffn(reduced_t).squeeze(-1)
        diff_sq = (pred - targets_t) ** 2
        mse_loss = (diff_sq * visited_mask).sum() / n_visited
        # Regularize FFN-produced deltas, not FFN parameters.
        l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
        loss = mse_loss + (delta_l2_coef * l2_loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_total_loss = float(loss.item())
        final_mse_loss = float(mse_loss.item())
        final_l2_loss = float(l2_loss.item())
        if final_total_loss < convergence_threshold:
            break
    return final_total_loss, final_mse_loss, final_l2_loss


def _resolve_ckpt_root(run_dir: str, cfg_root: str) -> Path:
    if run_dir:
        base = Path(run_dir).expanduser()
        if not base.exists():
            raise FileNotFoundError(f"Run directory not found: {base}")
        ckpt = base / "checkpoints"
        if not ckpt.exists():
            raise FileNotFoundError(f"Run directory has no checkpoints/ folder: {base}")
        return ckpt
    return Path(cfg_root)


def _run_logz_only_eval(
    *,
    cfg: dict[str, str],
    ckpt_root: Path,
    checkpoints: list[Path],
    model,
    tokenizer,
    problems: list[dict],
    out_dir: Path,
    max_length: int,
    pool=None,
) -> None:
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)
    log_samples = get_bool(cfg, "CP_EVAL_LOG_SAMPLES", True)

    raw_head = get_bool(cfg, "CP_EVAL_LOGZ_HEAD_RAW", get_bool(cfg, "RAW_VECTOR_ENABLE", True))
    ffn_head = get_bool(cfg, "CP_EVAL_LOGZ_HEAD_FFN", get_bool(cfg, "ENCODER_ENABLE", False))
    cluster_head = get_bool(cfg, "CP_EVAL_LOGZ_HEAD_CLUSTER", get_bool(cfg, "CLUSTER_TIED", False))
    if not any([raw_head, ffn_head, cluster_head]):
        raise ValueError("No logZ heads selected. Enable at least one of RAW/FFN/CLUSTER logZ heads.")

    reward_mode = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    delta_l2_coef = get_float(cfg, "DELTA_L2_COEF", 0.0)
    log.info("FFN delta-output L2 coefficient (logZ eval): %g", delta_l2_coef)
    cfg_q_enable = get_bool(cfg, "DELTA_Q_ENABLE", True)
    cfg_logz_enable = get_bool(cfg, "DELTA_LOGZ_ENABLE", False)

    cluster_map = None
    k_clusters = 0
    if cluster_head:
        cluster_map_path = get_str(cfg, "CLUSTER_MAP_PATH", "")
        if not cluster_map_path or not Path(cluster_map_path).exists():
            raise FileNotFoundError(f"Cluster logZ head enabled but CLUSTER_MAP_PATH missing: {cluster_map_path!r}")
        cluster_map = np.load(cluster_map_path).astype(np.int64)
        if cluster_map.shape[0] < tokenizer.vocab_size:
            raise ValueError(
                f"Cluster map size {cluster_map.shape[0]} < tokenizer vocab {tokenizer.vocab_size}"
            )
        if cluster_map.shape[0] > tokenizer.vocab_size:
            cluster_map = cluster_map[: tokenizer.vocab_size]
        k_clusters = int(cluster_map.max()) + 1

    ffn = None
    ffn_optimizer = None
    reduced_t = None
    ffn_mode = get_str(cfg, "CP_EVAL_LOGZ_FFN_MODE", "scratch").strip().lower() or "scratch"
    if ffn_mode not in {"scratch", "warmstart"}:
        log.warning(f"Unknown CP_EVAL_LOGZ_FFN_MODE={ffn_mode!r}; falling back to 'scratch'")
        ffn_mode = "scratch"

    if ffn_head:
        from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
        from pca_embeddings import extract_and_reduce

        pca_enable = get_bool(cfg, "ENCODER_PCA_ENABLE", True)
        pca_dim = get_int(cfg, "ENCODER_PCA_DIM", 128)
        pca_whiten = get_bool(cfg, "ENCODER_PCA_WHITEN", False)
        pca_seed = get_int(cfg, "ENCODER_PCA_RANDOM_STATE", 42)
        hidden_dims = parse_hidden_dims(get_str(cfg, "ENCODER_FFN_HIDDEN_DIMS", "256,64"))
        activation = get_str(cfg, "ENCODER_FFN_ACTIVATION", "ReLU")
        dropout = get_float(cfg, "ENCODER_FFN_DROPOUT", 0.0)
        use_layernorm = get_bool(cfg, "ENCODER_FFN_USE_LAYERNORM", False)
        enc_optimizer_name = get_str(cfg, "ENCODER_OPTIMIZER", "Adam")
        enc_lr = get_float(cfg, "ENCODER_LR", 0.001)
        enc_weight_decay = get_float(cfg, "ENCODER_WEIGHT_DECAY", 0.0)
        enc_convergence = get_float(cfg, "ENCODER_CONVERGENCE_THRESHOLD", 1e-6)
        enc_max_epochs = get_int(cfg, "ENCODER_MAX_EPOCHS", 1000)
        if model is not None:
            eval_device = next(model.parameters()).device
        else:
            devices = get_devices(cfg)
            eval_device = torch.device(devices[0] if devices else "cpu")

        reduced, _pca, _raw_emb = extract_and_reduce(
            model_name,
            pca_enable,
            pca_dim,
            pca_whiten,
            pca_seed,
            device="cpu",
            trust_remote_code=trust_remote,
        )
        reduced = reduced[: tokenizer.vocab_size]
        reduced_t = torch.from_numpy(reduced).float().to(eval_device)
        input_dim = reduced.shape[1]

        def _new_ffn():
            model_ffn = TokenBiasFFN(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                activation=activation,
                dropout=dropout,
                use_layernorm=use_layernorm,
            ).to(eval_device)
            opt_cls = getattr(torch.optim, enc_optimizer_name)
            opt_ffn = opt_cls(model_ffn.parameters(), lr=enc_lr, weight_decay=enc_weight_decay)
            return model_ffn, opt_ffn

        ffn, ffn_optimizer = _new_ffn()

    rows: list[dict] = []
    metrics_path = out_dir / "train_log.jsonl"
    writer = jsonlines.open(str(metrics_path), mode="w")
    plot_enable = get_bool(cfg, "CP_EVAL_PLOT_ENABLE", True)
    plot_writer = None
    if plot_enable:
        from plot_writer import PlotWriter

        pdflatex = (
            get_str(cfg, "CP_EVAL_PDFLATEX_BIN", "")
            or get_str(cfg, "REINFORCE_PDFLATEX_BIN", "")
            or "pdflatex"
        )
        plot_dir = get_str(cfg, "CP_EVAL_PLOT_DIR", "plots") or "plots"
        plot_writer = PlotWriter(str(out_dir / plot_dir), pdflatex)

    def _eval_bias(bias: torch.Tensor):
        if pool is not None:
            return pool.evaluate_validation_distributed(
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                batch_size=8,
                collect_predictions=log_samples,
            )
        if model is None:
            raise RuntimeError("Local evaluation requested but model is not initialized.")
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
            collect_predictions=log_samples,
        )

    zero_bias = torch.zeros(tokenizer.vocab_size, dtype=torch.float32)
    baseline_metrics = _eval_bias(zero_bias)
    if log_samples:
        _write_predictions(
            baseline_metrics.pop("predictions"),
            out_dir / "val_predictions_step_0_baseline.jsonl",
        )
    baseline_entry: dict[str, object] = {
        "step": 0,
        "cumulative_reward_evals": 0,
        "checkpoint": 0,
        "tag": "checkpoint_0_baseline",
        "val_correctness": baseline_metrics["val_correctness"],
        "val_mean_reward": baseline_metrics["val_mean_reward"],
        "val_mean_gen_length": baseline_metrics["val_mean_gen_length"],
        "val_num_correct": baseline_metrics["val_num_correct"],
    }
    if raw_head:
        baseline_entry["val_correctness_logz"] = baseline_metrics["val_correctness"]
        baseline_entry["val_mean_reward_logz"] = baseline_metrics["val_mean_reward"]
        baseline_entry["val_mean_gen_length_logz"] = baseline_metrics["val_mean_gen_length"]
        baseline_entry["val_num_correct_logz"] = baseline_metrics["val_num_correct"]
    if cluster_head:
        baseline_entry["val_correctness_cluster_logz"] = baseline_metrics["val_correctness"]
        baseline_entry["val_mean_reward_cluster_logz"] = baseline_metrics["val_mean_reward"]
        baseline_entry["val_mean_gen_length_cluster_logz"] = baseline_metrics["val_mean_gen_length"]
        baseline_entry["val_num_correct_cluster_logz"] = baseline_metrics["val_num_correct"]
    if ffn_head:
        baseline_entry["val_correctness_ffn_logz"] = baseline_metrics["val_correctness"]
        baseline_entry["val_mean_reward_ffn_logz"] = baseline_metrics["val_mean_reward"]
        baseline_entry["val_mean_gen_length_ffn_logz"] = baseline_metrics["val_mean_gen_length"]
        baseline_entry["val_num_correct_ffn_logz"] = baseline_metrics["val_num_correct"]
        baseline_entry["ffn_delta_l2_coef"] = delta_l2_coef
    writer.write(baseline_entry)
    writer._fp.flush()
    if plot_writer is not None:
        plot_writer.update_tex(str(metrics_path), step=0)
        plot_writer.compile_pdf(step=0)
    log.info(
        "Checkpoint 0 baseline: correctness=%.4f (%d/%d)",
        float(baseline_metrics["val_correctness"]),
        int(baseline_metrics["val_num_correct"]),
        int(baseline_metrics["val_total"]),
    )

    for cp in tqdm(checkpoints, desc="eval-cp-logz"):
        step = extract_step(cp.name) or 0
        ckpt_data = torch.load(str(cp), map_location="cpu", weights_only=False)
        if not isinstance(ckpt_data, dict):
            raise ValueError(f"Checkpoint payload is not a dict: {cp}")
        metadata = ckpt_data.get("metadata") if isinstance(ckpt_data.get("metadata"), dict) else {}
        value_domain = str(metadata.get("value_domain", "delta"))
        if value_domain != "delta":
            raise ValueError(
                f"Checkpoint {cp} has value_domain={value_domain!r}; convert to delta domain before eval."
            )

        delta_logz = ckpt_data.get("delta_logz")
        if delta_logz is None and "logz" in ckpt_data:
            delta_logz = ckpt_data["logz"]
        if delta_logz is None:
            md_q_enable = metadata.get("q_enable")
            md_logz_enable = metadata.get("logz_enable")
            metadata_says_logz_only = (md_logz_enable is True) and (md_q_enable is False)
            config_says_logz_only = cfg_logz_enable and (not cfg_q_enable)

            if (metadata_says_logz_only or config_says_logz_only) and ("delta" in ckpt_data):
                delta_logz = ckpt_data["delta"]
                log.warning(
                    "Checkpoint %s has no delta_logz; using delta as logZ bias "
                    "(logZ-only training fallback).",
                    cp,
                )
            else:
                raise ValueError(
                    "Checkpoint has no delta_logz (required for logZ-only mode) and "
                    "is not identified as logZ-only. "
                    f"Checkpoint: {cp}"
                )

        if not isinstance(delta_logz, torch.Tensor):
            delta_logz = torch.tensor(delta_logz)
        delta_logz = delta_logz.float()
        if delta_logz.shape[0] != tokenizer.vocab_size:
            raise ValueError(
                f"delta_logz vocab mismatch at {cp}: {delta_logz.shape[0]} vs tokenizer {tokenizer.vocab_size}"
            )

        entry: dict[str, object] = {
            "step": step,
            "cumulative_reward_evals": step,
            "checkpoint": str(cp),
        }

        if raw_head:
            raw_bias = center_delta(delta_logz) if mean_zero else delta_logz
            raw_metrics = _eval_bias(raw_bias)
            if log_samples:
                _write_predictions(
                    raw_metrics.pop("predictions"),
                    out_dir / f"val_predictions_step_{step}_raw_logz.jsonl",
                )
            entry["val_correctness_logz"] = raw_metrics["val_correctness"]
            entry["val_mean_reward_logz"] = raw_metrics["val_mean_reward"]
            entry["val_mean_gen_length_logz"] = raw_metrics["val_mean_gen_length"]
            entry["val_num_correct_logz"] = raw_metrics["val_num_correct"]

        if cluster_head and cluster_map is not None:
            cluster_bias_np = _cluster_aggregate(delta_logz.cpu().numpy().astype(np.float64), cluster_map, k_clusters)
            cluster_bias = torch.from_numpy(cluster_bias_np).float()
            cluster_bias = center_delta(cluster_bias) if mean_zero else cluster_bias
            cluster_metrics = _eval_bias(cluster_bias)
            if log_samples:
                _write_predictions(
                    cluster_metrics.pop("predictions"),
                    out_dir / f"val_predictions_step_{step}_cluster_logz.jsonl",
                )
            entry["val_correctness_cluster_logz"] = cluster_metrics["val_correctness"]
            entry["val_mean_reward_cluster_logz"] = cluster_metrics["val_mean_reward"]
            entry["val_mean_gen_length_cluster_logz"] = cluster_metrics["val_mean_gen_length"]
            entry["val_num_correct_cluster_logz"] = cluster_metrics["val_num_correct"]

        if ffn_head and ffn is not None and ffn_optimizer is not None and reduced_t is not None:
            if ffn_mode == "scratch":
                # Reinitialize FFN each checkpoint in scratch mode.
                from encoder_model import TokenBiasFFN, parse_hidden_dims

                hidden_dims = parse_hidden_dims(get_str(cfg, "ENCODER_FFN_HIDDEN_DIMS", "256,64"))
                activation = get_str(cfg, "ENCODER_FFN_ACTIVATION", "ReLU")
                dropout = get_float(cfg, "ENCODER_FFN_DROPOUT", 0.0)
                use_layernorm = get_bool(cfg, "ENCODER_FFN_USE_LAYERNORM", False)
                enc_optimizer_name = get_str(cfg, "ENCODER_OPTIMIZER", "Adam")
                enc_lr = get_float(cfg, "ENCODER_LR", 0.001)
                enc_weight_decay = get_float(cfg, "ENCODER_WEIGHT_DECAY", 0.0)
                input_dim = reduced_t.shape[1]
                ffn = TokenBiasFFN(
                    input_dim, hidden_dims, activation, dropout, use_layernorm
                ).to(eval_device)
                opt_cls = getattr(torch.optim, enc_optimizer_name)
                ffn_optimizer = opt_cls(ffn.parameters(), lr=enc_lr, weight_decay=enc_weight_decay)

            state_path = cp.with_name(cp.stem + "_state.pt")
            if state_path.exists():
                state_payload = torch.load(str(state_path), map_location="cpu", weights_only=False)
                visited_np = state_payload.get("visited")
                if isinstance(visited_np, np.ndarray):
                    visited_mask = torch.from_numpy(visited_np[: tokenizer.vocab_size]).float().to(
                        eval_device
                    )
                else:
                    visited_mask = torch.ones(
                        tokenizer.vocab_size, dtype=torch.float32, device=eval_device
                    )
            else:
                visited_mask = torch.ones(
                    tokenizer.vocab_size, dtype=torch.float32, device=eval_device
                )

            targets_t = delta_logz.to(eval_device)
            enc_convergence = get_float(cfg, "ENCODER_CONVERGENCE_THRESHOLD", 1e-6)
            enc_max_epochs = get_int(cfg, "ENCODER_MAX_EPOCHS", 1000)
            enc_loss, enc_loss_mse, enc_loss_l2 = _train_ffn_to_convergence(
                ffn,
                ffn_optimizer,
                reduced_t,
                targets_t,
                visited_mask,
                max_epochs=enc_max_epochs,
                convergence_threshold=enc_convergence,
                delta_l2_coef=delta_l2_coef,
            )
            from encoder_model import materialize_bias_vector

            ffn_bias = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
            ffn_metrics = _eval_bias(ffn_bias)
            if log_samples:
                _write_predictions(
                    ffn_metrics.pop("predictions"),
                    out_dir / f"val_predictions_step_{step}_ffn_logz.jsonl",
                )
            entry["encoder_logz_loss"] = enc_loss
            entry["encoder_logz_loss_mse"] = enc_loss_mse
            entry["encoder_logz_loss_l2"] = enc_loss_l2
            entry["ffn_delta_l2_coef"] = delta_l2_coef
            entry["val_correctness_ffn_logz"] = ffn_metrics["val_correctness"]
            entry["val_mean_reward_ffn_logz"] = ffn_metrics["val_mean_reward"]
            entry["val_mean_gen_length_ffn_logz"] = ffn_metrics["val_mean_gen_length"]
            entry["val_num_correct_ffn_logz"] = ffn_metrics["val_num_correct"]
            log.info(
                "Step %s FFN(logZ) loss_total=%.6g mse=%.6g l2=%.6g coef=%g",
                step,
                enc_loss,
                enc_loss_mse,
                enc_loss_l2,
                delta_l2_coef,
            )

        # Canonical primary metric used for sorting/reporting.
        for suffix in ("_logz", "_ffn_logz", "_cluster_logz"):
            key = f"val_correctness{suffix}"
            if key in entry:
                entry["val_correctness"] = entry[key]
                entry["val_mean_reward"] = entry[f"val_mean_reward{suffix}"]
                entry["val_mean_gen_length"] = entry[f"val_mean_gen_length{suffix}"]
                entry["val_num_correct"] = entry[f"val_num_correct{suffix}"]
                break

        rows.append(entry)
        writer.write(entry)
        writer._fp.flush()
        if plot_writer is not None:
            plot_writer.update_tex(str(metrics_path), step=len(rows))
            plot_writer.compile_pdf(step=len(rows))

    writer.close()
    if plot_writer is not None:
        plot_writer.update_tex(str(metrics_path), step=len(rows))
        plot_writer.compile_pdf(step=len(rows))

    df = pd.DataFrame(rows)
    df = df.sort_values("val_correctness", ascending=False)
    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)
    with jsonlines.open(str(out_dir / "per_checkpoint_metrics.jsonl"), mode="w") as w:
        for _, row in df.iterrows():
            w.write(row.to_dict())

    best = df.iloc[0]
    best_path = best["checkpoint"]
    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(best_path))
    log.info(
        f"Best logZ checkpoint: {best_path} "
        f"(val_correctness={best['val_correctness']:.4f})"
    )

    print("\n=== LogZ Checkpoint Evaluation Summary ===")
    print(df[["step", "val_correctness", "val_num_correct", "checkpoint"]].to_string(index=False))
    print(f"\nBest: step={best['step']}, val_correctness={best['val_correctness']:.4f}")
    print(f"Artifacts: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate checkpoint deltas on a validation split.")
    parser.add_argument("--run-dir", default="", help="Optional run directory; uses <run-dir>/checkpoints.")
    parser.add_argument("--logz-only", action="store_true", help="Use stored checkpoint delta_logz only.")
    args = parser.parse_args()

    cfg = load_config()
    validate_runtime_config(cfg)
    run_dir = args.run_dir or os.environ.get("CP_EVAL_RUN_DIR", "") or get_str(cfg, "CP_EVAL_RUN_DIR", "")
    ckpt_root_cfg = get_str(cfg, "CP_EVAL_CHECKPOINT_ROOT", "delta/outputs")
    ckpt_root = _resolve_ckpt_root(run_dir, ckpt_root_cfg)
    ckpt_glob = get_str(cfg, "CP_EVAL_GLOB", "checkpoint_evals_*")
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    eval_split = get_str(cfg, "CP_EVAL_SPLIT", "valid")
    logz_only = bool(args.logz_only or get_bool(cfg, "CP_EVAL_LOGZ_ONLY", False))
    problems = load_problems_from_yaml(split_yaml, eval_split)

    checkpoints = discover_checkpoints(ckpt_root, ckpt_glob)
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {ckpt_root} with pattern {ckpt_glob}"
        )
    log.info(f"Found {len(checkpoints)} checkpoints")
    log.info(f"Evaluating on {len(problems)} {eval_split} examples")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    val_indices = [
        {"hf_split": p.get("hf_split", "test"), "index": p["index"]}
        for p in problems
    ]

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    base_out = Path(run_dir) if run_dir else (ckpt_root.parent if ckpt_root.name == "checkpoints" else ckpt_root)
    out_dir = base_out / ("checkpoint_eval_logz" if logz_only else "checkpoint_eval") / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    save_metadata(
        out_dir / "metadata.json",
        {
            "val_indices": val_indices,
            "num_checkpoints": len(checkpoints),
            "model_name": model_name,
            "eval_split": eval_split,
            "timestamp": timestamp,
            "ckpt_root": str(ckpt_root),
            "logz_only": logz_only,
            "ffn_delta_l2_coef": get_float(cfg, "DELTA_L2_COEF", 0.0),
        },
    )
    with open(out_dir / "resolved_val_indices.json", "w") as f:
        json.dump(val_indices, f)

    log.info(f"Loading model: {model_name}")
    model = load_causal_lm(
        model_name,
        trust_remote_code=trust_remote,
        torch_dtype=torch.float16,
        device_map=device,
        tokenizer=tokenizer,
    )
    model.eval()

    if logz_only:
        _run_logz_only_eval(
            cfg=cfg,
            ckpt_root=ckpt_root,
            checkpoints=checkpoints,
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            out_dir=out_dir,
            max_length=max_length,
        )
        del model
        torch.cuda.empty_cache()
        return

    rows = []
    for cp in tqdm(checkpoints, desc="eval-cp"):
        step = extract_step(cp.name)
        log.info(f"Evaluating {cp.name} (step={step})")

        proc = DeltaLogitsProcessor.from_checkpoint(cp, model_name, vocab_size)
        verify_processor(
            proc,
            vocab_size,
            str(cp),
            model_name,
            out_dir / f"verification_{cp.stem}.json",
        )

        metrics = _evaluate_with_bias(
            model,
            tokenizer,
            proc.delta,
            problems,
            max_length,
        )
        metrics["checkpoint"] = str(cp)
        metrics["step"] = step

        ckpt_data = torch.load(str(cp), map_location="cpu", weights_only=False)
        if isinstance(ckpt_data, dict) and "delta_logz" in ckpt_data:
            metadata = ckpt_data.get("metadata") if isinstance(ckpt_data.get("metadata"), dict) else {}
            if str(metadata.get("value_domain", "delta")) != "delta":
                continue
            logz_delta = ckpt_data["delta_logz"]
            if not isinstance(logz_delta, torch.Tensor):
                logz_delta = torch.tensor(logz_delta)
            logz_metrics = _evaluate_with_bias(
                model,
                tokenizer,
                logz_delta.float(),
                problems,
                max_length,
            )
            metrics["exact_match_logz"] = logz_metrics["exact_match"]
            metrics["correct_logz"] = logz_metrics["correct"]
            log.info(f"  logZ: exact_match={metrics['exact_match_logz']:.4f}")

        rows.append(metrics)

    del model
    torch.cuda.empty_cache()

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

    print("\n=== Checkpoint Evaluation Summary ===")
    print(df[["step", "exact_match", "correct", "total", "checkpoint"]].to_string(index=False))
    print(f"\nBest: step={best['step']}, exact_match={best['exact_match']:.4f}")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
