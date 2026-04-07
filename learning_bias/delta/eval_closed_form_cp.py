#!/usr/bin/env python3
"""Evaluate one closed-form checkpoint with selectable heads and modes."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_str,
    load_config,
    require_designation,
    write_config_snapshot,
)
from dataset_subset import load_problems_from_yaml
from reinforce_common import center_delta
from val_evaluator import evaluate_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _cluster_aggregate(values: np.ndarray, cluster_map: np.ndarray, k: int) -> np.ndarray:
    beta = np.zeros(k, dtype=np.float64)
    for i in range(k):
        mask = cluster_map == i
        if mask.any():
            beta[i] = float(np.mean(values[mask]))
    return beta[cluster_map]


def _to_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.tensor(x).float()


def _resolve_heads(ckpt: dict, want_q: bool, want_logz: bool) -> dict[str, torch.Tensor]:
    if "delta" not in ckpt:
        raise ValueError("Checkpoint missing required 'delta' tensor")
    meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
    md_q_enable = meta.get("q_enable")
    md_logz_enable = meta.get("logz_enable")

    out: dict[str, torch.Tensor] = {}
    delta = _to_tensor(ckpt["delta"])

    if want_q:
        if md_q_enable is False:
            raise ValueError("Q requested but checkpoint metadata marks q_enable=False")
        if md_q_enable is True or "delta_logz" in ckpt:
            out["q"] = delta
        else:
            raise ValueError("Q requested but checkpoint does not reliably expose Q values")

    if want_logz:
        if "delta_logz" in ckpt:
            out["logz"] = _to_tensor(ckpt["delta_logz"])
        elif md_logz_enable is True and md_q_enable is False:
            out["logz"] = delta
        else:
            raise ValueError("log(z) requested but checkpoint has no log(z) values")

    return out


def _build_ffn_from_cfg(cfg: dict[str, str], prefix: str, input_dim: int, device: str):
    from encoder_model import TokenBiasFFN, parse_hidden_dims

    hidden_dims = parse_hidden_dims(get_str(cfg, f"{prefix}_FFN_HIDDEN_DIMS", "256,64"))
    activation = get_str(cfg, f"{prefix}_FFN_ACTIVATION", "ReLU")
    dropout = get_float(cfg, f"{prefix}_FFN_DROPOUT", 0.0)
    use_layernorm = get_bool(cfg, f"{prefix}_FFN_USE_LAYERNORM", False)
    optimizer_name = get_str(cfg, f"{prefix}_FFN_OPTIMIZER", "Adam")
    lr = get_float(cfg, f"{prefix}_FFN_LR", 0.001)
    weight_decay = get_float(cfg, f"{prefix}_FFN_WEIGHT_DECAY", 0.0)

    ffn = TokenBiasFFN(input_dim, hidden_dims, activation, dropout, use_layernorm).to(device)
    opt_cls = getattr(torch.optim, optimizer_name)
    opt = opt_cls(ffn.parameters(), lr=lr, weight_decay=weight_decay)
    cfg_view = {
        "hidden_dims": hidden_dims,
        "activation": activation,
        "dropout": dropout,
        "use_layernorm": use_layernorm,
    }
    return ffn, opt, cfg_view


def _fit_ffn_with_intervals(
    *,
    ffn,
    optimizer,
    reduced_t: torch.Tensor,
    targets_t: torch.Tensor,
    max_epochs: int,
    threshold: float,
    interval: int,
    delta_l2_coef: float,
    eval_cb,
):
    rows: list[dict] = []
    ffn.train()
    final_total_loss = float("inf")
    final_mse_loss = float("inf")
    final_l2_loss = 0.0
    for epoch in range(1, max_epochs + 1):
        pred = ffn(reduced_t).squeeze(-1)
        mse_loss = torch.mean((pred - targets_t) ** 2)
        l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
        loss = mse_loss + (delta_l2_coef * l2_loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_total_loss = float(loss.item())
        final_mse_loss = float(mse_loss.item())
        final_l2_loss = float(l2_loss.item())

        if interval > 0 and (epoch % interval == 0 or final_total_loss < threshold or epoch == max_epochs):
            rows.append(
                eval_cb(
                    epoch=epoch,
                    total_loss=final_total_loss,
                    mse_loss=final_mse_loss,
                    l2_loss=final_l2_loss,
                )
            )

        if final_total_loss < threshold:
            break

    return final_total_loss, final_mse_loss, final_l2_loss, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one closed-form checkpoint")
    parser.add_argument("--checkpoint", default="", help="Optional checkpoint override")
    parser.add_argument("--split", default="", help="Optional split override")
    args = parser.parse_args()

    cfg = load_config()
    require_designation(cfg, "eval-closed-form-cp")

    checkpoint_path = args.checkpoint or get_str(cfg, "EVAL_CF_CHECKPOINT_PATH", "")
    if not checkpoint_path:
        raise ValueError("EVAL_CF_CHECKPOINT_PATH is required")
    cp = Path(checkpoint_path)
    if not cp.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cp}")

    want_q = get_bool(cfg, "EVAL_CF_HEAD_Q", True)
    want_logz = get_bool(cfg, "EVAL_CF_HEAD_LOGZ", False)
    if not (want_q or want_logz):
        raise ValueError("Enable at least one head: EVAL_CF_HEAD_Q or EVAL_CF_HEAD_LOGZ")

    mode_raw = get_bool(cfg, "EVAL_CF_MODE_RAW", True)
    mode_cluster = get_bool(cfg, "EVAL_CF_MODE_CLUSTER", False)
    mode_ffn = get_bool(cfg, "EVAL_CF_MODE_FFN", False)
    if not (mode_raw or mode_cluster or mode_ffn):
        raise ValueError("Enable at least one mode: raw/cluster/ffn")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")
    split = args.split or get_str(cfg, "EVAL_CF_SPLIT", "valid")
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    eval_cf_ffn_delta_l2_coef = get_float(cfg, "EVAL_CF_FFN_DELTA_L2_COEF", 0.0)
    log.info(
        "Starting eval-closed-form-cp: checkpoint=%s split=%s heads(q=%s,logz=%s) modes(raw=%s,cluster=%s,ffn=%s)",
        cp,
        split,
        want_q,
        want_logz,
        mode_raw,
        mode_cluster,
        mode_ffn,
    )
    log.info("Model=%s devices=%s trust_remote=%s", model_name, devices, trust_remote)

    if not split_yaml or not Path(split_yaml).exists():
        raise FileNotFoundError(f"SPLIT_YAML_PATH not found: {split_yaml!r}")
    log.info("Loading split from %s (subset=%s)", split_yaml, split)
    problems = load_problems_from_yaml(split_yaml, split)
    log.info("Loaded %d validation problems", len(problems))

    ckpt = torch.load(str(cp), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError("Only dict-style .pt checkpoints are supported")
    head_vectors = _resolve_heads(ckpt, want_q, want_logz)
    log.info("Resolved checkpoint heads: %s", sorted(head_vectors.keys()))

    meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
    reward_mode = str(meta.get("reward_mode") or meta.get("reward_fn") or "").strip()
    if not reward_mode:
        raise ValueError(
            "Checkpoint metadata is missing reward mode. Expected metadata['reward_mode'] "
            "or metadata['reward_fn']."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    log.info("Tokenizer ready (vocab_size=%d)", tokenizer.vocab_size)

    use_pool = len(devices) > 1 and all(d.startswith("cuda:") for d in devices)
    model = None
    pool = None
    if use_pool:
        from gpu_worker_pool import GPUWorkerPool

        log.info("Using distributed GPU worker pool across devices=%s", devices)
        pool = GPUWorkerPool(devices, model_name, trust_remote)
    else:
        log.info("Loading single-process model on device=%s", device)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch.float16,
            device_map=device,
        )
        model.eval()
        log.info("Model ready in single-process mode")

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_closed_form_cp" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)

    metrics_path = out_dir / "train_log.jsonl"
    metrics_writer = jsonlines.open(str(metrics_path), mode="w")
    plot_enable = get_bool(cfg, "EVAL_CF_PLOT_ENABLE", True)
    plot_writer = None
    if plot_enable:
        from plot_writer import PlotWriter

        plot_dir = out_dir / get_str(cfg, "EVAL_CF_PLOT_DIR", "plots")
        pdflatex = get_str(cfg, "EVAL_CF_PDFLATEX_BIN", "pdflatex") or "pdflatex"
        plot_writer = PlotWriter(str(plot_dir), pdflatex)
    log.info("Artifacts directory: %s", out_dir)
    log.info("Online plotting enabled=%s", plot_writer is not None)

    def _update_plot(step: int) -> None:
        if plot_writer is None:
            return
        plot_writer.update_tex(str(metrics_path), step=step)
        plot_writer.compile_pdf(step=step)
        log.info("Plot refreshed/compiled at step=%s", step)

    def _metric_keys(head: str, mode: str) -> tuple[str, str, str]:
        if mode not in {"raw", "cluster", "ffn"}:
            raise ValueError(f"Unknown mode for plotting: {mode}")
        if head == "q":
            suffix = "" if mode == "raw" else f"_{mode}"
        elif head == "logz":
            suffix = "_logz" if mode == "raw" else f"_{mode}_logz"
        else:
            raise ValueError(f"Unknown head for plotting: {head}")
        return (
            f"val_correctness{suffix}",
            f"val_mean_reward{suffix}",
            f"val_mean_gen_length{suffix}",
        )

    save_metadata(
        out_dir / "metadata.json",
        {
            "designation": "eval-closed-form-cp",
            "checkpoint": str(cp),
            "split_yaml": split_yaml,
            "split": split,
            "heads": list(head_vectors.keys()),
            "modes": {"raw": mode_raw, "cluster": mode_cluster, "ffn": mode_ffn},
            "model_name": model_name,
            "reward_mode": reward_mode,
            "ffn_delta_l2_coef": eval_cf_ffn_delta_l2_coef,
            "timestamp": timestamp,
        },
    )

    entry: dict[str, object] = {"checkpoint": str(cp), "step": int(ckpt.get("step", 0))}

    eval_calls = 0

    def _eval_bias(bias: torch.Tensor, label: str) -> dict[str, float]:
        nonlocal eval_calls
        eval_calls += 1
        t0 = time.perf_counter()
        log.info("Validation pass %d start: %s", eval_calls, label)
        if pool is not None:
            result = pool.evaluate_validation_distributed(
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                batch_size=8,
                collect_predictions=False,
            )
        else:
            if model is None:
                raise RuntimeError("Internal error: model is not initialized for single-device evaluation.")
            result = evaluate_validation(
                model,
                tokenizer,
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                collect_predictions=False,
            )
        elapsed = time.perf_counter() - t0
        log.info(
            "Validation pass %d done: %s | val_correctness=%.4f val_reward=%.4f val_len=%.2f elapsed=%.1fs",
            eval_calls,
            label,
            float(result["val_correctness"]),
            float(result["val_mean_reward"]),
            float(result["val_mean_gen_length"]),
            elapsed,
        )
        return result

    cluster_map = None
    k_clusters = 0
    initial_plot_row: dict[str, object] = {
        "step": int(ckpt.get("step", 0)),
        "cumulative_reward_evals": int(ckpt.get("step", 0)),
        "checkpoint": str(cp),
    }
    zero_bias = torch.zeros(tokenizer.vocab_size, dtype=torch.float32)
    baseline_metrics = _eval_bias(zero_bias, label="baseline/checkpoint_0")
    baseline_row: dict[str, object] = {
        "step": 0,
        "cumulative_reward_evals": 0,
        "checkpoint": 0,
        "tag": "checkpoint_0_baseline",
        "val_correctness": baseline_metrics["val_correctness"],
        "val_mean_reward": baseline_metrics["val_mean_reward"],
        "val_mean_gen_length": baseline_metrics["val_mean_gen_length"],
        "val_num_correct": baseline_metrics["val_num_correct"],
    }
    if mode_cluster:
        cluster_map_path = get_str(cfg, "EVAL_CF_CLUSTER_MAP_PATH", "")
        if not cluster_map_path or not Path(cluster_map_path).exists():
            raise FileNotFoundError(f"EVAL_CF_MODE_CLUSTER enabled but cluster map missing: {cluster_map_path!r}")
        cluster_map = np.load(cluster_map_path).astype(np.int64)
        if cluster_map.shape[0] < tokenizer.vocab_size:
            raise ValueError("Cluster map smaller than tokenizer vocab")
        if cluster_map.shape[0] > tokenizer.vocab_size:
            cluster_map = cluster_map[: tokenizer.vocab_size]
        k_clusters = int(cluster_map.max()) + 1
        log.info("Cluster mode enabled with K=%d clusters from %s", k_clusters, cluster_map_path)

    if mode_raw:
        log.info("Evaluating RAW mode")
        for head, vec in head_vectors.items():
            bias = center_delta(vec) if mean_zero else vec
            metrics = _eval_bias(bias, label=f"raw/{head}")
            entry[f"val_correctness_{head}_raw"] = metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_raw"] = metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_raw"] = metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_raw"] = metrics["val_num_correct"]
            k_corr, k_reward, k_len = _metric_keys(head, "raw")
            initial_plot_row[k_corr] = metrics["val_correctness"]
            initial_plot_row[k_reward] = metrics["val_mean_reward"]
            initial_plot_row[k_len] = metrics["val_mean_gen_length"]
            baseline_row[k_corr] = baseline_metrics["val_correctness"]
            baseline_row[k_reward] = baseline_metrics["val_mean_reward"]
            baseline_row[k_len] = baseline_metrics["val_mean_gen_length"]

    if mode_cluster and cluster_map is not None:
        log.info("Evaluating CLUSTER mode")
        for head, vec in head_vectors.items():
            agg = _cluster_aggregate(vec.cpu().numpy().astype(np.float64), cluster_map, k_clusters)
            bias = torch.from_numpy(agg).float()
            bias = center_delta(bias) if mean_zero else bias
            metrics = _eval_bias(bias, label=f"cluster/{head}")
            entry[f"val_correctness_{head}_cluster"] = metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_cluster"] = metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_cluster"] = metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_cluster"] = metrics["val_num_correct"]
            k_corr, k_reward, k_len = _metric_keys(head, "cluster")
            initial_plot_row[k_corr] = metrics["val_correctness"]
            initial_plot_row[k_reward] = metrics["val_mean_reward"]
            initial_plot_row[k_len] = metrics["val_mean_gen_length"]
            baseline_row[k_corr] = baseline_metrics["val_correctness"]
            baseline_row[k_reward] = baseline_metrics["val_mean_reward"]
            baseline_row[k_len] = baseline_metrics["val_mean_gen_length"]

    if mode_ffn:
        for head in head_vectors.keys():
            k_corr, k_reward, k_len = _metric_keys(head, "ffn")
            baseline_row[k_corr] = baseline_metrics["val_correctness"]
            baseline_row[k_reward] = baseline_metrics["val_mean_reward"]
            baseline_row[k_len] = baseline_metrics["val_mean_gen_length"]

    metrics_writer.write(baseline_row)
    metrics_writer._fp.flush()
    log.info(
        "Checkpoint 0 baseline: correctness=%.4f (%d/%d)",
        float(baseline_metrics["val_correctness"]),
        int(baseline_metrics["val_num_correct"]),
        int(baseline_metrics["val_total"]),
    )
    _update_plot(step=0)

    if len(initial_plot_row) > 3:
        metrics_writer.write(initial_plot_row)
        metrics_writer._fp.flush()
        log.info("Wrote initial metrics row for plotting")
        _update_plot(step=int(ckpt.get("step", 0)))

    if mode_ffn:
        from encoder_model import materialize_bias_vector
        from pca_embeddings import extract_and_reduce
        log.info("Evaluating FFN mode")

        pca_enable = get_bool(cfg, "EVAL_CF_FFN_PCA_ENABLE", True)
        pca_dim = get_int(cfg, "EVAL_CF_FFN_PCA_DIM", 128)
        pca_whiten = get_bool(cfg, "EVAL_CF_FFN_PCA_WHITEN", False)
        pca_seed = get_int(cfg, "EVAL_CF_FFN_PCA_RANDOM_STATE", 42)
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
        ffn_device = next(model.parameters()).device if model is not None else device
        reduced_t = torch.from_numpy(reduced).float().to(ffn_device)
        log.info("FFN features ready: dim=%d device=%s", reduced_t.shape[1], ffn_device)

        interval = get_int(cfg, "EVAL_CF_FFN_VAL_INTERVAL", 50)
        max_epochs = get_int(cfg, "EVAL_CF_FFN_MAX_EPOCHS", 1000)
        threshold = get_float(cfg, "EVAL_CF_FFN_CONVERGENCE_THRESHOLD", 1e-6)
        delta_l2_coef = eval_cf_ffn_delta_l2_coef
        log.info("FFN delta-output L2 coefficient: %g", delta_l2_coef)

        for head, vec in head_vectors.items():
            log.info("Training FFN for head=%s", head)
            ffn, opt, ffn_cfg = _build_ffn_from_cfg(cfg, "EVAL_CF", reduced_t.shape[1], ffn_device)
            targets_t = vec.to(ffn_device)

            interval_path = out_dir / f"ffn_interval_{head}.jsonl"
            rows: list[dict] = []

            def _eval_cb(epoch: int, total_loss: float, mse_loss: float, l2_loss: float) -> dict:
                bias = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
                metrics = _eval_bias(bias, label=f"ffn/{head}/epoch_{epoch}")
                k_corr, k_reward, k_len = _metric_keys(head, "ffn")
                plot_row = {
                    "step": epoch,
                    "cumulative_reward_evals": epoch,
                    "checkpoint": str(cp),
                    "head": head,
                    "ffn_loss": total_loss,
                    "ffn_loss_mse": mse_loss,
                    "ffn_loss_l2": l2_loss,
                    "ffn_delta_l2_coef": delta_l2_coef,
                    k_corr: metrics["val_correctness"],
                    k_reward: metrics["val_mean_reward"],
                    k_len: metrics["val_mean_gen_length"],
                }
                metrics_writer.write(plot_row)
                metrics_writer._fp.flush()
                _update_plot(step=epoch)
                row = {
                    "head": head,
                    "epoch": epoch,
                    "ffn_loss": total_loss,
                    "ffn_loss_mse": mse_loss,
                    "ffn_loss_l2": l2_loss,
                    "ffn_delta_l2_coef": delta_l2_coef,
                    **metrics,
                }
                rows.append(row)
                log.info(
                    "FFN interval head=%s epoch=%d loss_total=%.6g mse=%.6g l2=%.6g coef=%g",
                    head,
                    epoch,
                    total_loss,
                    mse_loss,
                    l2_loss,
                    delta_l2_coef,
                )
                return row

            final_loss, final_mse_loss, final_l2_loss, _ = _fit_ffn_with_intervals(
                ffn=ffn,
                optimizer=opt,
                reduced_t=reduced_t,
                targets_t=targets_t,
                max_epochs=max_epochs,
                threshold=threshold,
                interval=interval,
                delta_l2_coef=delta_l2_coef,
                eval_cb=_eval_cb,
            )
            with jsonlines.open(str(interval_path), mode="w") as w:
                for r in rows:
                    w.write(r)

            final_bias = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
            final_metrics = _eval_bias(final_bias, label=f"ffn/{head}/final")
            entry[f"encoder_loss_{head}_ffn"] = final_loss
            entry[f"encoder_loss_mse_{head}_ffn"] = final_mse_loss
            entry[f"encoder_loss_l2_{head}_ffn"] = final_l2_loss
            entry[f"ffn_delta_l2_coef_{head}"] = delta_l2_coef
            k_corr, k_reward, k_len = _metric_keys(head, "ffn")
            entry[k_corr] = final_metrics["val_correctness"]
            entry[k_reward] = final_metrics["val_mean_reward"]
            entry[k_len] = final_metrics["val_mean_gen_length"]
            if head == "q":
                entry["val_num_correct_ffn"] = final_metrics["val_num_correct"]
            elif head == "logz":
                entry["val_num_correct_ffn_logz"] = final_metrics["val_num_correct"]
            entry[f"ffn_config_{head}"] = ffn_cfg

    # canonical fields for summary sorting
    for key in sorted(entry.keys()):
        if key.startswith("val_correctness_"):
            suffix = key[len("val_correctness_") :]
            entry["val_correctness"] = entry[key]
            entry["val_mean_reward"] = entry.get(f"val_mean_reward_{suffix}")
            entry["val_mean_gen_length"] = entry.get(f"val_mean_gen_length_{suffix}")
            entry["val_num_correct"] = entry.get(f"val_num_correct_{suffix}")
            break

    metrics_writer.write(entry)
    metrics_writer.close()
    _update_plot(step=int(ckpt.get("step", 0)))
    log.info("Wrote final metrics row and refreshed plots")

    df = pd.DataFrame([entry])
    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)

    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(cp))

    if pool is not None:
        log.info("Shutting down GPU worker pool")
        pool.shutdown()

    if model is not None:
        del model
        torch.cuda.empty_cache()

    print("\n=== eval-closed-form-cp summary ===")
    print(df[["checkpoint", "val_correctness", "val_num_correct"]].to_string(index=False))
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
