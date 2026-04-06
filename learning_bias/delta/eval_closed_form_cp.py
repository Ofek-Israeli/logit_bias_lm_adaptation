#!/usr/bin/env python3
"""Evaluate one closed-form checkpoint with selectable heads and modes."""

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
    eval_cb,
):
    rows: list[dict] = []
    ffn.train()
    final_loss = float("inf")
    for epoch in range(1, max_epochs + 1):
        pred = ffn(reduced_t).squeeze(-1)
        loss = torch.mean((pred - targets_t) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

        if interval > 0 and (epoch % interval == 0 or final_loss < threshold or epoch == max_epochs):
            rows.append(eval_cb(epoch=epoch, loss=final_loss))

        if final_loss < threshold:
            break

    return final_loss, rows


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

    if not split_yaml or not Path(split_yaml).exists():
        raise FileNotFoundError(f"SPLIT_YAML_PATH not found: {split_yaml!r}")
    problems = load_problems_from_yaml(split_yaml, split)

    ckpt = torch.load(str(cp), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError("Only dict-style .pt checkpoints are supported")
    head_vectors = _resolve_heads(ckpt, want_q, want_logz)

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

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=trust_remote,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()

    pool = None
    if len(devices) > 1 and all(d.startswith("cuda:") for d in devices):
        from gpu_worker_pool import GPUWorkerPool

        pool = GPUWorkerPool(devices, model_name, trust_remote)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_closed_form_cp" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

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
            "timestamp": timestamp,
        },
    )

    entry: dict[str, object] = {"checkpoint": str(cp), "step": int(ckpt.get("step", 0))}

    def _eval_bias(bias: torch.Tensor) -> dict[str, float]:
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
                collect_predictions=False,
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
            collect_predictions=False,
        )

    cluster_map = None
    k_clusters = 0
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

    if mode_raw:
        for head, vec in head_vectors.items():
            bias = center_delta(vec) if mean_zero else vec
            metrics = _eval_bias(bias)
            entry[f"val_correctness_{head}_raw"] = metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_raw"] = metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_raw"] = metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_raw"] = metrics["val_num_correct"]

    if mode_cluster and cluster_map is not None:
        for head, vec in head_vectors.items():
            agg = _cluster_aggregate(vec.cpu().numpy().astype(np.float64), cluster_map, k_clusters)
            bias = torch.from_numpy(agg).float()
            bias = center_delta(bias) if mean_zero else bias
            metrics = _eval_bias(bias)
            entry[f"val_correctness_{head}_cluster"] = metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_cluster"] = metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_cluster"] = metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_cluster"] = metrics["val_num_correct"]

    if mode_ffn:
        from encoder_model import materialize_bias_vector
        from pca_embeddings import extract_and_reduce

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
        reduced_t = torch.from_numpy(reduced).float().to(next(model.parameters()).device)

        interval = get_int(cfg, "EVAL_CF_FFN_VAL_INTERVAL", 50)
        max_epochs = get_int(cfg, "EVAL_CF_FFN_MAX_EPOCHS", 1000)
        threshold = get_float(cfg, "EVAL_CF_FFN_CONVERGENCE_THRESHOLD", 1e-6)

        for head, vec in head_vectors.items():
            ffn, opt, ffn_cfg = _build_ffn_from_cfg(cfg, "EVAL_CF", reduced_t.shape[1], next(model.parameters()).device)
            targets_t = vec.to(next(model.parameters()).device)

            interval_path = out_dir / f"ffn_interval_{head}.jsonl"
            rows: list[dict] = []

            def _eval_cb(epoch: int, loss: float) -> dict:
                bias = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
                metrics = _eval_bias(bias)
                row = {
                    "head": head,
                    "epoch": epoch,
                    "ffn_loss": loss,
                    **metrics,
                }
                rows.append(row)
                return row

            final_loss, _ = _fit_ffn_with_intervals(
                ffn=ffn,
                optimizer=opt,
                reduced_t=reduced_t,
                targets_t=targets_t,
                max_epochs=max_epochs,
                threshold=threshold,
                interval=interval,
                eval_cb=_eval_cb,
            )
            with jsonlines.open(str(interval_path), mode="w") as w:
                for r in rows:
                    w.write(r)

            final_bias = materialize_bias_vector(ffn, reduced_t, center=mean_zero)
            final_metrics = _eval_bias(final_bias)
            entry[f"encoder_loss_{head}_ffn"] = final_loss
            entry[f"val_correctness_{head}_ffn"] = final_metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_ffn"] = final_metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_ffn"] = final_metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_ffn"] = final_metrics["val_num_correct"]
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

    with jsonlines.open(str(out_dir / "train_log.jsonl"), mode="w") as w:
        w.write(entry)

    df = pd.DataFrame([entry])
    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)

    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(cp))

    if pool is not None:
        pool.shutdown()

    del model
    torch.cuda.empty_cache()

    print("\n=== eval-closed-form-cp summary ===")
    print(df[["checkpoint", "val_correctness", "val_num_correct"]].to_string(index=False))
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
