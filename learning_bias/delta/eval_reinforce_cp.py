#!/usr/bin/env python3
"""Evaluate multiple checkpoint paths with online plotting."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import extract_step, save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_str,
    load_config,
    require_designation,
    require_split_yaml_path,
    validate_runtime_config,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from model_load_utils import load_causal_lm
from reinforce_common import center_delta
from val_evaluator import evaluate_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _parse_checkpoint_paths(raw: str) -> list[Path]:
    out = [Path(p.strip()).expanduser() for p in raw.split(",") if p.strip()]
    if not out:
        raise ValueError("EVAL_RF_CHECKPOINT_PATHS must contain at least one path")
    for p in out:
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint path not found: {p}")
    return out


def _to_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.tensor(x).float()


def _cluster_aggregate(values: np.ndarray, cluster_map: np.ndarray, k: int) -> np.ndarray:
    beta = np.zeros(k, dtype=np.float64)
    for i in range(k):
        mask = cluster_map == i
        if mask.any():
            beta[i] = float(np.mean(values[mask]))
    return beta[cluster_map]


def _parse_split_yaml_from_config_snapshot(config_path: Path) -> str:
    if not config_path.exists():
        return ""
    pat = re.compile(r'^CONFIG_SPLIT_YAML_PATH=(.*)$')
    for line in config_path.read_text().splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        val = m.group(1).strip()
        if val.startswith('"') and val.endswith('"'):
            val = val[1:-1]
        return val
    return ""


def _expected_ffn_config(cfg: dict[str, str], prefix: str) -> dict[str, object]:
    from encoder_model import parse_hidden_dims

    return {
        "hidden_dims": parse_hidden_dims(get_str(cfg, f"{prefix}_FFN_HIDDEN_DIMS", "256,64")),
        "activation": get_str(cfg, f"{prefix}_FFN_ACTIVATION", "ReLU"),
        "dropout": get_float(cfg, f"{prefix}_FFN_DROPOUT", 0.0),
        "use_layernorm": get_bool(cfg, f"{prefix}_FFN_USE_LAYERNORM", False),
    }


def _check_ffn_compatibility(expected: dict[str, object], found: dict | None, cp: Path) -> None:
    if not isinstance(found, dict):
        raise ValueError(f"FFN mode requires ffn_config metadata; not found for checkpoint: {cp}")
    diffs = []
    for k, v in expected.items():
        if found.get(k) != v:
            diffs.append(f"{k}: expected={v!r}, found={found.get(k)!r}")
    if diffs:
        raise ValueError(f"FFN incompatibility for {cp}: " + "; ".join(diffs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multiple checkpoints with online plotting")
    parser.add_argument("--checkpoints", default="", help="Optional comma-separated checkpoint list override")
    args = parser.parse_args()

    cfg = load_config()
    validate_runtime_config(cfg)
    require_designation(cfg, "eval-reinforce-cp")

    raw_paths = args.checkpoints or get_str(cfg, "EVAL_RF_CHECKPOINT_PATHS", "")
    checkpoints = _parse_checkpoint_paths(raw_paths)

    mode_raw = get_bool(cfg, "EVAL_RF_MODE_RAW", True)
    mode_cluster = get_bool(cfg, "EVAL_RF_MODE_CLUSTER", False)
    mode_ffn = get_bool(cfg, "EVAL_RF_MODE_FFN", False)
    if not (mode_raw or mode_cluster or mode_ffn):
        raise ValueError("Enable at least one mode: raw/cluster/ffn")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    eval_split = get_str(cfg, "EVAL_RF_SPLIT", "valid")
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    global_split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    log_samples = get_bool(cfg, "EVAL_RF_LOG_SAMPLES", True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = load_causal_lm(
        model_name,
        trust_remote_code=trust_remote,
        torch_dtype=torch.float16,
        device_map=device,
        tokenizer=tokenizer,
    )
    model.eval()

    pool = None
    if len(devices) > 1 and all(d.startswith("cuda:") for d in devices):
        from gpu_worker_pool import GPUWorkerPool

        pool = GPUWorkerPool(devices, model_name, trust_remote)

    cluster_map = None
    k_clusters = 0
    if mode_cluster:
        cluster_map_path = get_str(cfg, "EVAL_RF_CLUSTER_MAP_PATH", "")
        if not cluster_map_path or not Path(cluster_map_path).exists():
            raise FileNotFoundError("EVAL_RF_MODE_CLUSTER is enabled but EVAL_RF_CLUSTER_MAP_PATH is missing")
        cluster_map = np.load(cluster_map_path).astype(np.int64)
        if cluster_map.shape[0] < tokenizer.vocab_size:
            raise ValueError("Cluster map smaller than tokenizer vocab")
        if cluster_map.shape[0] > tokenizer.vocab_size:
            cluster_map = cluster_map[: tokenizer.vocab_size]
        k_clusters = int(cluster_map.max()) + 1

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_reinforce_cp" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, global_split_yaml)

    metrics_path = out_dir / "train_log.jsonl"
    writer = jsonlines.open(str(metrics_path), mode="w")

    plot_enable = get_bool(cfg, "EVAL_RF_PLOT_ENABLE", True)
    plot_writer = None
    if plot_enable:
        from plot_writer import PlotWriter

        plot_dir = out_dir / get_str(cfg, "EVAL_RF_PLOT_DIR", "plots")
        pdflatex = get_str(cfg, "EVAL_RF_PDFLATEX_BIN", "pdflatex") or "pdflatex"
        plot_writer = PlotWriter(str(plot_dir), pdflatex)

    expected_ffn = _expected_ffn_config(cfg, "EVAL_RF") if mode_ffn else {}
    require_compat = get_bool(cfg, "EVAL_RF_FFN_REQUIRE_COMPAT", True)

    rows: list[dict] = []
    baseline_done = False
    baseline_split_yaml = ""

    for idx, cp in enumerate(tqdm(checkpoints, desc="eval-reinforce-cp"), start=1):
        ckpt = torch.load(str(cp), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "delta" not in ckpt:
            raise ValueError(f"Checkpoint must be dict with 'delta': {cp}")

        run_dir = cp.parent.parent
        split_yaml = ""
        meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
        value_domain = str(meta.get("value_domain", "delta"))
        if value_domain != "delta":
            raise ValueError(
                f"Checkpoint {cp} has value_domain={value_domain!r}; convert to delta before eval_reinforce_cp."
            )
        reward_mode = str(meta.get("reward_mode") or meta.get("reward_fn") or "").strip()
        if not reward_mode:
            raise ValueError(
                f"Checkpoint metadata missing reward mode (reward_mode/reward_fn): {cp}"
            )
        if isinstance(meta, dict):
            split_yaml = str(meta.get("split_yaml", "") or "")
        if not split_yaml:
            split_yaml = _parse_split_yaml_from_config_snapshot(run_dir / "config_used.cfg")
        if not split_yaml:
            split_yaml = global_split_yaml
        if not split_yaml or not Path(split_yaml).exists():
            raise FileNotFoundError(f"Could not resolve split YAML for checkpoint {cp}")

        problems = load_problems_from_yaml(split_yaml, eval_split)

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
                    collect_predictions=log_samples,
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
                collect_predictions=log_samples,
            )

        if not baseline_done:
            zero_bias = torch.zeros(tokenizer.vocab_size, dtype=torch.float32)
            baseline_metrics = _eval_bias(zero_bias)
            baseline_entry: dict[str, object] = {
                "step": 0,
                "cumulative_reward_evals": 0,
                "checkpoint": 0,
                "split_yaml": split_yaml,
                "split": eval_split,
                "reward_mode": reward_mode,
                "tag": "checkpoint_0_baseline",
                "val_correctness": baseline_metrics["val_correctness"],
                "val_mean_reward": baseline_metrics["val_mean_reward"],
                "val_mean_gen_length": baseline_metrics["val_mean_gen_length"],
                "val_num_correct": baseline_metrics["val_num_correct"],
            }
            if mode_cluster:
                baseline_entry["val_correctness_cluster"] = baseline_metrics["val_correctness"]
                baseline_entry["val_mean_reward_cluster"] = baseline_metrics["val_mean_reward"]
                baseline_entry["val_mean_gen_length_cluster"] = baseline_metrics["val_mean_gen_length"]
                baseline_entry["val_num_correct_cluster"] = baseline_metrics["val_num_correct"]
            if mode_ffn:
                baseline_entry["val_correctness_ffn"] = baseline_metrics["val_correctness"]
                baseline_entry["val_mean_reward_ffn"] = baseline_metrics["val_mean_reward"]
                baseline_entry["val_mean_gen_length_ffn"] = baseline_metrics["val_mean_gen_length"]
                baseline_entry["val_num_correct_ffn"] = baseline_metrics["val_num_correct"]
            writer.write(baseline_entry)
            writer._fp.flush()
            baseline_done = True
            baseline_split_yaml = split_yaml
            log.info(
                "Checkpoint 0 baseline: correctness=%.4f (%d/%d)",
                float(baseline_metrics["val_correctness"]),
                int(baseline_metrics["val_num_correct"]),
                int(baseline_metrics["val_total"]),
            )
            if plot_writer is not None:
                plot_writer.update_tex(str(metrics_path), step=0)
                plot_writer.compile_pdf(step=0)
        elif split_yaml != baseline_split_yaml:
            log.warning(
                "Checkpoint %s resolved split_yaml=%s which differs from checkpoint 0 baseline split_yaml=%s",
                cp,
                split_yaml,
                baseline_split_yaml,
            )

        entry: dict[str, object] = {
            "step": extract_step(cp.name) or idx,
            "cumulative_reward_evals": extract_step(cp.name) or idx,
            "checkpoint": str(cp),
            "split_yaml": split_yaml,
            "split": eval_split,
            "reward_mode": reward_mode,
        }

        raw_delta = _to_tensor(ckpt["delta"])

        if mode_raw:
            raw_bias = center_delta(raw_delta) if mean_zero else raw_delta
            m = _eval_bias(raw_bias)
            if log_samples:
                preds = m.pop("predictions")
                with jsonlines.open(str(out_dir / f"val_predictions_step_{entry['step']}_raw.jsonl"), mode="w") as w:
                    for p in preds:
                        w.write(p)
            entry["val_correctness"] = m["val_correctness"]
            entry["val_mean_reward"] = m["val_mean_reward"]
            entry["val_mean_gen_length"] = m["val_mean_gen_length"]
            entry["val_num_correct"] = m["val_num_correct"]

        if mode_cluster and cluster_map is not None:
            cluster_delta = _cluster_aggregate(raw_delta.cpu().numpy().astype(np.float64), cluster_map, k_clusters)
            cluster_bias = torch.from_numpy(cluster_delta).float()
            cluster_bias = center_delta(cluster_bias) if mean_zero else cluster_bias
            m = _eval_bias(cluster_bias)
            if log_samples:
                preds = m.pop("predictions")
                with jsonlines.open(str(out_dir / f"val_predictions_step_{entry['step']}_cluster.jsonl"), mode="w") as w:
                    for p in preds:
                        w.write(p)
            entry["val_correctness_cluster"] = m["val_correctness"]
            entry["val_mean_reward_cluster"] = m["val_mean_reward"]
            entry["val_mean_gen_length_cluster"] = m["val_mean_gen_length"]
            entry["val_num_correct_cluster"] = m["val_num_correct"]
            if "val_correctness" not in entry:
                entry["val_correctness"] = m["val_correctness"]
                entry["val_mean_reward"] = m["val_mean_reward"]
                entry["val_mean_gen_length"] = m["val_mean_gen_length"]
                entry["val_num_correct"] = m["val_num_correct"]

        if mode_ffn:
            ffn_cp = cp.with_name(cp.stem + "_ffn.pt")
            if not ffn_cp.exists() and require_compat:
                raise ValueError(f"FFN mode requires compatible checkpoint sidecar: {ffn_cp}")

            ffn_delta = None
            if ffn_cp.exists():
                ffn_data = torch.load(str(ffn_cp), map_location="cpu", weights_only=False)
                if not isinstance(ffn_data, dict):
                    raise ValueError(f"Invalid FFN checkpoint payload: {ffn_cp}")
                _check_ffn_compatibility(expected_ffn, ffn_data.get("ffn_config"), cp)
                if "ffn_delta" in ffn_data:
                    ffn_delta = _to_tensor(ffn_data["ffn_delta"])
                elif "model_state" in ffn_data:
                    from encoder_model import TokenBiasFFN, materialize_bias_vector
                    from pca_embeddings import extract_and_reduce

                    pca_enable = get_bool(cfg, "EVAL_RF_FFN_PCA_ENABLE", True)
                    pca_dim = get_int(cfg, "EVAL_RF_FFN_PCA_DIM", 128)
                    pca_whiten = get_bool(cfg, "EVAL_RF_FFN_PCA_WHITEN", False)
                    pca_seed = get_int(cfg, "EVAL_RF_FFN_PCA_RANDOM_STATE", 42)
                    reduced, _pca, _raw = extract_and_reduce(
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

                    hidden_dims = expected_ffn["hidden_dims"]
                    activation = str(expected_ffn["activation"])
                    dropout = float(expected_ffn["dropout"])
                    use_layernorm = bool(expected_ffn["use_layernorm"])
                    ffn = TokenBiasFFN(reduced_t.shape[1], hidden_dims, activation, dropout, use_layernorm).to(
                        next(model.parameters()).device
                    )
                    ffn.load_state_dict(ffn_data["model_state"])
                    ffn_delta = materialize_bias_vector(ffn, reduced_t, center=mean_zero)

            if ffn_delta is None:
                raise ValueError(f"Could not materialize FFN delta for {cp}")

            m = _eval_bias(ffn_delta)
            if log_samples:
                preds = m.pop("predictions")
                with jsonlines.open(str(out_dir / f"val_predictions_step_{entry['step']}_ffn.jsonl"), mode="w") as w:
                    for p in preds:
                        w.write(p)
            entry["val_correctness_ffn"] = m["val_correctness"]
            entry["val_mean_reward_ffn"] = m["val_mean_reward"]
            entry["val_mean_gen_length_ffn"] = m["val_mean_gen_length"]
            entry["val_num_correct_ffn"] = m["val_num_correct"]
            if "val_correctness" not in entry:
                entry["val_correctness"] = m["val_correctness"]
                entry["val_mean_reward"] = m["val_mean_reward"]
                entry["val_mean_gen_length"] = m["val_mean_gen_length"]
                entry["val_num_correct"] = m["val_num_correct"]

        rows.append(entry)
        writer.write(entry)
        writer._fp.flush()

        if plot_writer is not None:
            plot_writer.update_tex(str(metrics_path), step=idx)
            plot_writer.compile_pdf(step=idx)

    writer.close()

    df = pd.DataFrame(rows)
    df = df.sort_values("val_correctness", ascending=False)
    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)

    with jsonlines.open(str(out_dir / "per_checkpoint_metrics.jsonl"), mode="w") as w:
        for _, row in df.iterrows():
            w.write(row.to_dict())

    best = df.iloc[0]
    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(best["checkpoint"]))

    save_metadata(
        out_dir / "metadata.json",
        {
            "designation": "eval-reinforce-cp",
            "checkpoint_count": len(checkpoints),
            "modes": {"raw": mode_raw, "cluster": mode_cluster, "ffn": mode_ffn},
            "eval_split": eval_split,
            "timestamp": timestamp,
            "model_name": model_name,
        },
    )

    if pool is not None:
        pool.shutdown()

    del model
    torch.cuda.empty_cache()

    print("\n=== eval-reinforce-cp summary ===")
    print(df[["step", "val_correctness", "val_num_correct", "checkpoint"]].to_string(index=False))
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
