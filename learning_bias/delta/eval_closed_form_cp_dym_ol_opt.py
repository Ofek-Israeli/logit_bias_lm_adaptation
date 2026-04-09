#!/usr/bin/env python3
"""Evaluate a checkpoint directory with warmstart FFN from cp-to-cp."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint_utils import discover_checkpoints, save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_int,
    get_str,
    load_config,
    require_designation,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from eval_checkpoints import _run_logz_only_eval

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _bool_cfg(v: bool) -> str:
    return "y" if v else "n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoint directory with warmstart FFN cp-to-cp"
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Optional checkpoint directory override (default from config).",
    )
    args = parser.parse_args()

    cfg = load_config()
    require_designation(cfg, "eval-closed-form-cp-dym-ol-opt")

    ckpt_dir_raw = args.checkpoint_dir or get_str(cfg, "EVAL_CF_DYM_CHECKPOINT_DIR", "")
    if not ckpt_dir_raw:
        raise ValueError("EVAL_CF_DYM_CHECKPOINT_DIR is required")
    ckpt_root = Path(ckpt_dir_raw).expanduser()
    if not ckpt_root.exists() or not ckpt_root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_root}")

    checkpoints = discover_checkpoints(ckpt_root, "checkpoint_evals_*")
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_root} with pattern checkpoint_evals_*")

    eval_split = get_str(cfg, "EVAL_CF_DYM_SPLIT", "valid")
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")
    if not split_yaml or not Path(split_yaml).exists():
        raise FileNotFoundError(f"SPLIT_YAML_PATH is required and must exist (got: {split_yaml!r})")
    problems = load_problems_from_yaml(split_yaml, eval_split)

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    use_pool = len(devices) > 1 and all(d.startswith("cuda:") for d in devices)
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    log.info("Model=%s devices=%s use_worker_pool=%s", model_name, devices, use_pool)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_closed_form_cp_dym_ol_opt" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    mapped_cfg = dict(cfg)
    mapped_cfg["CP_EVAL_LOGZ_HEAD_RAW"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_MODE_RAW", True))
    mapped_cfg["CP_EVAL_LOGZ_HEAD_CLUSTER"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_MODE_CLUSTER", False))
    mapped_cfg["CP_EVAL_LOGZ_HEAD_FFN"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_MODE_FFN", True))
    mapped_cfg["CP_EVAL_LOG_SAMPLES"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_LOG_SAMPLES", True))
    mapped_cfg["CP_EVAL_LOGZ_FFN_MODE"] = "warmstart"
    mapped_cfg["CP_EVAL_PLOT_ENABLE"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_PLOT_ENABLE", True))
    mapped_cfg["CP_EVAL_PLOT_DIR"] = get_str(cfg, "EVAL_CF_DYM_PLOT_DIR", "plots")
    mapped_cfg["CP_EVAL_PDFLATEX_BIN"] = get_str(cfg, "EVAL_CF_DYM_PDFLATEX_BIN", "pdflatex")
    mapped_cfg["CLUSTER_MAP_PATH"] = get_str(cfg, "EVAL_CF_DYM_CLUSTER_MAP_PATH", "")

    mapped_cfg["ENCODER_MAX_EPOCHS"] = get_str(cfg, "EVAL_CF_DYM_FFN_MAX_EPOCHS", "1000")
    mapped_cfg["ENCODER_CONVERGENCE_THRESHOLD"] = get_str(
        cfg, "EVAL_CF_DYM_FFN_CONVERGENCE_THRESHOLD", "1e-6"
    )
    mapped_cfg["ENCODER_FFN_HIDDEN_DIMS"] = get_str(cfg, "EVAL_CF_DYM_FFN_HIDDEN_DIMS", "256,64")
    mapped_cfg["ENCODER_FFN_ACTIVATION"] = get_str(cfg, "EVAL_CF_DYM_FFN_ACTIVATION", "ReLU")
    mapped_cfg["ENCODER_FFN_DROPOUT"] = get_str(cfg, "EVAL_CF_DYM_FFN_DROPOUT", "0.0")
    mapped_cfg["ENCODER_FFN_USE_LAYERNORM"] = _bool_cfg(
        get_bool(cfg, "EVAL_CF_DYM_FFN_USE_LAYERNORM", False)
    )
    mapped_cfg["ENCODER_OPTIMIZER"] = get_str(cfg, "EVAL_CF_DYM_FFN_OPTIMIZER", "Adam")
    mapped_cfg["ENCODER_LR"] = get_str(cfg, "EVAL_CF_DYM_FFN_LR", "0.001")
    mapped_cfg["ENCODER_WEIGHT_DECAY"] = get_str(cfg, "EVAL_CF_DYM_FFN_WEIGHT_DECAY", "0.0")
    mapped_cfg["ENCODER_PCA_ENABLE"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_FFN_PCA_ENABLE", True))
    mapped_cfg["ENCODER_PCA_DIM"] = get_str(cfg, "EVAL_CF_DYM_FFN_PCA_DIM", "128")
    mapped_cfg["ENCODER_PCA_WHITEN"] = _bool_cfg(get_bool(cfg, "EVAL_CF_DYM_FFN_PCA_WHITEN", False))
    mapped_cfg["ENCODER_PCA_RANDOM_STATE"] = get_str(cfg, "EVAL_CF_DYM_FFN_PCA_RANDOM_STATE", "42")
    mapped_cfg["DELTA_L2_COEF"] = get_str(cfg, "EVAL_CF_DYM_FFN_DELTA_L2_COEF", "0.0")

    # Treat this flow as logZ-only so checkpoints that only have `delta` can still
    # be interpreted in logZ mode via existing fallback behavior.
    mapped_cfg["DELTA_Q_ENABLE"] = "n"
    mapped_cfg["DELTA_LOGZ_ENABLE"] = "y"

    save_metadata(
        out_dir / "metadata.json",
        {
            "designation": "eval-closed-form-cp-dym-ol-opt",
            "checkpoint_count": len(checkpoints),
            "checkpoint_dir": str(ckpt_root),
            "eval_split": eval_split,
            "timestamp": timestamp,
            "model_name": model_name,
            "ffn_mode": "warmstart",
            "devices": devices,
            "multi_gpu": len(devices) > 1,
            "use_worker_pool": use_pool,
            "modes": {
                "raw": get_bool(cfg, "EVAL_CF_DYM_MODE_RAW", True),
                "cluster": get_bool(cfg, "EVAL_CF_DYM_MODE_CLUSTER", False),
                "ffn": get_bool(cfg, "EVAL_CF_DYM_MODE_FFN", True),
            },
        },
    )

    pool = None
    model = None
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

    try:
        _run_logz_only_eval(
            cfg=mapped_cfg,
            ckpt_root=ckpt_root,
            checkpoints=checkpoints,
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            out_dir=out_dir,
            max_length=max_length,
            pool=pool,
        )
    finally:
        if pool is not None:
            pool.shutdown()
        if model is not None:
            del model
            torch.cuda.empty_cache()

    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
