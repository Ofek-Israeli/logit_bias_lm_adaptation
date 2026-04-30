#!/usr/bin/env python3
"""Verify designation-scoped config propagation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "delta"))
from config_loader import get_model_backend, get_str, load_config


REQUIRED_BY_DESIGNATION: dict[str, list[str]] = {
    "baseline": ["MODEL_NAME_OR_PATH", "DEVICE"],
    "train-lora-split": [
        "MODEL_NAME_OR_PATH",
        "DEVICE",
        "SPLIT_YAML_PATH",
        "LORA_NUM_EVAL_CHECKPOINTS",
    ],
    "learn-deltas": ["MODEL_NAME_OR_PATH", "DEVICE", "DELTA_NUM_EPOCHS"],
    "reinforce-deltas": ["MODEL_NAME_OR_PATH", "DEVICE", "REINFORCE_NUM_EPOCHS"],
    "build-clusters": ["MODEL_NAME_OR_PATH", "DEVICE", "CLUSTER_K"],
    "build-vocab-clusters": ["MODEL_NAME_OR_PATH", "DEVICE", "CLUSTER_VOCAB_K"],
    "eval-closed-form-cp": ["MODEL_NAME_OR_PATH", "DEVICE", "EVAL_CF_CHECKPOINT_PATH"],
    "eval-reinforce-cp": ["MODEL_NAME_OR_PATH", "DEVICE", "EVAL_RF_CHECKPOINT_PATHS"],
}


def main() -> int:
    cfg = load_config()
    designation = get_str(cfg, "DESIGNATION", "")
    if designation not in REQUIRED_BY_DESIGNATION:
        print(f"ERROR: Unknown or missing designation: {designation!r}")
        print(f"       Expected one of: {sorted(REQUIRED_BY_DESIGNATION)}")
        return 1

    missing = [k for k in REQUIRED_BY_DESIGNATION[designation] if not str(cfg.get(k, "")).strip()]
    if missing:
        print(f"ERROR: Missing required config keys for designation {designation!r}:")
        for k in missing:
            print(f"  - {k}")
        return 1

    backend = get_model_backend(cfg)
    if backend == "vllm" and not str(cfg.get("VLLM_BASE_URL", "")).strip():
        print("ERROR: MODEL_BACKEND='vllm' requires VLLM_BASE_URL")
        return 1

    print("OK: designation-scoped config is valid.")
    print(f"  designation: {designation}")
    print(f"  model_backend: {backend}")
    print(f"  loaded keys: {len(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
