#!/usr/bin/env python3
"""Verify that all config options propagate correctly from .config to Python scripts.

Checks:
- config_loader returns keys that match what Python scripts expect (no CONFIG_ prefix)
- All config keys used by scripts exist in the loaded config or have sensible defaults
- run_baseline, learn_deltas, eval_checkpoints, test_best_checkpoint, etc. can resolve their config
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add delta to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "delta"))
from config_loader import get_bool, get_float, get_int, get_str, load_config


def main() -> int:
    cfg = load_config()

    errors: list[str] = []
    warnings: list[str] = []

    # Map: script_name -> [(key, getter, default, description)]
    script_configs = [
        (
            "general",
            [
                ("SPLIT_YAML_PATH", get_str, "train_valid_test.yaml", "split_yaml"),
            ],
        ),
        (
            "val_and_checkpoints",
            [
                ("VAL_CURVE_ENABLE", get_bool, False, "val_enable"),
                ("VAL_SAVE_BEST", get_bool, True, "val_save_best"),
                ("VAL_KEEP_LAST", get_int, 0, "val_keep_last"),
            ],
        ),
        (
            "run_baseline",
            [
                ("MODEL_NAME_OR_PATH", get_str, "", "model"),
                ("DEVICE", get_str, "cuda:0", "device"),
                ("TRUST_REMOTE_CODE", get_bool, True, "trust_remote_code"),
                ("DELTA_MAX_LENGTH", get_int, 512, "max_length"),
                ("REWARD_MODE_CORRECTNESS", get_bool, True, "reward_correctness"),
                ("OUTPUT_DIR", get_str, "outputs", "output_dir"),
                ("BASELINE_INDICES", get_str, "", "test_indices"),
                ("SPLIT_YAML_PATH", get_str, "", "split_yaml"),
            ],
        ),
        (
            "learn_deltas",
            [
                ("DELTA_TAU", get_float, 1.0, "tau"),
                ("DELTA_NUM_SAMPLED_POSITIONS", get_int, 2, "num_sampled_pos"),
                ("DELTA_NUM_CANDIDATE_TOKENS", get_int, 0, "num_candidate_tok"),
                ("DELTA_NUM_CONTINUATIONS", get_int, 1, "M"),
                ("REINFORCE_TEMPERATURE", get_float, 1.0, "cont_temp"),
                ("REWARD_MODE_CORRECTNESS", get_bool, True, "reward_correctness"),
                ("REWARD_MODE_CORRECTNESS_LENGTH", get_bool, False, "reward_corr_length"),
                ("REWARD_LAMBDA_CORRECTNESS", get_float, 1.0, "lambda_c"),
                ("REWARD_LAMBDA_LENGTH", get_float, 1.0, "lambda_l"),
                ("DELTA_MAX_LENGTH", get_int, 512, "max_length"),
                ("DELTA_SEED", get_int, 42, "seed"),
                ("MODEL_NAME_OR_PATH", get_str, "", "model"),
                ("DEVICE", get_str, "cuda:0", "device"),
                ("TRUST_REMOTE_CODE", get_bool, True, "trust_remote_code"),
                ("VAL_NUM_CHECKPOINTS", get_int, 5, "num_checkpoints"),
                ("OUTPUT_DIR", get_str, "outputs", "output_dir"),
                ("DELTA_NUM_EPOCHS", get_int, 1, "num_epochs"),
                ("DELTA_RESUME_PATH", get_str, "", "resume_path"),
                ("RUN_NAME", get_str, "", "run_name"),
                ("SPLIT_YAML_PATH", get_str, "", "split_yaml"),
                ("VAL_CURVE_ENABLE", get_bool, False, "val_enable"),
            ],
        ),
        (
            "eval_checkpoints",
            [
                ("CP_EVAL_CHECKPOINT_ROOT", get_str, "delta/outputs", "ckpt_root"),
                ("CP_EVAL_GLOB", get_str, "checkpoint_evals_*", "ckpt_glob"),
                ("CP_EVAL_SPLIT", get_str, "valid", "eval_split"),
                ("MODEL_NAME_OR_PATH", get_str, "", "model"),
                ("DEVICE", get_str, "cuda:0", "device"),
                ("TRUST_REMOTE_CODE", get_bool, True, "trust_remote_code"),
                ("DELTA_MAX_LENGTH", get_int, 512, "max_length"),
                ("SPLIT_YAML_PATH", get_str, "", "split_yaml"),
            ],
        ),
        (
            "test_best_checkpoint",
            [
                ("TEST_EXPLICIT_CHECKPOINT_PATH", get_str, "", "explicit_path"),
                ("TEST_BEST_CHECKPOINT_FILE", get_str, "", "best_file"),
                ("TEST_SPLIT", get_str, "test", "test_split"),
                ("MODEL_NAME_OR_PATH", get_str, "", "model"),
                ("DEVICE", get_str, "cuda:0", "device"),
                ("TRUST_REMOTE_CODE", get_bool, True, "trust_remote_code"),
                ("TEST_INDICES", get_str, "", "test_indices"),
                ("DELTA_MAX_LENGTH", get_int, 512, "max_length"),
                ("REWARD_MODE_CORRECTNESS", get_bool, True, "reward_correctness"),
                ("OUTPUT_DIR", get_str, "outputs", "output_dir"),
                ("SPLIT_YAML_PATH", get_str, "", "split_yaml"),
            ],
        ),
    ]

    for script_name, keys in script_configs:
        for key, getter, default, desc in keys:
            try:
                if getter == get_str:
                    val = getter(cfg, key, default)
                elif getter == get_int:
                    val = getter(cfg, key, default)
                elif getter == get_float:
                    val = getter(cfg, key, default)
                else:
                    val = getter(cfg, key, default)

                # Check for required-but-empty
                if key in ("MODEL_NAME_OR_PATH", "BASELINE_INDICES", "TEST_INDICES"):
                    if not (val if isinstance(val, str) else str(val)):
                        warnings.append(f"{script_name}: {key} is empty (may be required)")
            except Exception as e:
                errors.append(f"{script_name}: {key} -> {e}")

    # Check for CONFIG_ prefix misuse (kconfiglib returns keys WITHOUT CONFIG_ prefix)
    bad_keys = [k for k in cfg.keys() if k.startswith("CONFIG_")]
    if bad_keys:
        errors.append(
            f"config_loader returns keys with CONFIG_ prefix (unexpected): {bad_keys[:5]}..."
        )

    # Report
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(f"  - {w}")

    if not errors and not warnings:
        print("OK: All config options propagate correctly.")
        print(f"  Loaded {len(cfg)} config keys from .config")
        return 0

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
