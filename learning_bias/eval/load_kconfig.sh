#!/usr/bin/env bash
# Shared shell config loader — sources .config produced by Kconfig/menuconfig
# and exports normalised variables for use by other shell scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -n "${LB_CONFIG_FILE:-}" ]]; then
    if [[ "${LB_CONFIG_FILE}" == /* ]]; then
        CONFIG_FILE="${LB_CONFIG_FILE}"
    else
        CONFIG_FILE="${BASE_DIR}/${LB_CONFIG_FILE}"
    fi
else
    CONFIG_FILE="${BASE_DIR}/.config"
fi

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "ERROR: Config not found at $CONFIG_FILE" >&2
    echo "Run 'make defconfig' or 'make menuconfig' first." >&2
    exit 1
fi

# Source the .config (all lines are KEY=VALUE or comments)
set -a
# shellcheck disable=SC1090
source "$CONFIG_FILE"
set +a

# ---------------------------------------------------------------------------
# Normalise booleans: Kconfig uses y / n; convert to shell-friendly values.
# We keep the raw y/n in CONFIG_* and also export short aliases.
# ---------------------------------------------------------------------------
_bool() {
    local raw="${1:-n}"
    [[ "$raw" == "y" ]] && echo "true" || echo "false"
}

_strip_quotes() {
    local v="$1"
    v="${v#\"}"
    v="${v%\"}"
    echo "$v"
}

# General
export MODEL_NAME_OR_PATH="$(_strip_quotes "${CONFIG_MODEL_NAME_OR_PATH:-}")"
export MODEL_BACKEND="$(_strip_quotes "${CONFIG_MODEL_BACKEND:-hf}")"
export DEVICE="$(_strip_quotes "${CONFIG_DEVICE:-cuda:0}")"
export TRUST_REMOTE_CODE="$(_bool "${CONFIG_TRUST_REMOTE_CODE:-n}")"
export APPLY_CHAT_TEMPLATE="$(_bool "${CONFIG_APPLY_CHAT_TEMPLATE:-n}")"
export MODEL_ARGS_EXTRA="$(_strip_quotes "${CONFIG_MODEL_ARGS_EXTRA:-}")"
export OUTPUT_ROOT="$(_strip_quotes "${CONFIG_OUTPUT_ROOT:-eval/outputs}")"
export RUN_NAME="$(_strip_quotes "${CONFIG_RUN_NAME:-}")"
export VLLM_VERSION_PIN="$(_strip_quotes "${CONFIG_VLLM_VERSION_PIN:-0.6.3}")"
export VLLM_ENABLE_DELTA_PROCESSOR="$(_bool "${CONFIG_VLLM_ENABLE_DELTA_PROCESSOR:-n}")"
export VLLM_GPU_MEMORY_UTILIZATION="$(_strip_quotes "${CONFIG_VLLM_GPU_MEMORY_UTILIZATION:-0.90}")"
export VLLM_MAX_MODEL_LEN="${CONFIG_VLLM_MAX_MODEL_LEN:-0}"
export VLLM_EXTRA_ARGS="$(_strip_quotes "${CONFIG_VLLM_EXTRA_ARGS:-}")"
export SPLIT_YAML_PATH="$(_strip_quotes "${CONFIG_SPLIT_YAML_PATH:-train_valid_test.yaml}")"

# LM Eval
export LM_EVAL_TASK="$(_strip_quotes "${CONFIG_LM_EVAL_TASK:-minerva_math}")"
export LM_EVAL_BATCH_SIZE="${CONFIG_LM_EVAL_BATCH_SIZE:-1}"
export LM_EVAL_NUM_FEWSHOT="${CONFIG_LM_EVAL_NUM_FEWSHOT:-0}"
export LM_EVAL_LIMIT="$(_strip_quotes "${CONFIG_LM_EVAL_LIMIT:-}")"
export LM_EVAL_LOG_SAMPLES="$(_bool "${CONFIG_LM_EVAL_LOG_SAMPLES:-n}")"

# Baseline
export BASELINE_INDICES="$(_strip_quotes "${CONFIG_BASELINE_INDICES:-}")"

# Delta Learning
export DELTA_ENABLE="$(_bool "${CONFIG_DELTA_ENABLE:-n}")"
export DELTA_METHOD="$(_strip_quotes "${CONFIG_DELTA_METHOD:-mc_estimate}")"
export DELTA_TASK="$(_strip_quotes "${CONFIG_DELTA_TASK:-minerva_math}")"
export DELTA_SPLIT="$(_strip_quotes "${CONFIG_DELTA_SPLIT:-test}")"
export DELTA_MAX_STEPS="${CONFIG_DELTA_MAX_STEPS:-1000}"
export DELTA_SEED="${CONFIG_DELTA_SEED:-42}"
export DELTA_LR="$(_strip_quotes "${CONFIG_DELTA_LR:-0.01}")"
export DELTA_INIT_VALUE="$(_strip_quotes "${CONFIG_DELTA_INIT_VALUE:-0.0}")"
export DELTA_REWARD_MODE="$(_strip_quotes "${CONFIG_DELTA_REWARD_MODE:-correctness}")"
export DELTA_TAU="$(_strip_quotes "${CONFIG_DELTA_TAU:-1.0}")"
export DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE="${CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE:-2}"
export DELTA_SAMPLED_VOCAB_SIZE="${CONFIG_DELTA_SAMPLED_VOCAB_SIZE:-0}"
export DELTA_MAX_LENGTH="${CONFIG_DELTA_MAX_LENGTH:-512}"
export DELTA_RESUME_PATH="$(_strip_quotes "${CONFIG_DELTA_RESUME_PATH:-}")"
export DELTA_OUTPUT_DIR="$(_strip_quotes "${CONFIG_DELTA_OUTPUT_DIR:-delta/outputs}")"
export DELTA_CHECKPOINT_EVERY="${CONFIG_DELTA_CHECKPOINT_EVERY:-50}"
export DELTA_SAVE_BEST="$(_bool "${CONFIG_DELTA_SAVE_BEST:-n}")"
export DELTA_KEEP_LAST="${CONFIG_DELTA_KEEP_LAST:-0}"
export DELTA_TRAIN_LIMIT="$(_strip_quotes "${CONFIG_DELTA_TRAIN_LIMIT:-}")"

# Validation Curve
export VAL_CURVE_ENABLE="$(_bool "${CONFIG_VAL_CURVE_ENABLE:-n}")"
export VAL_CURVE_SAMPLE_SIZE="${CONFIG_VAL_CURVE_SAMPLE_SIZE:-20}"
export VAL_CURVE_EVAL_EVERY="${CONFIG_VAL_CURVE_EVAL_EVERY:-5}"

# Checkpoint Evaluation
export CP_EVAL_ENABLE="$(_bool "${CONFIG_CP_EVAL_ENABLE:-n}")"
export CP_EVAL_TASK="$(_strip_quotes "${CONFIG_CP_EVAL_TASK:-minerva_math}")"
export CP_EVAL_SPLIT="$(_strip_quotes "${CONFIG_CP_EVAL_SPLIT:-test}")"
export CP_EVAL_BATCH_SIZE="${CONFIG_CP_EVAL_BATCH_SIZE:-1}"
export CP_EVAL_NUM_FEWSHOT="${CONFIG_CP_EVAL_NUM_FEWSHOT:-0}"
export CP_EVAL_LOG_SAMPLES="$(_bool "${CONFIG_CP_EVAL_LOG_SAMPLES:-n}")"
export CP_EVAL_CHECKPOINT_ROOT="$(_strip_quotes "${CONFIG_CP_EVAL_CHECKPOINT_ROOT:-delta/outputs}")"
export CP_EVAL_GLOB="$(_strip_quotes "${CONFIG_CP_EVAL_GLOB:-checkpoint_step_*}")"
export CP_EVAL_VAL_INDICES="$(_strip_quotes "${CONFIG_CP_EVAL_VAL_INDICES:-}")"

# Test Evaluation
export TEST_ENABLE="$(_bool "${CONFIG_TEST_ENABLE:-n}")"
export TEST_TASK="$(_strip_quotes "${CONFIG_TEST_TASK:-minerva_math}")"
export TEST_SPLIT="$(_strip_quotes "${CONFIG_TEST_SPLIT:-test}")"
export TEST_BATCH_SIZE="${CONFIG_TEST_BATCH_SIZE:-1}"
export TEST_NUM_FEWSHOT="${CONFIG_TEST_NUM_FEWSHOT:-0}"
export TEST_LOG_SAMPLES="$(_bool "${CONFIG_TEST_LOG_SAMPLES:-n}")"
export TEST_BEST_CHECKPOINT_FILE="$(_strip_quotes "${CONFIG_TEST_BEST_CHECKPOINT_FILE:-}")"
export TEST_EXPLICIT_CHECKPOINT_PATH="$(_strip_quotes "${CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH:-}")"
export TEST_INDICES="$(_strip_quotes "${CONFIG_TEST_INDICES:-}")"

# REINFORCE
export REINFORCE_ENABLE="$(_bool "${CONFIG_REINFORCE_ENABLE:-n}")"
export REINFORCE_NUM_TRAJECTORIES="${CONFIG_REINFORCE_NUM_TRAJECTORIES:-4}"
export REINFORCE_LR="$(_strip_quotes "${CONFIG_REINFORCE_LR:-0.001}")"
export REINFORCE_BATCH_SIZE="${CONFIG_REINFORCE_BATCH_SIZE:-1}"
export REINFORCE_NUM_STEPS="${CONFIG_REINFORCE_NUM_STEPS:-100}"
export REINFORCE_MAX_GEN_TOKENS="${CONFIG_REINFORCE_MAX_GEN_TOKENS:-256}"
export REINFORCE_TEMPERATURE="$(_strip_quotes "${CONFIG_REINFORCE_TEMPERATURE:-1.0}")"
export REINFORCE_TOP_P="$(_strip_quotes "${CONFIG_REINFORCE_TOP_P:-1.0}")"
export REINFORCE_TOP_K="${CONFIG_REINFORCE_TOP_K:-0}"
export REINFORCE_SEED="${CONFIG_REINFORCE_SEED:-42}"
export REINFORCE_REWARD_FN="$(_strip_quotes "${CONFIG_REINFORCE_REWARD_FN:-correctness}")"
export REINFORCE_SAVE_EVERY="${CONFIG_REINFORCE_SAVE_EVERY:-10}"
export REINFORCE_EVAL_EVERY="${CONFIG_REINFORCE_EVAL_EVERY:-25}"
export REINFORCE_DELTAS_INIT="$(_strip_quotes "${CONFIG_REINFORCE_DELTAS_INIT:-zeros}")"
export REINFORCE_DELTAS_OUTPUT_PATH="$(_strip_quotes "${CONFIG_REINFORCE_DELTAS_OUTPUT_PATH:-delta/outputs/reinforce_deltas}")"
export REINFORCE_DELTAS_CHECKPOINT_DIR="$(_strip_quotes "${CONFIG_REINFORCE_DELTAS_CHECKPOINT_DIR:-delta/outputs/reinforce_deltas/checkpoints}")"
export REINFORCE_ENCODER_PCA_ENABLE="$(_bool "${CONFIG_REINFORCE_ENCODER_PCA_ENABLE:-y}")"
export REINFORCE_ENCODER_PCA_DIM="${CONFIG_REINFORCE_ENCODER_PCA_DIM:-128}"
export REINFORCE_ENCODER_PCA_FIT_SAMPLE_SIZE="${CONFIG_REINFORCE_ENCODER_PCA_FIT_SAMPLE_SIZE:-0}"
export REINFORCE_ENCODER_EMBEDDING_SOURCE="$(_strip_quotes "${CONFIG_REINFORCE_ENCODER_EMBEDDING_SOURCE:-input_embedding}")"
export REINFORCE_ENCODER_HIDDEN_DIMS="$(_strip_quotes "${CONFIG_REINFORCE_ENCODER_HIDDEN_DIMS:-256,128}")"
export REINFORCE_ENCODER_ACTIVATION="$(_strip_quotes "${CONFIG_REINFORCE_ENCODER_ACTIVATION:-GELU}")"
export REINFORCE_ENCODER_DROPOUT="$(_strip_quotes "${CONFIG_REINFORCE_ENCODER_DROPOUT:-0.0}")"
export REINFORCE_ENCODER_OUTPUT_PATH="$(_strip_quotes "${CONFIG_REINFORCE_ENCODER_OUTPUT_PATH:-delta/outputs/reinforce_encoder}")"
export REINFORCE_ENCODER_CHECKPOINT_DIR="$(_strip_quotes "${CONFIG_REINFORCE_ENCODER_CHECKPOINT_DIR:-delta/outputs/reinforce_encoder/checkpoints}")"
export REINFORCE_PLOT_DIR="$(_strip_quotes "${CONFIG_REINFORCE_PLOT_DIR:-plots}")"
export REINFORCE_PDFLATEX_BIN="$(_strip_quotes "${CONFIG_REINFORCE_PDFLATEX_BIN:-pdflatex}")"

# Validation
if [[ -z "$MODEL_NAME_OR_PATH" ]]; then
    echo "ERROR: CONFIG_MODEL_NAME_OR_PATH is required." >&2
    exit 1
fi
