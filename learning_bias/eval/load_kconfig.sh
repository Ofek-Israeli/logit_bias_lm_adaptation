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
if [[ -n "${LB_GPU:-}" ]]; then
    export DEVICE="cuda:${LB_GPU}"
fi
export TRUST_REMOTE_CODE="$(_bool "${CONFIG_TRUST_REMOTE_CODE:-n}")"
export APPLY_CHAT_TEMPLATE="$(_bool "${CONFIG_APPLY_CHAT_TEMPLATE:-n}")"
export MODEL_ARGS_EXTRA="$(_strip_quotes "${CONFIG_MODEL_ARGS_EXTRA:-}")"
export OUTPUT_DIR="$(_strip_quotes "${CONFIG_OUTPUT_DIR:-outputs}")"
export RUN_NAME="$(_strip_quotes "${CONFIG_RUN_NAME:-}")"
export VLLM_VERSION_PIN="$(_strip_quotes "${CONFIG_VLLM_VERSION_PIN:-0.6.3}")"
export VLLM_ENABLE_DELTA_PROCESSOR="$(_bool "${CONFIG_VLLM_ENABLE_DELTA_PROCESSOR:-n}")"
export VLLM_GPU_MEMORY_UTILIZATION="$(_strip_quotes "${CONFIG_VLLM_GPU_MEMORY_UTILIZATION:-0.90}")"
export VLLM_MAX_MODEL_LEN="${CONFIG_VLLM_MAX_MODEL_LEN:-0}"
export VLLM_EXTRA_ARGS="$(_strip_quotes "${CONFIG_VLLM_EXTRA_ARGS:-}")"
export SPLIT_YAML_PATH="$(_strip_quotes "${CONFIG_SPLIT_YAML_PATH:-train_valid_test.yaml}")"

# LM Eval
export LM_EVAL_TASK="$(_strip_quotes "${CONFIG_LM_EVAL_TASK:-}")"
export LM_EVAL_BATCH_SIZE="${CONFIG_LM_EVAL_BATCH_SIZE:-1}"
export LM_EVAL_NUM_FEWSHOT="${CONFIG_LM_EVAL_NUM_FEWSHOT:-0}"
export LM_EVAL_LIMIT="$(_strip_quotes "${CONFIG_LM_EVAL_LIMIT:-}")"
export LM_EVAL_LOG_SAMPLES="$(_bool "${CONFIG_LM_EVAL_LOG_SAMPLES:-n}")"

_resolve_lm_eval_task_from_split_yaml() {
    python3 - "$BASE_DIR" "$SPLIT_YAML_PATH" <<'PYEOF'
import sys
from pathlib import Path
import yaml

base_dir = Path(sys.argv[1])
raw_path = sys.argv[2].strip()
if not raw_path:
    print("")
    raise SystemExit(0)
path = Path(raw_path)
if not path.is_absolute():
    path = base_dir / path
if not path.is_file():
    print("")
    raise SystemExit(0)
try:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
except Exception:
    print("")
    raise SystemExit(0)
if not isinstance(raw, dict):
    print("")
    raise SystemExit(0)
benchmark = raw.get("benchmark", "")
if isinstance(benchmark, list):
    benchmark = str(benchmark[0]).strip() if benchmark else ""
else:
    benchmark = str(benchmark).strip()
print(benchmark)
PYEOF
}

if [[ -z "$LM_EVAL_TASK" ]]; then
    export LM_EVAL_TASK="$(_resolve_lm_eval_task_from_split_yaml)"
fi

# Baseline
export BASELINE_INDICES="$(_strip_quotes "${CONFIG_BASELINE_INDICES:-}")"

# Delta Learning
export DELTA_NUM_EPOCHS="${CONFIG_DELTA_NUM_EPOCHS:-1}"
export DELTA_SEED="${CONFIG_DELTA_SEED:-42}"
export REWARD_MODE_CORRECTNESS="$(_bool "${CONFIG_REWARD_MODE_CORRECTNESS:-y}")"
export REWARD_MODE_CORRECTNESS_LENGTH="$(_bool "${CONFIG_REWARD_MODE_CORRECTNESS_LENGTH:-n}")"
export REWARD_LAMBDA_CORRECTNESS="$(_strip_quotes "${CONFIG_REWARD_LAMBDA_CORRECTNESS:-1.0}")"
export REWARD_LAMBDA_LENGTH="$(_strip_quotes "${CONFIG_REWARD_LAMBDA_LENGTH:-1.0}")"
export DELTA_TAU="$(_strip_quotes "${CONFIG_DELTA_TAU:-1.0}")"
export DELTA_NUM_SAMPLED_POSITIONS="${CONFIG_DELTA_NUM_SAMPLED_POSITIONS:-2}"
export DELTA_NUM_CANDIDATE_TOKENS="${CONFIG_DELTA_NUM_CANDIDATE_TOKENS:-0}"
export DELTA_NUM_CONTINUATIONS="${CONFIG_DELTA_NUM_CONTINUATIONS:-1}"
export DELTA_MAX_LENGTH="${CONFIG_DELTA_MAX_LENGTH:-512}"
export DELTA_RESUME_PATH="$(_strip_quotes "${CONFIG_DELTA_RESUME_PATH:-}")"

# Validation & Checkpoints
export VAL_NUM_CHECKPOINTS="${CONFIG_VAL_NUM_CHECKPOINTS:-5}"
export VAL_CURVE_ENABLE="$(_bool "${CONFIG_VAL_CURVE_ENABLE:-n}")"
export VAL_SAVE_BEST="$(_bool "${CONFIG_VAL_SAVE_BEST:-n}")"
export VAL_KEEP_LAST="${CONFIG_VAL_KEEP_LAST:-0}"
export CP_EVAL_ENABLE="$(_bool "${CONFIG_CP_EVAL_ENABLE:-n}")"
export CP_EVAL_TASK="$(_strip_quotes "${CONFIG_CP_EVAL_TASK:-minerva_math}")"
export CP_EVAL_SPLIT="$(_strip_quotes "${CONFIG_CP_EVAL_SPLIT:-test}")"
export CP_EVAL_BATCH_SIZE="${CONFIG_CP_EVAL_BATCH_SIZE:-1}"
export CP_EVAL_LOG_SAMPLES="$(_bool "${CONFIG_CP_EVAL_LOG_SAMPLES:-n}")"
export CP_EVAL_CHECKPOINT_ROOT="$(_strip_quotes "${CONFIG_CP_EVAL_CHECKPOINT_ROOT:-delta/outputs}")"
export CP_EVAL_GLOB="$(_strip_quotes "${CONFIG_CP_EVAL_GLOB:-checkpoint_evals_*}")"


# Test Evaluation
export TEST_ENABLE="$(_bool "${CONFIG_TEST_ENABLE:-n}")"
export TEST_TASK="$(_strip_quotes "${CONFIG_TEST_TASK:-minerva_math}")"
export TEST_SPLIT="$(_strip_quotes "${CONFIG_TEST_SPLIT:-test}")"
export TEST_BATCH_SIZE="${CONFIG_TEST_BATCH_SIZE:-1}"
export TEST_LOG_SAMPLES="$(_bool "${CONFIG_TEST_LOG_SAMPLES:-n}")"
export TEST_BEST_CHECKPOINT_FILE="$(_strip_quotes "${CONFIG_TEST_BEST_CHECKPOINT_FILE:-}")"
export TEST_EXPLICIT_CHECKPOINT_PATH="$(_strip_quotes "${CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH:-}")"
export TEST_INDICES="$(_strip_quotes "${CONFIG_TEST_INDICES:-}")"

# REINFORCE
export REINFORCE_NUM_TRAJECTORIES="${CONFIG_REINFORCE_NUM_TRAJECTORIES:-4}"
export REINFORCE_LR="$(_strip_quotes "${CONFIG_REINFORCE_LR:-0.001}")"
export REINFORCE_BATCH_SIZE="${CONFIG_REINFORCE_BATCH_SIZE:-1}"
export REINFORCE_NUM_EPOCHS="${CONFIG_REINFORCE_NUM_EPOCHS:-1}"
export REINFORCE_MAX_GEN_TOKENS="${CONFIG_REINFORCE_MAX_GEN_TOKENS:-256}"
export REINFORCE_TEMPERATURE="$(_strip_quotes "${CONFIG_REINFORCE_TEMPERATURE:-1.0}")"
export REINFORCE_TOP_P="$(_strip_quotes "${CONFIG_REINFORCE_TOP_P:-1.0}")"
export REINFORCE_TOP_K="${CONFIG_REINFORCE_TOP_K:-0}"
export REINFORCE_SEED="${CONFIG_REINFORCE_SEED:-42}"
export REINFORCE_DELTAS_INIT="$(_strip_quotes "${CONFIG_REINFORCE_DELTAS_INIT:-zeros}")"
export REINFORCE_PLOT_DIR="$(_strip_quotes "${CONFIG_REINFORCE_PLOT_DIR:-plots}")"
export REINFORCE_PDFLATEX_BIN="$(_strip_quotes "${CONFIG_REINFORCE_PDFLATEX_BIN:-pdflatex}")"

# Validation
if [[ -z "$MODEL_NAME_OR_PATH" ]]; then
    echo "ERROR: CONFIG_MODEL_NAME_OR_PATH is required." >&2
    exit 1
fi
