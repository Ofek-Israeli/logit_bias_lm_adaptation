#!/usr/bin/env bash
# Run lm-eval on the configured task with configuration from .config
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/load_kconfig.sh"

if [[ -z "${LM_EVAL_TASK:-}" ]]; then
    echo "ERROR: Could not resolve LM_EVAL_TASK." >&2
    echo "Set CONFIG_LM_EVAL_TASK explicitly or provide benchmark in SPLIT_YAML_PATH." >&2
    exit 1
fi

# Timestamped output directory
MODEL_SLUG="${MODEL_NAME_OR_PATH//\//_}"
TIMESTAMP="$(date +%Y-%m-%dT%H-%M-%S)"
RUN_DIR="${OUTPUT_DIR:-outputs}/${MODEL_SLUG}/${LM_EVAL_TASK}/${TIMESTAMP}"
mkdir -p "$RUN_DIR"

# Build model_args
MODEL_ARGS="pretrained=${MODEL_NAME_OR_PATH}"
[[ "$TRUST_REMOTE_CODE" == "true" ]] && MODEL_ARGS="${MODEL_ARGS},trust_remote_code=True"
[[ -n "$MODEL_ARGS_EXTRA" ]] && MODEL_ARGS="${MODEL_ARGS},${MODEL_ARGS_EXTRA}"

# Build command
CMD=(lm-eval run
    --model "$MODEL_BACKEND"
    --model_args "$MODEL_ARGS"
    --tasks "$LM_EVAL_TASK"
    --batch_size "$LM_EVAL_BATCH_SIZE"
    --device "$DEVICE"
    --output_path "$RUN_DIR"
)

[[ "$LM_EVAL_NUM_FEWSHOT" -gt 0 ]] && CMD+=(--num_fewshot "$LM_EVAL_NUM_FEWSHOT")
[[ "$APPLY_CHAT_TEMPLATE" == "true" ]] && CMD+=(--apply_chat_template)
[[ "$LM_EVAL_LOG_SAMPLES" == "true" ]] && CMD+=(--log_samples)

# Smoke mode: override limit to 10
EFFECTIVE_LIMIT="${LM_EVAL_LIMIT}"
if [[ "${SMOKE:-0}" == "1" ]]; then
    EFFECTIVE_LIMIT=10
    echo "=== SMOKE MODE: limit=10 ==="
fi
[[ -n "$EFFECTIVE_LIMIT" ]] && CMD+=(--limit "$EFFECTIVE_LIMIT")

# Save command for reproducibility
echo "${CMD[*]}" > "$RUN_DIR/command.sh"

# Save metadata
python3 -c "
import json, os
meta = {
    'model': os.environ.get('MODEL_NAME_OR_PATH',''),
    'task': os.environ.get('LM_EVAL_TASK',''),
    'batch_size': os.environ.get('LM_EVAL_BATCH_SIZE',''),
    'device': os.environ.get('DEVICE',''),
    'limit': '${EFFECTIVE_LIMIT}',
    'timestamp': '${TIMESTAMP}',
}
json.dump(meta, open('$RUN_DIR/metadata.json','w'), indent=2)
"

echo "=== Running: ${CMD[*]} ==="
echo "=== Output: $RUN_DIR ==="

"${CMD[@]}" 2>&1 | tee "$RUN_DIR/run.log"

echo "=== Done. Results in $RUN_DIR ==="
