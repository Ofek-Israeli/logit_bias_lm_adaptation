#!/usr/bin/env bash
# Dump the actual prompts used for the configured task/model/few-shot settings.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/load_kconfig.sh"

OUT_DIR="${SCRIPT_DIR}/prompt_dumps"
mkdir -p "$OUT_DIR"

python3 - "$LM_EVAL_TASK" "$LM_EVAL_NUM_FEWSHOT" "$OUT_DIR" <<'PYEOF'
import sys
from pathlib import Path
from lm_eval.tasks import TaskManager

task_name, num_fewshot, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]

tm = TaskManager()
task_dict = tm.load([task_name])
for name, task_obj in task_dict["tasks"].items():
    docs = task_obj.test_docs() if task_obj.has_test_docs() else task_obj.validation_docs()
    out_file = Path(out_dir) / f"{name}_prompts.txt"
    with open(out_file, "w") as f:
        for i, doc in enumerate(docs):
            if i >= 5:
                break
            ctx = task_obj.fewshot_context(doc=doc, num_fewshot=num_fewshot)
            f.write(f"{'='*60}\n")
            f.write(f"Example {i}\n")
            f.write(f"{'='*60}\n")
            f.write(ctx + "\n\n")
    print(f"Wrote {min(i+1, 5)} prompts to {out_file}")
PYEOF

echo "=== Prompts dumped to $OUT_DIR ==="
