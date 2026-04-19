#!/usr/bin/env bash
# Dump the actual prompts used for the configured task/model/few-shot settings.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/load_kconfig.sh"

if [[ -z "${LM_EVAL_TASK:-}" ]]; then
    echo "ERROR: Could not resolve LM_EVAL_TASK." >&2
    echo "Set CONFIG_LM_EVAL_TASK explicitly or provide benchmark in SPLIT_YAML_PATH." >&2
    exit 1
fi

OUT_DIR="${SCRIPT_DIR}/prompt_dumps"
mkdir -p "$OUT_DIR"

python3 - "$LM_EVAL_TASK" "$LM_EVAL_NUM_FEWSHOT" "$OUT_DIR" <<'PYEOF'
import sys
from pathlib import Path
from lm_eval.tasks import TaskManager
from lm_eval.api.task import Task

task_name, num_fewshot, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]

tm = TaskManager()
task_tree = tm.load_task_or_group([task_name])


def _iter_tasks(obj):
    if isinstance(obj, Task):
        yield obj
        return
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_tasks(value)


tasks = list(_iter_tasks(task_tree))
if not tasks:
    raise SystemExit(f"No tasks found for spec: {task_name!r}")

for task_obj in tasks:
    name = getattr(task_obj, "task_name", type(task_obj).__name__)
    docs = task_obj.test_docs() if task_obj.has_test_docs() else task_obj.validation_docs()
    out_file = Path(out_dir) / f"{name}_prompts.txt"
    with open(out_file, "w") as f:
        count = 0
        for count, doc in enumerate(docs, start=1):
            if count > 5:
                break
            ctx = task_obj.fewshot_context(doc=doc, num_fewshot=num_fewshot)
            f.write(f"{'='*60}\n")
            f.write(f"Example {count - 1}\n")
            f.write(f"{'='*60}\n")
            f.write(ctx + "\n\n")
    print(f"Wrote {min(count, 5)} prompts to {out_file}")
PYEOF

echo "=== Prompts dumped to $OUT_DIR ==="
