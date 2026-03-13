"""Shared Minerva-style 4-shot prompt builder.

Reproduces the exact prompt format used by lm_eval's minerva_math task
(plain-text mode): 4 few-shot examples followed by the test problem,
each formatted as ``Problem:\\n{problem}\\n\\nSolution: {solution}\\n\\n``.
"""

from __future__ import annotations

from lm_eval.tasks.minerva_math.utils import list_fewshot_samples

STOP_STRING = "Problem:"

_FEWSHOT_SAMPLES = list_fewshot_samples()

FEWSHOT_PREFIX = ""
for _s in _FEWSHOT_SAMPLES:
    FEWSHOT_PREFIX += (
        "Problem:\n" + _s["problem"] + "\n\n"
        "Solution: " + _s["solution"] + "\n\n"
    )


def build_prompt(problem_text: str) -> str:
    """Build a full 4-shot minerva_math prompt for *problem_text*."""
    return FEWSHOT_PREFIX + "Problem:\n" + problem_text + "\n\nSolution:"
