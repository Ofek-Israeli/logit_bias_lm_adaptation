"""Shared Minerva-style 4-shot prompt builder.

Reproduces the exact prompt format used by lm_eval's minerva_math task
(plain-text mode): 4 few-shot examples followed by the test problem,
each formatted as ``Problem:\\n{problem}\\n\\nSolution: {solution}\\n\\n``.
"""

from __future__ import annotations

from functools import lru_cache

from lm_eval.tasks.minerva_math.utils import list_fewshot_samples

from aime_harness_adapter import get_aime_stop_strings, render_aime_prompt
from config_loader import get_hendrycks_prompt_mode, load_config
from response_format import append_mc_output_instructions

STOP_STRING = "Problem:"
HENDRYCKS_FINAL_ANSWER_STOP = "__LB_STOP_AFTER_FINAL_ANSWER_LINE__"
HENDRYCKS_SIMPLE_STOP_STRINGS = [STOP_STRING]
HENDRYCKS_FINAL_CONTRACT_STOP_STRINGS = [HENDRYCKS_FINAL_ANSWER_STOP]
GPQA_STOP_STRING = "Question:"
GPQA_STOP_STRINGS = [GPQA_STOP_STRING, "</s>", "<|im_end|>"]
GSM8K_STOP_STRING = "Question:"
GSM8K_STOP_STRINGS = [GSM8K_STOP_STRING, "</s>", "<|im_end|>"]
IFEVAL_STOP_STRINGS = ["</s>", "<|im_end|>"]
HUMANEVAL_STOP_STRINGS = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
HUMANEVAL_INSTRUCT_STOP_STRINGS = ["```"]

_FEWSHOT_SAMPLES = list_fewshot_samples()

FEWSHOT_PREFIX = ""
for _s in _FEWSHOT_SAMPLES:
    FEWSHOT_PREFIX += (
        "Problem:\n" + _s["problem"] + "\n\n"
        "Solution: " + _s["solution"] + "\n\n"
    )


def build_prompt(
    problem_text: str,
    problem: dict | None = None,
    force_mc_explanation_then_answer: bool = True,
) -> str:
    """Build prompt for the current benchmark.

    Minerva: prepend 4-shot prefix.
    GPQA: problem text is already fully formatted and returned as-is.
    AIME: use lm-eval task `doc_to_text` template exactly.
    """
    if problem is not None and str(problem.get("benchmark", "")).lower() == "aime":
        return render_aime_prompt(problem)
    if problem is not None and str(problem.get("benchmark", "")).lower() == "gsm8k":
        return f"Question: {problem_text}\nAnswer:"
    if problem is not None and str(problem.get("benchmark", "")).lower() == "ifeval":
        return problem_text
    if problem is not None and str(problem.get("benchmark", "")).lower() in {"humaneval", "humaneval_64"}:
        # Match lm-eval humaneval doc_to_text: "{{prompt}}"
        return problem_text
    if problem is not None and str(problem.get("benchmark", "")).lower() == "humaneval_instruct":
        # Match lm-eval humaneval_instruct doc_to_text + gen_prefix semantics.
        return (
            "Write a solution to the following problem and make sure that it passes the tests:\n"
            "```python\n"
            f"{problem_text}\n"
            "```\n"
            "Here is the completed function:\n"
            "```python\n"
            f"{problem_text}\n"
        )
    benchmark = str(problem.get("benchmark", "")).lower() if isinstance(problem, dict) else ""
    if benchmark == "gpqa":
        if force_mc_explanation_then_answer:
            return append_mc_output_instructions(problem_text, benchmark=benchmark)
        return problem_text
    if benchmark == "hendrycks_math":
        if _resolve_hendrycks_prompt_mode() == "final_answer_contract":
            return (
                "Solve the following math problem step by step. Show your reasoning clearly, "
                "then end with a line of the form:\n\n"
                "Final answer: <answer>\n\n"
                "Problem:\n"
                f"{problem_text}\n"
            )
        return f"Problem: {problem_text}\nAnswer:"
    return FEWSHOT_PREFIX + "Problem:\n" + problem_text + "\n\nSolution:"


def get_stop_strings_for_prompt(prompt_text: str, problem: dict | None = None) -> list[str]:
    """Return generation stop strings based on prompt style."""
    if problem is not None and str(problem.get("benchmark", "")).lower() == "aime":
        return get_aime_stop_strings(problem)
    if problem is not None and str(problem.get("benchmark", "")).lower() == "gsm8k":
        return GSM8K_STOP_STRINGS
    if problem is not None and str(problem.get("benchmark", "")).lower() == "ifeval":
        return IFEVAL_STOP_STRINGS
    if problem is not None and str(problem.get("benchmark", "")).lower() in {"humaneval", "humaneval_64"}:
        return HUMANEVAL_STOP_STRINGS
    if problem is not None and str(problem.get("benchmark", "")).lower() == "humaneval_instruct":
        return HUMANEVAL_INSTRUCT_STOP_STRINGS
    if problem is not None and str(problem.get("benchmark", "")).lower() == "gpqa":
        return GPQA_STOP_STRINGS
    if problem is not None and str(problem.get("benchmark", "")).lower() == "hendrycks_math":
        if _resolve_hendrycks_prompt_mode() == "final_answer_contract":
            return HENDRYCKS_FINAL_CONTRACT_STOP_STRINGS
        return HENDRYCKS_SIMPLE_STOP_STRINGS
    if prompt_text.lstrip().startswith(GPQA_STOP_STRING):
        return GPQA_STOP_STRINGS
    return [STOP_STRING]


@lru_cache(maxsize=1)
def _resolve_hendrycks_prompt_mode() -> str:
    try:
        cfg = load_config()
        return get_hendrycks_prompt_mode(cfg)
    except Exception:
        return "simple_problem_answer"
