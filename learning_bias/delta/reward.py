"""Reward functions for delta/encoder/REINFORCE learning.

Delegates answer checking to lm_eval's minerva_math utils, which use
the Minerva-style "Final Answer" extraction and SymPy-based equivalence.
"""

from __future__ import annotations

import re

from lm_eval.api.metrics import exact_match_hf_evaluate
from lm_eval.filters.extraction import RegexFilter
from lm_eval.filters.selection import TakeFirstFilter
from aime_harness_adapter import get_aime_answer_key
from lm_eval.tasks.aime.utils import process_results as aime_process_results
from lm_eval.tasks.ifeval.utils import process_results as ifeval_process_results
from lm_eval.tasks.minerva_math.utils import (
    get_unnormalized_answer,
    is_equiv,
    last_boxed_only_string,
    normalize_final_answer,
    remove_boxed,
)
from response_format import extract_final_answer_letter

SUPPORTED_REWARD_MODES = {"correctness", "correctness - length/max_length"}
GSM8K_EXACT_MATCH_REGEXES_TO_IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]
_GSM8K_FLEX_REGEX_FILTER = RegexFilter(
    regex_pattern=r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
    group_select=-1,
)
_GSM8K_TAKE_FIRST_FILTER = TakeFirstFilter()
_HUMANEVAL_BENCHMARKS = {"humaneval", "humaneval_instruct", "humaneval_64"}


def _compute_gsm8k_correctness_lm_eval(
    generated: str,
    gold_solution: str,
    problem: dict | None = None,
) -> float:
    """Score GSM8K with lm-eval's built-in extraction + exact_match metric."""
    docs = [{}]
    extracted = list(
        _GSM8K_FLEX_REGEX_FILTER.apply(
            resps=[[str(generated)]],
            docs=docs,
        )
    )
    extracted_first = list(_GSM8K_TAKE_FIRST_FILTER.apply(extracted, docs))
    pred = str(extracted_first[0]) if extracted_first else "[invalid]"
    result = exact_match_hf_evaluate(
        predictions=[pred],
        references=[str(gold_solution)],
        regexes_to_ignore=GSM8K_EXACT_MATCH_REGEXES_TO_IGNORE,
        ignore_case=True,
        ignore_punctuation=False,
    )
    return float(result.get("exact_match", 0.0) >= 1.0)


def extract_answer(generated: str) -> str:
    """Extract and normalize the answer from a generated string.

    Uses Minerva-style extraction: looks for
    "Final Answer: The final answer is X. I hope it is correct."
    Falls back to "[invalidanswer]" if the pattern is absent.
    """
    raw = get_unnormalized_answer(generated)
    return normalize_final_answer(raw)


<<<<<<< HEAD
def compute_correctness(
    generated: str,
    gold_solution: str,
    problem: dict | None = None,
    strict_mc_final_answer_parsing: bool = True,
) -> float:
=======
def _compute_humaneval_correctness_lm_eval(
    generated: str,
    gold_solution: str,
    problem: dict | None = None,
) -> float:
    """Score HumanEval with lm-eval's built-in `pass_at_k` (k=1)."""
    # Import lazily so non-HumanEval workflows don't require HF_ALLOW_CODE_EVAL.
    from lm_eval.tasks.humaneval.utils import (
        build_predictions as humaneval_build_predictions,
        build_predictions_instruct as humaneval_build_predictions_instruct,
        pass_at_k as humaneval_pass_at_k,
    )

    benchmark = str(problem.get("benchmark", "")).lower() if isinstance(problem, dict) else ""
    doc = {
        "prompt": str(problem.get("prompt", problem.get("problem", "")))
        if isinstance(problem, dict)
        else "",
    }
    resps = [[str(generated)]]
    if benchmark == "humaneval_instruct":
        predictions = humaneval_build_predictions_instruct(resps, [doc])
    else:
        predictions = humaneval_build_predictions(resps, [doc])

    metric_result = humaneval_pass_at_k(
        references=[str(gold_solution)],
        predictions=predictions,
        k=[1],
    )
    if isinstance(metric_result, dict):
        if "pass@1" in metric_result:
            return float(metric_result["pass@1"])
        if metric_result:
            return float(next(iter(metric_result.values())))
        return 0.0
    return float(metric_result)


def compute_correctness(generated: str, gold_solution: str, problem: dict | None = None) -> float:
>>>>>>> b028e4524c64b955270b2c99bccab7fe3e850ea8
    """Binary correctness for Minerva-style and GPQA-style targets."""
    benchmark = str(problem.get("benchmark", "")).lower() if isinstance(problem, dict) else ""
    if benchmark in _HUMANEVAL_BENCHMARKS:
        return _compute_humaneval_correctness_lm_eval(generated, gold_solution, problem=problem)
    if benchmark == "ifeval":
        doc = {
            "key": problem.get("key"),
            "prompt": problem.get("problem"),
            "instruction_id_list": problem.get("instruction_id_list"),
            "kwargs": problem.get("kwargs"),
        }
        result = ifeval_process_results(doc, [generated])
        return float(result.get("prompt_level_strict_acc", 0))
    if benchmark == "aime":
        doc: dict = {}
        if isinstance(problem, dict) and isinstance(problem.get("aime_doc"), dict):
            doc.update(problem["aime_doc"])
        answer_key = get_aime_answer_key(problem or {})
        doc[answer_key] = str(gold_solution)
        result = aime_process_results(doc, [generated])
        return float(result.get("exact_match", 0))
    if benchmark == "gsm8k":
        return _compute_gsm8k_correctness_lm_eval(generated, gold_solution, problem=problem)

    benchmark_is_gpqa = benchmark == "gpqa"
    mc_gold = _extract_choice_label(gold_solution)
    if mc_gold is not None:
        mc_pred = _extract_choice_label(
            generated,
            strict=bool(strict_mc_final_answer_parsing and benchmark_is_gpqa),
        )
        return 1.0 if mc_pred == mc_gold else 0.0

    boxed = last_boxed_only_string(gold_solution)
    if boxed is None:
        return 0.0
    try:
        gold = remove_boxed(boxed)
    except (AssertionError, Exception):
        return 0.0
    gold_normalized = normalize_final_answer(gold)
    answer = extract_answer(generated)
    return 1.0 if is_equiv(answer, gold_normalized) else 0.0


def compute_reward(
    generated: str,
    gold_solution: str,
    mode: str,
    max_length: int,
    num_tokens: int,
    lambda_correctness: float = 1.0,
    lambda_length: float = 1.0,
    problem: dict | None = None,
    strict_mc_final_answer_parsing: bool = True,
) -> float:
    """Compute reward under the configured mode.

    Modes:
      - "correctness": lambda_c * correctness
      - "correctness - length/max_length":
            lambda_c * correctness - lambda_l * (num_tokens / max_length)
    """
    if mode not in SUPPORTED_REWARD_MODES:
        raise ValueError(
            f"Unknown reward mode: {mode!r}. "
            f"Supported: {SUPPORTED_REWARD_MODES}"
        )

    c = compute_correctness(
        generated,
        gold_solution,
        problem=problem,
        strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
    )

    if mode == "correctness":
        return lambda_correctness * c
    else:
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")
        return lambda_correctness * c - lambda_length * (num_tokens / max_length)


def _extract_choice_label(text: str, strict: bool = False) -> str | None:
    """Extract a normalized multiple-choice label from free text.

    Returns one of "(A)", "(B)", "(C)", "(D)" when detected.
    """
    letter = extract_final_answer_letter(text, strict=strict)
    if letter is not None:
        return f"({letter})"

    if strict:
        return None

    # Prefer explicit "Answer: X" style if present.
    m = re.search(r"answer\s*[:\-]?\s*\(?\s*([ABCD])\s*\)?", text, flags=re.IGNORECASE)
    if m:
        return f"({m.group(1).upper()})"

    # Fall back to first standalone option token.
    m = re.search(r"\(([ABCD])\)", text, flags=re.IGNORECASE)
    if m:
        return f"({m.group(1).upper()})"

    m = re.search(r"\b([ABCD])\b", text, flags=re.IGNORECASE)
    if m:
        return f"({m.group(1).upper()})"

    return None
