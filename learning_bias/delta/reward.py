"""Reward functions for delta/encoder/REINFORCE learning.

Benchmark scoring delegates to lm-evaluation-harness built-ins. The exception is
MATH answer extraction: lm-eval's extractors are coupled to the prompts they ship
with, so a "flex" variant is offered for free-form chain-of-thought output. Gold
extraction and equivalence still come from lm-eval in every case.
"""

from __future__ import annotations

import re
from functools import lru_cache

from lm_eval.api.metrics import exact_match_hf_evaluate
from lm_eval.filters.extraction import RegexFilter
from lm_eval.filters.selection import TakeFirstFilter
from aime_harness_adapter import get_aime_answer_key
from lm_eval.tasks.aime.utils import process_results as aime_process_results
from lm_eval.tasks.gpqa.generative.utils import preprocess as gpqa_preprocess
from lm_eval.tasks.hendrycks_math.utils import (
    is_equiv as hendrycks_is_equiv,
    last_boxed_only_string as hendrycks_last_boxed_only_string,
    remove_boxed as hendrycks_remove_boxed,
)
from lm_eval.tasks.minerva_math.utils import (
    last_boxed_only_string,
    normalize_final_answer,
    process_results as minerva_process_results,
    remove_boxed,
)

SUPPORTED_REWARD_MODES = {"correctness", "correctness - length/max_length"}
# MATH answer-extraction variants. "lm_eval" keeps the harness-comparable
# extraction; "flex" additionally reads trailing equations and prose answers.
# Only affects the MATH benchmarks; other tasks ignore it.
SUPPORTED_MATH_SCORERS = {"lm_eval", "flex"}
DEFAULT_MATH_SCORER = "lm_eval"
GSM8K_EXACT_MATCH_REGEXES_TO_IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]
_GSM8K_FLEX_REGEX_FILTER = RegexFilter(
    regex_pattern=r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
    group_select=-1,
)
_GSM8K_TAKE_FIRST_FILTER = TakeFirstFilter()
_GPQA_STRICT_MATCH_FILTER = RegexFilter(regex_pattern=r"(?<=The answer is )(.*)(?=.)")
_GPQA_TAKE_FIRST_FILTER = TakeFirstFilter()
_HUMANEVAL_BENCHMARKS = {"humaneval", "humaneval_instruct", "humaneval_64"}
_HENDRYCKS_GENERATE_UNTIL = ("Problem:",)
_NON_NESTED_DOLLAR_SPAN_RE = re.compile(r"\$([^$]+)\$", flags=re.DOTALL)
_MATH_BENCHMARKS = {"hendrycks_math", "minerva_math"}
_FLEX_ANSWER_CUE_RE = re.compile(
    r"(?i)(?:the\s+(?:final\s+)?answer\s+is|final\s+answer\s*[:=]|"
    r"answer\s*[:=]|therefore,?)\s*(?P<answer>[^\n]{1,160}?)\s*\.?\s*$"
)
_FLEX_CUE_WINDOW = 400
_FLEX_LATEX_WRAPPERS = (("\\(", "\\)"), ("\\[", "\\]"))
_SUPPORTED_BENCHMARKS = {
    "hendrycks_math",
    "minerva_math",
    "gpqa",
    "gsm8k",
    "aime",
    "ifeval",
    *_HUMANEVAL_BENCHMARKS,
}


def _apply_generate_until_stops(generated: str, stop_strings: tuple[str, ...]) -> str:
    text = str(generated)
    cut_positions = [text.find(stop) for stop in stop_strings if stop and stop in text]
    if not cut_positions:
        return text
    return text[: min(cut_positions)]


def _apply_first_filtered_value(filter_obj, generated: str, doc: dict) -> str:
    filtered = list(filter_obj.apply([[str(generated)]], [doc]))
    if not filtered:
        return "[invalid]"
    first = list(_GPQA_TAKE_FIRST_FILTER.apply(filtered, [doc]))
    if not first:
        return "[invalid]"
    return str(first[0])


def _extract_last_non_nested_dollar_expression(generated: str) -> str | None:
    matches = list(_NON_NESTED_DOLLAR_SPAN_RE.finditer(str(generated)))
    if not matches:
        return None
    candidate = str(matches[-1].group(1)).strip()
    return candidate or None



def _extract_last_boxed_expression(generated: str) -> str | None:
    boxed = hendrycks_last_boxed_only_string(str(generated))
    if boxed is None:
        return None
    try:
        candidate = str(hendrycks_remove_boxed(boxed)).strip()
    except Exception:
        return None
    return candidate or None



@lru_cache(maxsize=1)
def _get_ifeval_process_results():
    """Import IFEval scorer only when an IFEval benchmark is actually scored.

    This keeps unrelated workflows (e.g., GSM8K) from failing at module import
    time due to optional IFEval/NLTK runtime data setup.
    """
    from lm_eval.tasks.ifeval.utils import process_results as ifeval_process_results

    return ifeval_process_results


def _compute_gpqa_correctness_lm_eval(
    generated: str,
    gold_solution: str,
    problem: dict | None = None,
) -> float:
    """Score GPQA with lm-eval's built-in generative filters + exact_match."""
    if not isinstance(problem, dict) or not isinstance(problem.get("choices"), list):
        raise ValueError("GPQA scoring requires problem['choices'] from dataset_subset.")
    doc = {
        "choices": [
            gpqa_preprocess(choice)
            for choice in list((problem or {}).get("choices", []))
            if str(choice).strip()
        ]
    }
    filter_obj = _GPQA_STRICT_MATCH_FILTER
    pred = _apply_first_filtered_value(filter_obj, generated, doc)
    result = exact_match_hf_evaluate(
        predictions=[pred],
        references=[str(gold_solution)],
        ignore_case=True,
        ignore_punctuation=True,
    )
    return float(result.get("exact_match", 0.0) >= 1.0)


def _compute_hendrycks_math_correctness_lm_eval(generated: str, gold_solution: str) -> float:
    """Score Hendrycks MATH with lm-eval-compatible stop/normalization.

    The lm-eval task config for hendrycks_math uses `output_type: generate_until`
    with `until: ["Problem:"]`. To match that expected behavior in offline
    scoring, we apply the same stop truncation first, then extract the last
    non-nested `$...$` expression and compare using lm-eval Hendrycks
    normalization/equivalence helpers.
    """
    gold_boxed = hendrycks_last_boxed_only_string(str(gold_solution))
    if gold_boxed is None:
        return 0.0
    try:
        gold_answer = hendrycks_remove_boxed(gold_boxed)
    except Exception:
        return 0.0

    candidate = _apply_generate_until_stops(str(generated), _HENDRYCKS_GENERATE_UNTIL).strip()
    if not candidate:
        return 0.0
    extracted_dollar = _extract_last_non_nested_dollar_expression(candidate)
    extracted_boxed = _extract_last_boxed_expression(candidate)
    candidates = []
    if extracted_dollar is not None:
        candidates.append(extracted_dollar)
    if extracted_boxed is not None:
        candidates.append(extracted_boxed)
    if not candidates:
        candidates.append(candidate)
    for pred_answer in candidates:
        if hendrycks_is_equiv(pred_answer, gold_answer):
            return 1.0
    return 0.0


def _flex_strip_wrappers(text: str) -> str:
    """Peel ``$...$``, ``\\(...\\)``, ``\\[...\\]`` and ``\\boxed{...}`` off a candidate."""
    out = str(text).strip()
    for _ in range(4):
        before = out
        if out.count("$") == 2 and out.startswith("$") and out.endswith("$"):
            out = out[1:-1].strip()
        for left, right in _FLEX_LATEX_WRAPPERS:
            if (
                out.startswith(left)
                and out.endswith(right)
                and len(out) > len(left) + len(right)
            ):
                out = out[len(left) : -len(right)].strip()
        boxed_inner = _extract_last_boxed_expression(out)
        if boxed_inner is not None:
            out = boxed_inner.strip()
        if out == before:
            break
    return out.rstrip(".,;:").strip()


def _flex_strip_orphan_closer(text: str) -> str:
    """Drop a closing math delimiter orphaned by splitting inside one."""
    out = text.strip()
    for closer, opener in (("\\]", "\\["), ("\\)", "\\("), ("$", "$")):
        while out.endswith(closer) and opener not in out[: -len(closer)]:
            out = out[: -len(closer)].strip()
    return out


def _flex_equation_rhs(candidate: str) -> str | None:
    """Right-hand side of a trailing equation, e.g. ``a+b=-3+3=0`` -> ``0``.

    Only split on a bare ``=``; comparison operators (``\\geq``, ``\\le``, ``\\neq``,
    ``!=``, ``<=``, ``>=``) state a bound rather than the value, and taking their
    right side would credit the bound as the answer.
    """
    if "=" not in candidate:
        return None
    head, _, tail = candidate.rpartition("=")
    if head.endswith(("<", ">", "!", "\\le", "\\ge", "\\ne", "\\leq", "\\geq", "\\neq")):
        return None
    return _flex_strip_wrappers(_flex_strip_orphan_closer(tail)) or None


def _flex_prose_answer(text: str) -> str | None:
    match = _FLEX_ANSWER_CUE_RE.search(text[-_FLEX_CUE_WINDOW:])
    if match is None:
        return None
    return _flex_strip_wrappers(match.group("answer")) or None


def _flex_candidates(generated: str) -> list[str]:
    """Ordered, de-duplicated answer candidates for the flex MATH scorer."""
    text = _apply_generate_until_stops(str(generated), _HENDRYCKS_GENERATE_UNTIL).strip()
    if not text:
        return []

    extracted_dollar = _extract_last_non_nested_dollar_expression(text)
    extracted_boxed = _extract_last_boxed_expression(text)

    # Mirror the lm-eval-compatible scorer's candidate set first, so flex can
    # never reject a rollout that scorer accepts.
    widened: list[str | None] = [
        c for c in (extracted_dollar, extracted_boxed) if c is not None
    ] or [text]
    widened.append(_flex_prose_answer(text))
    widened += [_flex_equation_rhs(c) for c in widened if c is not None]
    widened += [_flex_strip_wrappers(c) for c in widened if c is not None]

    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in widened:
        if candidate is None:
            continue
        value = candidate.strip()
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _compute_math_correctness_flex(generated: str, gold_solution: str) -> float:
    """Score MATH against free-form output, reusing lm-eval gold/equivalence.

    lm-eval's MATH extractors are coupled to the prompts they ship with: the
    hendrycks_math task slices from the first ``$`` to the last ``$`` (written for a
    terse ``Answer: $X$`` completion) and minerva_math regexes for its 4-shot
    "The final answer is ..." phrasing. Chat-template CoT satisfies neither, and
    instead ends in a trailing equation (``$a+b=-3+3=0$``) or prose ("The answer
    is 0"), so a correct answer is scored wrong purely on format.

    This widens the candidate set only; gold extraction and equivalence remain
    lm-eval's. It is a superset of ``_compute_hendrycks_math_correctness_lm_eval``
    by construction (see ``_flex_candidates``).
    """
    gold_boxed = hendrycks_last_boxed_only_string(str(gold_solution))
    if gold_boxed is None:
        return 0.0
    try:
        gold_answer = hendrycks_remove_boxed(gold_boxed)
    except Exception:
        return 0.0
    for pred_answer in _flex_candidates(generated):
        if hendrycks_is_equiv(pred_answer, gold_answer):
            return 1.0
    return 0.0


def _compute_minerva_math_correctness_lm_eval(generated: str, gold_solution: str) -> float:
    """Score Minerva MATH with lm-eval minerva_math.process_results."""
    boxed = last_boxed_only_string(str(gold_solution))
    if boxed is None:
        return 0.0
    try:
        answer = normalize_final_answer(remove_boxed(boxed))
        result = minerva_process_results(
            {"solution": str(gold_solution), "answer": answer},
            [str(generated)],
        )
    except Exception:
        return 0.0
    return float(result.get("exact_match", 0))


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


def _compute_humaneval_correctness_lm_eval(
    generated: str,
    gold_solution: str,
    problem: dict | None = None,
) -> float:
    """Score HumanEval with lm-eval's built-in `pass_at_k` (k=1)."""
    # Import lazily so non-HumanEval workflows do not require code-eval setup.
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


def compute_correctness(
    generated: str,
    gold_solution: str,
    problem: dict | None = None,
    math_scorer: str = DEFAULT_MATH_SCORER,
) -> float:
    """Binary correctness using lm-eval built-ins for all supported tasks.

    ``math_scorer`` selects the MATH answer-extraction variant and is ignored for
    non-MATH benchmarks; see SUPPORTED_MATH_SCORERS.
    """
    benchmark = str(problem.get("benchmark", "")).lower().strip() if isinstance(problem, dict) else ""
    if benchmark not in _SUPPORTED_BENCHMARKS:
        raise ValueError(
            f"Unsupported or missing benchmark for compute_correctness: {benchmark!r}. "
            f"Supported benchmarks: {sorted(_SUPPORTED_BENCHMARKS)}"
        )
    if math_scorer not in SUPPORTED_MATH_SCORERS:
        raise ValueError(
            f"Unknown math_scorer: {math_scorer!r}. Supported: {sorted(SUPPORTED_MATH_SCORERS)}"
        )
    if math_scorer == "flex" and benchmark in _MATH_BENCHMARKS:
        return _compute_math_correctness_flex(generated, gold_solution)

    if benchmark in _HUMANEVAL_BENCHMARKS:
        return _compute_humaneval_correctness_lm_eval(generated, gold_solution, problem=problem)
    if benchmark == "ifeval":
        doc = {
            "key": problem.get("key"),
            "prompt": problem.get("problem"),
            "instruction_id_list": problem.get("instruction_id_list"),
            "kwargs": problem.get("kwargs"),
        }
        ifeval_process_results = _get_ifeval_process_results()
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
    if benchmark == "hendrycks_math":
        return _compute_hendrycks_math_correctness_lm_eval(generated, gold_solution)
    if benchmark == "minerva_math":
        return _compute_minerva_math_correctness_lm_eval(generated, gold_solution)
    if benchmark == "gpqa":
        return _compute_gpqa_correctness_lm_eval(
            generated,
            gold_solution,
            problem=problem,
        )
    raise ValueError(f"Unreachable benchmark dispatch path: {benchmark!r}")


def compute_reward(
    generated: str,
    gold_solution: str,
    mode: str,
    max_length: int,
    num_tokens: int,
    lambda_correctness: float = 1.0,
    lambda_length: float = 1.0,
    problem: dict | None = None,
    math_scorer: str = DEFAULT_MATH_SCORER,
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

    correctness = compute_correctness(
        generated,
        gold_solution,
        problem=problem,
        math_scorer=math_scorer,
    )

    if mode == "correctness":
        return lambda_correctness * correctness
    else:
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")
        return lambda_correctness * correctness - lambda_length * (num_tokens / max_length)
