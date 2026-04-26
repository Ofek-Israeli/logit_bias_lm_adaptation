"""Reward functions for delta/encoder/REINFORCE learning.

All benchmark scoring delegates to lm-evaluation-harness built-ins.
"""

from __future__ import annotations

import re
from functools import lru_cache

from config_loader import get_hendrycks_extraction_mode, load_config
from lm_eval.api.metrics import exact_match_hf_evaluate
from lm_eval.filters.extraction import MultiChoiceRegexFilter, RegexFilter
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
GSM8K_EXACT_MATCH_REGEXES_TO_IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]
_GSM8K_FLEX_REGEX_FILTER = RegexFilter(
    regex_pattern=r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
    group_select=-1,
)
_GSM8K_TAKE_FIRST_FILTER = TakeFirstFilter()
_GPQA_STRICT_MATCH_FILTER = RegexFilter(regex_pattern=r"(?<=The answer is )(.*)(?=.)")
_GPQA_FLEX_EXTRACT_FILTER = MultiChoiceRegexFilter(
    regex_pattern=r"(\([A-Z]\))",
    group_select=-1,
    ignore_case=True,
    ignore_punctuation=True,
)
_GPQA_TAKE_FIRST_FILTER = TakeFirstFilter()
_HUMANEVAL_BENCHMARKS = {"humaneval", "humaneval_instruct", "humaneval_64"}
_HENDRYCKS_GENERATE_UNTIL = ("Problem:",)
_NON_NESTED_DOLLAR_SPAN_RE = re.compile(r"\$([^$]+)\$", flags=re.DOTALL)
_FINAL_ANSWER_LINE_RE = re.compile(r"Final answer:\s*(.+)", flags=re.IGNORECASE)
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


def _extract_final_answer_line(generated: str) -> str | None:
    text = str(generated)
    matches = list(_FINAL_ANSWER_LINE_RE.finditer(text))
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
def _resolve_hendrycks_extraction_mode() -> str:
    try:
        cfg = load_config()
        return get_hendrycks_extraction_mode(cfg)
    except Exception:
        return "last_dollar_or_last_boxed"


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
    strict_mc_final_answer_parsing: bool = True,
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
    filter_obj = _GPQA_STRICT_MATCH_FILTER if strict_mc_final_answer_parsing else _GPQA_FLEX_EXTRACT_FILTER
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
    extraction_mode = _resolve_hendrycks_extraction_mode()
    if extraction_mode == "final_line_then_last_dollar":
        extracted_line = _extract_final_answer_line(candidate)
        if extracted_line is not None:
            pred_answer = extracted_line
        else:
            extracted_dollar = _extract_last_non_nested_dollar_expression(candidate)
            pred_answer = extracted_dollar if extracted_dollar is not None else candidate
        return float(hendrycks_is_equiv(pred_answer, gold_answer))
    else:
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
    strict_mc_final_answer_parsing: bool = True,
) -> float:
    """Binary correctness using lm-eval built-ins for all supported tasks."""
    benchmark = str(problem.get("benchmark", "")).lower().strip() if isinstance(problem, dict) else ""
    if benchmark not in _SUPPORTED_BENCHMARKS:
        raise ValueError(
            f"Unsupported or missing benchmark for compute_correctness: {benchmark!r}. "
            f"Supported benchmarks: {sorted(_SUPPORTED_BENCHMARKS)}"
        )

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
            strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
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

    correctness = compute_correctness(
        generated,
        gold_solution,
        problem=problem,
        strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
    )

    if mode == "correctness":
        return lambda_correctness * correctness
    else:
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")
        return lambda_correctness * correctness - lambda_length * (num_tokens / max_length)
