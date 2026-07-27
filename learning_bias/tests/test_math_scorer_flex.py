from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from reward import (  # noqa: E402
    DEFAULT_MATH_SCORER,
    SUPPORTED_MATH_SCORERS,
    _flex_candidates,
    compute_correctness,
    compute_reward,
)


def _problem(benchmark: str = "hendrycks_math") -> dict:
    return {"benchmark": benchmark}


def _flex(generated: str, gold_solution: str, benchmark: str = "hendrycks_math") -> float:
    return compute_correctness(
        generated, gold_solution, problem=_problem(benchmark), math_scorer="flex"
    )


def _strict(generated: str, gold_solution: str) -> float:
    return compute_correctness(
        generated, gold_solution, problem=_problem(), math_scorer="lm_eval"
    )


def test_default_scorer_is_harness_comparable():
    assert DEFAULT_MATH_SCORER == "lm_eval"
    assert SUPPORTED_MATH_SCORERS == {"lm_eval", "flex"}


def test_unknown_scorer_is_rejected():
    with pytest.raises(ValueError, match="Unknown math_scorer"):
        compute_correctness("x", "y", problem=_problem(), math_scorer="nope")


# --- cases the default scorer misses purely on format ----------------------


def test_flex_reads_trailing_equation():
    generated = "Finally, we find $a+b$: $a+b=-3+3=0$"
    gold = r"\boxed{0}"
    assert _strict(generated, gold) == 0.0
    assert _flex(generated, gold) == 1.0


def test_flex_reads_prose_answer():
    generated = "So a + b = -3 + 3 = 0.\n\nThe answer is 0."
    gold = r"\boxed{0}"
    assert _strict(generated, gold) == 0.0
    assert _flex(generated, gold) == 1.0


def test_flex_reads_display_math_equation():
    generated = "Solving gives \\[ x = 17 \\]"
    gold = r"\boxed{17}"
    assert _flex(generated, gold) == 1.0


def test_flex_reads_equation_inside_boxed():
    generated = "Therefore \\boxed{a+b=0}"
    gold = r"\boxed{0}"
    assert _flex(generated, gold) == 1.0


# --- cases the flex scorer must NOT credit --------------------------------


def test_flex_does_not_credit_an_inequality_bound():
    generated = "We conclude $x \\geq 5$."
    assert _flex(generated, r"\boxed{5}") == 0.0


def test_flex_keeps_wrong_answers_wrong():
    generated = "The answer is 42."
    assert _flex(generated, r"\boxed{7}") == 0.0


def test_flex_returns_zero_without_gold_boxed_answer():
    assert _flex("The answer is 3.", "a solution with no boxed answer") == 0.0


# --- the superset property ------------------------------------------------


@pytest.mark.parametrize(
    "generated",
    [
        "scratch $1$ extra derivation $17$ trailing notes",
        "$17$ Problem: next question header starts here",
        "17",
        "work... final value is \\boxed{17} with no dollar delimiters",
        "reasoning starts $17 and never closes",
        "Therefore, the final answer is $17$.",
        "",
    ],
)
def test_flex_never_rejects_what_the_default_scorer_accepts(generated: str):
    gold = r"gold final \boxed{17}"
    if _strict(generated, gold) == 1.0:
        assert _flex(generated, gold) == 1.0


def test_flex_candidates_include_the_default_scorer_candidates():
    generated = "derivation $2+2=4$ and also \\boxed{4}"
    candidates = _flex_candidates(generated)
    assert "2+2=4" in candidates
    assert "4" in candidates


# --- plumbing -------------------------------------------------------------


def test_flex_applies_to_minerva_math_benchmark():
    generated = "Finally $a+b=-3+3=0$"
    gold = r"\boxed{0}"
    assert _flex(generated, gold, benchmark="minerva_math") == 1.0


def test_math_scorer_is_ignored_for_non_math_benchmarks():
    generated = "The final answer is 18\n#### 18"
    gold = "18"
    strict_score = compute_correctness(
        generated, gold, problem=_problem("gsm8k"), math_scorer="lm_eval"
    )
    flex_score = compute_correctness(
        generated, gold, problem=_problem("gsm8k"), math_scorer="flex"
    )
    assert strict_score == flex_score


def test_compute_reward_forwards_the_scorer():
    generated = "Finally $a+b=-3+3=0$"
    gold = r"\boxed{0}"
    kwargs = dict(mode="correctness", max_length=64, num_tokens=8, problem=_problem())
    assert compute_reward(generated, gold, math_scorer="lm_eval", **kwargs) == 0.0
    assert compute_reward(generated, gold, math_scorer="flex", **kwargs) == 1.0
