from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from reward import compute_correctness


def _problem() -> dict:
    return {"benchmark": "hendrycks_math"}


def test_hendrycks_uses_last_non_nested_dollar_expression():
    generated = "scratch $1$ extra derivation $17$ trailing notes"
    gold_solution = "some derivation ... final is \\boxed{17}"
    got = compute_correctness(generated, gold_solution, problem=_problem())
    assert got == 1.0


def test_hendrycks_respects_problem_stop_string_before_extraction():
    generated = "$17$ Problem: next question header starts here"
    gold_solution = "gold final \\boxed{17}"
    got = compute_correctness(generated, gold_solution, problem=_problem())
    assert got == 1.0


def test_hendrycks_falls_back_to_full_text_when_no_dollar_expression():
    generated = "17"
    gold_solution = "gold final \\boxed{17}"
    got = compute_correctness(generated, gold_solution, problem=_problem())
    assert got == 1.0


def test_hendrycks_unmatched_dollar_falls_back_and_can_fail():
    generated = "reasoning starts $17 and never closes"
    gold_solution = "gold final \\boxed{17}"
    got = compute_correctness(generated, gold_solution, problem=_problem())
    assert got == 0.0


def test_hendrycks_falls_back_to_last_boxed_when_no_dollar_span():
    generated = "work... final value is \\boxed{17} with no dollar delimiters"
    gold_solution = "gold final \\boxed{17}"
    got = compute_correctness(generated, gold_solution, problem=_problem())
    assert got == 1.0
