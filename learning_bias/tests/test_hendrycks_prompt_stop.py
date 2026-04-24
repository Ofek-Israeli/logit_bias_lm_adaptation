from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from minerva_prompt import (
    build_prompt,
    get_stop_strings_for_prompt,
)


def test_hendrycks_prompt_matches_project_contract():
    problem = {"benchmark": "hendrycks_math"}
    prompt = build_prompt("What is 2+2?", problem)
    assert prompt == "Problem: What is 2+2?\nAnswer:"


def test_hendrycks_stop_strings_use_problem_header_stop():
    problem = {"benchmark": "hendrycks_math"}
    prompt = build_prompt("x?", problem)
    stop_strings = get_stop_strings_for_prompt(prompt, problem)
    assert stop_strings == ["Problem:"]
