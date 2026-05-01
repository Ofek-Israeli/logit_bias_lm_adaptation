from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from hendrycks_stop import build_hendrycks_generate_kwargs
from minerva_prompt import HENDRYCKS_FINAL_ANSWER_STOP


def test_hendrycks_simple_mode_omits_generate_stop_strings():
    kwargs = build_hendrycks_generate_kwargs(
        tokenizer=object(),
        problem={"benchmark": "hendrycks_math"},
        input_ids=torch.zeros((1, 4), dtype=torch.long),
        stop_strings=["Problem:"],
    )
    assert "stop_strings" not in kwargs
    assert "tokenizer" not in kwargs
    assert "stopping_criteria" not in kwargs


def test_hendrycks_contract_mode_uses_stopping_criteria_only():
    kwargs = build_hendrycks_generate_kwargs(
        tokenizer=object(),
        problem={"benchmark": "hendrycks_math"},
        input_ids=torch.zeros((2, 5), dtype=torch.long),
        stop_strings=[HENDRYCKS_FINAL_ANSWER_STOP],
    )
    assert "stopping_criteria" in kwargs
    assert "stop_strings" not in kwargs
    assert "tokenizer" not in kwargs


def test_non_hendrycks_preserves_stop_strings():
    marker = object()
    kwargs = build_hendrycks_generate_kwargs(
        tokenizer=marker,
        problem={"benchmark": "gsm8k"},
        input_ids=torch.zeros((1, 3), dtype=torch.long),
        stop_strings=["Question:"],
    )
    assert kwargs["stop_strings"] == ["Question:"]
    assert kwargs["tokenizer"] is marker
