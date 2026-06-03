from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from hendrycks_stop import build_hendrycks_generate_kwargs


def test_hendrycks_forwards_default_stop_strings():
    marker = object()
    kwargs = build_hendrycks_generate_kwargs(
        tokenizer=marker,
        problem={"benchmark": "hendrycks_math"},
        input_ids=torch.zeros((1, 4), dtype=torch.long),
        stop_strings=["Problem:"],
    )
    assert kwargs["stop_strings"] == ["Problem:"]
    assert kwargs["tokenizer"] is marker
    assert "stopping_criteria" not in kwargs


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
