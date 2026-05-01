from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from train_lora_split import (
    LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH,
    LORA_OBJECTIVE_MODE_CORRECTNESS_MINUS_LENGTH,
    _normalize_lora_objective_mode,
    _objective_from_components,
)


def test_default_objective_mode_formula_is_unchanged():
    got = _objective_from_components(
        correctness=1.0,
        num_tokens=256,
        reward_t=1024,
        lambda_correctness=1.0,
        lambda_length=0.05,
        objective_mode=LORA_OBJECTIVE_MODE_CORRECTNESS_MINUS_LENGTH,
    )
    assert got == pytest.approx(1.0 - 0.05 * (256.0 / 1024.0))


def test_corr_t_over_length_mode_formula():
    got = _objective_from_components(
        correctness=1.0,
        num_tokens=256,
        reward_t=1024,
        lambda_correctness=3.0,
        lambda_length=9.0,
        objective_mode=LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH,
    )
    assert got == pytest.approx(4.0)


def test_corr_t_over_length_returns_zero_for_zero_length():
    got = _objective_from_components(
        correctness=1.0,
        num_tokens=0,
        reward_t=1024,
        lambda_correctness=1.0,
        lambda_length=1.0,
        objective_mode=LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH,
    )
    assert got == 0.0


def test_objective_mode_parser_rejects_unknown_mode():
    with pytest.raises(ValueError):
        _normalize_lora_objective_mode("unknown-mode")
