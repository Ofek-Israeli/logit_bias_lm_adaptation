"""Reward functions for delta/encoder/REINFORCE learning.

Delegates answer checking to lm_eval's minerva_math utils, which use
the Minerva-style "Final Answer" extraction and SymPy-based equivalence.
"""

from __future__ import annotations

from lm_eval.tasks.minerva_math.utils import (
    get_unnormalized_answer,
    is_equiv,
    last_boxed_only_string,
    normalize_final_answer,
    remove_boxed,
)

SUPPORTED_REWARD_MODES = {"correctness", "correctness - length/max_length"}


def extract_answer(generated: str) -> str:
    """Extract and normalize the answer from a generated string.

    Uses Minerva-style extraction: looks for
    "Final Answer: The final answer is X. I hope it is correct."
    Falls back to "[invalidanswer]" if the pattern is absent.
    """
    raw = get_unnormalized_answer(generated)
    return normalize_final_answer(raw)


def compute_correctness(generated: str, gold_solution: str) -> float:
    """Binary correctness via minerva_math's SymPy-based is_equiv."""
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
) -> float:
    """Compute reward under the configured mode.

    Modes:
      - "correctness": binary 0/1
      - "correctness - length/max_length": correctness - num_tokens/max_length
    """
    if mode not in SUPPORTED_REWARD_MODES:
        raise ValueError(
            f"Unknown reward mode: {mode!r}. "
            f"Supported: {SUPPORTED_REWARD_MODES}"
        )

    c = compute_correctness(generated, gold_solution)

    if mode == "correctness":
        return c
    else:
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")
        return c - num_tokens / max_length
