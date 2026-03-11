"""Reward functions for delta/encoder/REINFORCE learning.

Delegates answer checking entirely to lm_eval's hendrycks_math utils.
"""

from __future__ import annotations

from lm_eval.tasks.hendrycks_math.utils import (
    is_equiv,
    last_boxed_only_string,
    remove_boxed,
)

SUPPORTED_REWARD_MODES = {"correctness", "correctness - length/max_length"}


def extract_answer(generated: str) -> str:
    """Extract the answer from a generated string using $ delimiters.

    Same logic as hendrycks_math process_results: if two or more $
    delimiters exist, take the text between first and last $.
    """
    indices = [i for i, c in enumerate(generated) if c == "$"]
    if len(indices) > 1:
        return generated[indices[0] + 1 : indices[-1]]
    return generated


def compute_correctness(generated: str, gold_solution: str) -> float:
    """Binary correctness via lm_eval's is_equiv."""
    boxed = last_boxed_only_string(gold_solution)
    if boxed is None:
        return 0.0
    try:
        gold = remove_boxed(boxed)
    except (AssertionError, Exception):
        return 0.0
    answer = extract_answer(generated)
    return 1.0 if is_equiv(answer, gold) else 0.0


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
