"""GPQA / MC response formatting helpers for prompts and parsing."""

from __future__ import annotations

import re

_FINAL_ANSWER_SPLIT_RE = re.compile(
    r"(?is)\n\s*(?:Final Answer\s*:|The final answer is)\s*",
)


def append_mc_output_instructions(problem_text: str, benchmark: str = "") -> str:
    """Append instructions so the model explains then commits to one letter answer.

    Used for GPQA-style multiple choice when ``force_mc_explanation_then_answer`` is on.
    """
    _ = benchmark  # reserved for benchmark-specific wording
    suffix = (
        "\n\nBefore answering, briefly explain your reasoning. "
        "Then end your response with a single line exactly of the form:\n"
        "Final Answer: The final answer is (X). I hope it is correct.\n"
        "where X is one of A, B, C, or D matching your chosen option."
    )
    if suffix.strip() in problem_text:
        return problem_text
    return problem_text.rstrip() + suffix


def extract_explanation_only(generated_text_full: str) -> str:
    """Return the explanation portion, dropping the final-answer tail if present."""
    if not generated_text_full:
        return ""
    m = _FINAL_ANSWER_SPLIT_RE.search(generated_text_full)
    if m:
        return generated_text_full[: m.start()].rstrip()
    # Fallback: strip common boxed final lines
    lower = generated_text_full.lower()
    idx = lower.rfind("final answer")
    if idx != -1:
        return generated_text_full[:idx].rstrip()
    return generated_text_full


def extract_final_answer_letter(text: str, strict: bool = True) -> str | None:
    """Extract A/B/C/D from a model response.

    When ``strict`` is True, prefer the letter after the Minerva-style
    ``Final Answer: The final answer is ...`` line; otherwise allow broader patterns.
    """
    if not text or not str(text).strip():
        return None

    if strict:
        m = re.search(
            r"(?is)Final Answer\s*:\s*The final answer is\s*\(?\s*([ABCD])\s*\)?",
            text,
        )
        if m:
            return m.group(1).upper()
        m = re.search(
            r"(?is)The final answer is\s*\(?\s*([ABCD])\s*\)?",
            text,
        )
        if m:
            return m.group(1).upper()

    m = re.search(r"(?i)final answer\s*:\s*\(?\s*([ABCD])\s*\)?", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"\(([ABCD])\)", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?i)\banswer\s*:\s*\(?\s*([ABCD])\s*\)?", text)
    if m:
        return m.group(1).upper()
    return None
