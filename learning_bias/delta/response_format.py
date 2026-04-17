"""Utilities for explanation-first MC response formatting and parsing."""

from __future__ import annotations

import re

MC_FINAL_ANSWER_RE = re.compile(
    r"(?im)^\s*(?:final\s+answer|answer)\s*[:\-]\s*\(?\s*([ABCD])\s*\)?\s*$"
)
MC_INLINE_FINAL_ANSWER_RE = re.compile(
    r"(?i)\b(?:final\s+answer|answer)\s*[:\-]\s*\(?\s*([ABCD])\s*\)?\b"
)
MC_FALLBACK_ANSWER_RE = re.compile(r"\(([ABCD])\)", flags=re.IGNORECASE)

GPQA_EXPLANATION_ANSWER_INSTRUCTIONS = (
    "\n\nPlease format your response exactly as:\n"
    "<explanation>\n"
    "Answer: (X)\n"
    "Where X is one of A, B, C, or D. Write the explanation first, then the final answer line last."
)


def append_mc_output_instructions(prompt_text: str, benchmark: str | None = None) -> str:
    """Append explanation-first MC output instructions for supported tasks."""
    benchmark_l = str(benchmark or "").lower()
    looks_like_gpqa = prompt_text.lstrip().startswith(
        "What is the correct answer to this question:"
    ) and "Choices:\n(A)" in prompt_text
    if benchmark_l != "gpqa" and not looks_like_gpqa:
        return prompt_text
    if GPQA_EXPLANATION_ANSWER_INSTRUCTIONS in prompt_text:
        return prompt_text
    return prompt_text + GPQA_EXPLANATION_ANSWER_INSTRUCTIONS


def extract_final_answer_letter(text: str, strict: bool = True) -> str | None:
    """Extract final MC answer letter from generated text.

    Strict mode only accepts explicit ``Answer:``/``Final Answer:`` markers and
    returns the last such marker to support explanation-first outputs.
    """
    if not text:
        return None
    if strict:
        matches = MC_FINAL_ANSWER_RE.findall(text)
        if matches:
            return matches[-1].upper()
        inline = MC_INLINE_FINAL_ANSWER_RE.findall(text)
        if inline:
            return inline[-1].upper()
        return None
    matches = MC_FINAL_ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    inline = MC_INLINE_FINAL_ANSWER_RE.findall(text)
    if inline:
        return inline[-1].upper()
    fallback = MC_FALLBACK_ANSWER_RE.findall(text)
    if fallback:
        return fallback[-1].upper()
    return None


def extract_explanation_only(text: str) -> str:
    """Return explanation body only (no Answer line, no prefix label)."""
    if not text:
        return ""
    lines = text.splitlines()
    kept_lines: list[str] = []
    for line in lines:
        if MC_FINAL_ANSWER_RE.match(line):
            continue
        kept_lines.append(line)
    explanation = "\n".join(kept_lines).strip()
    explanation = re.sub(r"(?is)^\s*explanation\s*:\s*", "", explanation).strip()
    return explanation
