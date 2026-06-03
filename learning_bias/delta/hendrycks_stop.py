from __future__ import annotations

from typing import Any


def build_hendrycks_generate_kwargs(
    *,
    tokenizer,
    problem: dict | None,
    input_ids,
    stop_strings: list[str],
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    benchmark = str((problem or {}).get("benchmark", "")).lower()
    if benchmark == "hendrycks_math":
        # Do not pass generic "Problem:" stop strings to generate() for
        # Hendrycks simple prompts, because some models treat it as already
        # satisfied from the prompt context and terminate immediately.
        # For Hendrycks, we rely on post-hoc scoring truncation.
        return kwargs

    if stop_strings:
        kwargs["stop_strings"] = list(stop_strings)
        kwargs["tokenizer"] = tokenizer
    return kwargs
