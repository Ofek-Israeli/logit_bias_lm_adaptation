from __future__ import annotations

from typing import Any


def build_hendrycks_generate_kwargs(
    *,
    tokenizer,
    problem: dict | None,
    input_ids,
    stop_strings: list[str],
) -> dict[str, Any]:
    # The default stop strings defined by get_stop_strings_for_prompt are always
    # forwarded to model.generate(), including the hendrycks_math "Problem:"
    # boundary, so generation halts consistently across every target.
    _ = (problem, input_ids)
    kwargs: dict[str, Any] = {}
    if stop_strings:
        kwargs["stop_strings"] = list(stop_strings)
        kwargs["tokenizer"] = tokenizer
    return kwargs
