from __future__ import annotations

from typing import Any

import transformers

from minerva_prompt import HENDRYCKS_FINAL_ANSWER_STOP


class HendrycksFinalAnswerLineCriteria(transformers.StoppingCriteria):
    """Stop once a row emits `Final answer: ...` and its trailing newline."""

    def __init__(
        self,
        tokenizer,
        initial_decoder_input_length: int,
        batch_size: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.initial_decoder_input_length = int(initial_decoder_input_length)
        self.done_tracker = [False] * int(batch_size)

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        generated_ids = input_ids[:, self.initial_decoder_input_length :]
        generated_texts = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=False)
        for i, done in enumerate(self.done_tracker):
            if done:
                continue
            text = str(generated_texts[i])
            marker = text.rfind("Final answer:")
            if marker < 0:
                continue
            tail = text[marker:]
            newline_idx = tail.find("\n")
            if newline_idx >= 0:
                self.done_tracker[i] = True
        return all(self.done_tracker)


def build_hendrycks_stopping_criteria(
    *,
    tokenizer,
    problem: dict | None,
    input_ids,
    stop_strings: list[str],
) -> transformers.StoppingCriteriaList | None:
    benchmark = str((problem or {}).get("benchmark", "")).lower()
    if benchmark != "hendrycks_math":
        return None
    if HENDRYCKS_FINAL_ANSWER_STOP not in list(stop_strings):
        return None
    batch_size = int(input_ids.shape[0])
    prompt_len = int(input_ids.shape[1])
    return transformers.StoppingCriteriaList(
        [HendrycksFinalAnswerLineCriteria(tokenizer, prompt_len, batch_size)]
    )


def strip_hendrycks_sentinel_stop_strings(stop_strings: list[str]) -> list[str]:
    return [s for s in stop_strings if s != HENDRYCKS_FINAL_ANSWER_STOP]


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
        # For Hendrycks, we rely on post-hoc scoring truncation and an explicit
        # final-answer stopping criterion in contract mode.
        criteria = build_hendrycks_stopping_criteria(
            tokenizer=tokenizer,
            problem=problem,
            input_ids=input_ids,
            stop_strings=stop_strings,
        )
        if criteria is not None:
            kwargs["stopping_criteria"] = criteria
        return kwargs

    filtered_stop_strings = strip_hendrycks_sentinel_stop_strings(list(stop_strings))
    if filtered_stop_strings:
        kwargs["stop_strings"] = filtered_stop_strings
        kwargs["tokenizer"] = tokenizer
    criteria = build_hendrycks_stopping_criteria(
        tokenizer=tokenizer,
        problem=problem,
        input_ids=input_ids,
        stop_strings=stop_strings,
    )
    if criteria is not None:
        kwargs["stopping_criteria"] = criteria
    return kwargs
