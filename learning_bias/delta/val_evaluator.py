"""Shared validation evaluator for learning-curve plots.

Generates greedily with a bias vector applied and scores against
gold solutions to produce validation metrics.  Uses batched left-padded
generation for efficiency.
"""

from __future__ import annotations

import logging
import time

import torch
from transformers import GenerationConfig

from hendrycks_stop import build_hendrycks_generate_kwargs
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from prompt_encoding import (
    chat_template_eos_token_ids,
    chat_template_stop_strings,
    format_prompt,
    special_tokens_for,
)
from reinforce_common import BiasLogitsProcessor
from reward import DEFAULT_MATH_SCORER, compute_correctness, compute_reward

log = logging.getLogger(__name__)


def evaluate_validation(
    model,
    tokenizer,
    bias: torch.Tensor,
    val_problems: list[dict],
    max_gen_tokens: int,
    reward_mode: str = "correctness",
    max_length: int = 512,
    lambda_correctness: float = 1.0,
    lambda_length: float = 1.0,
    batch_size: int = 8,
    collect_predictions: bool = False,
    progress_label: str = "",
    progress_log_every_batches: int = 0,
    force_mc_explanation_then_answer: bool = True,
    apply_chat_template: bool = False,
    math_scorer: str = DEFAULT_MATH_SCORER,
) -> dict:
    """Evaluate current bias on validation problems via batched greedy generation.

    Returns dict with keys:
      val_correctness, val_mean_reward, val_mean_gen_length,
      val_num_correct, val_total
    When *collect_predictions* is True, also includes a ``"predictions"``
    key with a list of per-problem dicts.
    """
    device = next(model.parameters()).device
    bias_proc = BiasLogitsProcessor(bias.to(device))

    gen_config = GenerationConfig(
        max_new_tokens=max_gen_tokens,
        do_sample=False,
        temperature=1.0,
    )

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    total = len(val_problems)
    correct = 0
    total_reward = 0.0
    total_gen_length = 0
    predictions: list[dict] = []

    raw_prompts = [
        build_prompt(
            p["problem"],
            p,
            force_mc_explanation_then_answer=force_mc_explanation_then_answer,
        )
        for p in val_problems
    ]
    # Optionally wrap each prompt in the model's chat template. Tokenization below
    # then uses add_special_tokens=special_tokens_for(...) so the rendered
    # template's BOS/headers are not doubled. Stop strings are derived from the
    # raw prompt so their heuristics are unaffected by the template wrapper.
    prompts = [
        format_prompt(tokenizer, rp, apply_chat_template=apply_chat_template)
        for rp in raw_prompts
    ]
    stop_strings = (
        get_stop_strings_for_prompt(raw_prompts[0], val_problems[0]) if raw_prompts else ["Problem:"]
    )
    if apply_chat_template:
        # Chat models end a turn with a special token, not the harness stop
        # strings; halt on the model's eos and the decoded turn-end marker.
        eos_ids = chat_template_eos_token_ids(tokenizer, model)
        if eos_ids:
            gen_config.eos_token_id = eos_ids
        stop_strings = list(stop_strings) + [
            s for s in chat_template_stop_strings(tokenizer, model) if s not in stop_strings
        ]
    num_batches = (total + batch_size - 1) // max(batch_size, 1)
    t_start = time.perf_counter()

    for batch_idx, i in enumerate(range(0, total, batch_size), start=1):
        batch_prompts = prompts[i : i + batch_size]
        batch_problems = val_problems[i : i + batch_size]

        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=special_tokens_for(apply_chat_template),
        ).to(device)

        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=batch_problems[0] if batch_problems else None,
                input_ids=encoded["input_ids"],
                stop_strings=stop_strings,
            )
            outputs = model.generate(
                **encoded,
                generation_config=gen_config,
                logits_processor=[bias_proc],
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )

        prompt_len = encoded["input_ids"].shape[1]
        for j, prob in enumerate(batch_problems):
            gen_ids = outputs[j, prompt_len:]
            gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            num_tokens = gen_ids.shape[0]

            c = compute_correctness(
                gen_text,
                prob["solution"],
                problem=prob,
                math_scorer=math_scorer,
            )
            r = compute_reward(
                gen_text, prob["solution"], reward_mode, max_length,
                num_tokens, lambda_correctness, lambda_length, problem=prob,
                math_scorer=math_scorer,
            )
            correct += int(c)
            total_reward += r
            total_gen_length += num_tokens

            if collect_predictions:
                predictions.append({
                    "index": prob["index"],
                    "generated": gen_text,
                    "correct": bool(c),
                    "reward": r,
                    "num_tokens": int(num_tokens),
                })

        if progress_log_every_batches > 0:
            should_log = (
                batch_idx % progress_log_every_batches == 0
                or batch_idx == num_batches
            )
            if should_log:
                processed = min(i + batch_size, total)
                pct = (100.0 * processed / max(total, 1))
                elapsed = time.perf_counter() - t_start
                label = progress_label or "validation"
                log.info(
                    "%s progress: batch=%d/%d processed=%d/%d (%.1f%%) elapsed=%.1fs",
                    label,
                    batch_idx,
                    num_batches,
                    processed,
                    total,
                    pct,
                    elapsed,
                )

    tokenizer.padding_side = orig_padding_side
    elapsed_s = time.perf_counter() - t_start

    result = {
        "val_correctness": correct / max(total, 1),
        "val_mean_reward": total_reward / max(total, 1),
        "val_mean_gen_length": total_gen_length / max(total, 1),
        "val_num_correct": correct,
        "val_total": total,
        "val_total_gen_tokens": int(total_gen_length),
        "elapsed_s": elapsed_s,
    }
    if collect_predictions:
        result["predictions"] = predictions
    return result
