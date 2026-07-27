"""Single source of truth for prompt -> token id encoding.

Rollout generation (``confirmatory_dataset``) and the propensity / log-prob
scoring passes (``ips_matrix``, ``logprob_shift``) MUST tokenize prompts
identically. Otherwise the sampled tokens and their estimated base-policy
probabilities are conditioned on different prefixes -- for example a leading BOS
token that HuggingFace ``generate()`` prepends at generation time but that a
re-tokenization with ``add_special_tokens=False`` silently drops at scoring
time. That mismatch distorts every ``1 / pi_0`` weight in the IPS matrix ``M``
and therefore the learned logit bias ``delta``.

All learning_bias prompts (see ``minerva_prompt.build_prompt``) are plain text
with no pre-baked special tokens. In the default mode we let the tokenizer add
its own special tokens, matching HF ``generate()`` (whose input pipeline defaults
to ``add_special_tokens=True``).

When ``apply_chat_template`` is enabled, the plain prompt is instead wrapped as a
single user turn and rendered through ``tokenizer.apply_chat_template`` (with
``add_generation_prompt=True``). The rendered string already contains the
model's special tokens (BOS and role headers), so it is then tokenized with
``add_special_tokens=False`` to avoid a doubled BOS. Either way, routing every
prompt through :func:`encode_prompt_ids` (or :func:`format_prompt` +
:func:`special_tokens_for` for batched call sites) keeps generation and scoring
byte-identical, provided the same ``apply_chat_template`` flag is used on both.

This module deliberately has no intra-package imports so it can be imported from
any delta script without risking an import cycle.
"""

from __future__ import annotations

from typing import Any

# Whether plain-prompt tokenization adds tokenizer special tokens (e.g. BOS).
# Kept as a module constant so downstream targets can record it in run metadata
# and assert on it, rather than hard-coding the literal in several places.
PROMPT_ADD_SPECIAL_TOKENS = True


def format_prompt(tokenizer: Any, prompt_text: str, *, apply_chat_template: bool = False) -> str:
    """Return the prompt string to tokenize.

    Default mode returns ``prompt_text`` unchanged. When ``apply_chat_template``
    is set, wrap the prompt as a single user turn and render the tokenizer's
    native chat template with a trailing generation prompt.
    """
    if not apply_chat_template:
        return prompt_text
    chat_template = getattr(tokenizer, "chat_template", None)
    if not chat_template:
        raise ValueError(
            "APPLY_CHAT_TEMPLATE is enabled but the tokenizer defines no chat_template "
            f"({type(tokenizer).__name__}). Use a chat/instruct model or disable "
            "APPLY_CHAT_TEMPLATE."
        )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def special_tokens_for(apply_chat_template: bool) -> bool:
    """Return the ``add_special_tokens`` value that matches ``apply_chat_template``.

    A rendered chat template already carries BOS/role headers, so raw
    tokenization must not add special tokens again (which would double the BOS).
    Plain prompts keep the default behavior and let the tokenizer add them.
    """
    return PROMPT_ADD_SPECIAL_TOKENS and not apply_chat_template


def encode_prompt_ids(tokenizer: Any, prompt_text: str, *, apply_chat_template: bool = False) -> list[int]:
    """Return the token ids for a single prompt string.

    Formats the prompt (optionally via the chat template) and tokenizes with the
    matching ``add_special_tokens`` so that generation and scoring condition on
    the same prefix. The result is a plain ``list[int]``; callers that need a
    tensor should wrap it themselves.
    """
    text = format_prompt(tokenizer, prompt_text, apply_chat_template=apply_chat_template)
    encoded = tokenizer(
        text,
        add_special_tokens=special_tokens_for(apply_chat_template),
        return_attention_mask=False,
        padding=False,
    )
    return [int(x) for x in encoded["input_ids"]]


def chat_template_eos_token_ids(tokenizer: Any, model: Any = None) -> list[int]:
    """Return the EOS token id(s) that terminate an assistant turn.

    Under a chat template the model ends its turn with a turn-end token (e.g.
    ``<|eot_id|>`` for Llama-3, ``<|im_end|>`` for Qwen, ``<end_of_turn>`` for
    Gemma). These are usually captured in ``model.generation_config.eos_token_id``
    (often several ids); fall back to ``tokenizer.eos_token_id`` otherwise. Freshly
    constructed GenerationConfigs drop this, so generation would run to
    ``max_new_tokens`` unless callers set it explicitly.
    """
    ids: Any = None
    gen_cfg = getattr(model, "generation_config", None) if model is not None else None
    if gen_cfg is not None:
        ids = getattr(gen_cfg, "eos_token_id", None)
    if ids is None:
        ids = getattr(tokenizer, "eos_token_id", None)
    if ids is None:
        return []
    if isinstance(ids, int):
        return [int(ids)]
    seen: set[int] = set()
    out: list[int] = []
    for x in ids:
        xi = int(x)
        if xi not in seen:
            seen.add(xi)
            out.append(xi)
    return out


def chat_template_stop_strings(tokenizer: Any, model: Any = None) -> list[str]:
    """Return decoded turn-end marker strings for ``stop_strings``.

    Complements :func:`chat_template_eos_token_ids`: even when the eos id halts
    generation at the token level, adding the decoded marker (e.g. ``<|eot_id|>``)
    to the harness stop strings keeps a redundant, text-level stop so a turn ends
    cleanly regardless of which mechanism fires first.
    """
    out: list[str] = []
    for tid in chat_template_eos_token_ids(tokenizer, model):
        try:
            decoded = tokenizer.decode([int(tid)], skip_special_tokens=False)
        except Exception:  # noqa: BLE001 - best-effort marker text only
            continue
        if decoded and decoded.strip() and decoded not in out:
            out.append(decoded)
    return out
