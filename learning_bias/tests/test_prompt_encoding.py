from __future__ import annotations

import json
import logging
import sys
import types
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))

import ips_matrix  # noqa: E402
from confirmatory_row_utils import (  # noqa: E402
    input_jsonl_has_exact_token_ids,
    input_jsonl_has_prompt_num_tokens,
)
from ips_matrix import RowMassWorkItem, _prepare_log_probs_raw_logits  # noqa: E402
from prompt_encoding import (  # noqa: E402
    PROMPT_ADD_SPECIAL_TOKENS,
    chat_template_eos_token_ids,
    chat_template_stop_strings,
    encode_prompt_ids,
    format_prompt,
    special_tokens_for,
)

TEST_VOCAB_SIZE = 5


class _RecordingTokenizer:
    """Records the add_special_tokens value it is called with."""

    pad_token_id = 0

    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, text, add_special_tokens=None, return_attention_mask=False, padding=False):
        assert isinstance(text, str)
        self.calls.append(add_special_tokens)
        return {"input_ids": [1, 2, 3]}


class _BosTokenizer:
    """Emulates a tokenizer that prepends a BOS (id 99) when asked to."""

    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True, return_attention_mask=False, padding=False):
        assert isinstance(text, str)
        base = [len(w) for w in text.split()]
        return {"input_ids": ([99] + base) if add_special_tokens else base}


class _FixedTokenizer:
    """Returns a fixed number of prompt tokens (BOS + filler) for any string."""

    pad_token_id = 0

    def __init__(self, n_prompt_tokens: int = 2) -> None:
        self._n = n_prompt_tokens

    def __call__(self, text, add_special_tokens=True, return_attention_mask=False, padding=False):
        assert isinstance(text, str)
        return {"input_ids": [99] + [7] * (self._n - 1)}


class _FixedModel:
    """Returns zero logits shaped to the padded batch (no forward_logits_batch)."""

    def __call__(self, input_ids=None, attention_mask=None):
        b, length = input_ids.shape
        return types.SimpleNamespace(logits=torch.zeros(b, length, TEST_VOCAB_SIZE, dtype=torch.float32))


def test_encode_prompt_ids_requests_special_tokens() -> None:
    tok = _RecordingTokenizer()
    ids = encode_prompt_ids(tok, "hello world")
    assert ids == [1, 2, 3]
    # The whole point of the fix: scoring must add special tokens (BOS) like
    # generation does, so pi_0 conditions on the same prefix.
    assert PROMPT_ADD_SPECIAL_TOKENS is True
    assert tok.calls == [True]


def test_encode_prompt_ids_includes_bos_when_tokenizer_adds_it() -> None:
    ids = encode_prompt_ids(_BosTokenizer(), "ab cde")
    assert ids == [99, 2, 3]


def test_scoring_prompt_prefix_matches_helper() -> None:
    # Parity: the prefix length used inside the scoring forward pass equals what
    # the shared helper produces for the same prompt.
    tok = _FixedTokenizer(n_prompt_tokens=3)
    expected_ids = encode_prompt_ids(tok, "whatever")
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=len(expected_ids),
    )
    logits, prompt_lens = _prepare_log_probs_raw_logits(
        items=[item], tokenizer=tok, model=_FixedModel(), pad_token_id=0, device="cpu", apply_chat_template=False
    )
    assert prompt_lens == [len(expected_ids)]
    assert logits.shape == (1, len(expected_ids) + 2, TEST_VOCAB_SIZE)


def test_prompt_length_mismatch_raises() -> None:
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=3,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=5,  # disagrees with the tokenizer's 2 tokens
    )
    with pytest.raises(ValueError, match="Prompt tokenization drift"):
        _prepare_log_probs_raw_logits(
            items=[item], tokenizer=tok, model=_FixedModel(), pad_token_id=0, device="cpu", apply_chat_template=False
        )


def test_prompt_length_match_does_not_raise() -> None:
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
    )
    _, prompt_lens = _prepare_log_probs_raw_logits(
        items=[item], tokenizer=tok, model=_FixedModel(), pad_token_id=0, device="cpu", apply_chat_template=False
    )
    assert prompt_lens == [2]


def test_absent_prompt_length_warns_and_proceeds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ips_matrix, "_WARNED_MISSING_PROMPT_LEN", False)
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=None,  # legacy dataset
    )
    with caplog.at_level(logging.WARNING, logger="ips_matrix"):
        _, prompt_lens = _prepare_log_probs_raw_logits(
            items=[item], tokenizer=tok, model=_FixedModel(), pad_token_id=0, device="cpu", apply_chat_template=False
        )
    assert prompt_lens == [2]
    assert any("prompt_num_tokens" in rec.message for rec in caplog.records)


def test_input_jsonl_has_prompt_num_tokens(tmp_path: Path) -> None:
    new = tmp_path / "new.jsonl"
    new.write_text(json.dumps({"prompt_text": "x", "prompt_num_tokens": 12}) + "\n", encoding="utf-8")
    assert input_jsonl_has_prompt_num_tokens(new) is True

    legacy = tmp_path / "old.jsonl"
    legacy.write_text(json.dumps({"prompt_text": "x"}) + "\n", encoding="utf-8")
    assert input_jsonl_has_prompt_num_tokens(legacy) is False

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    assert input_jsonl_has_prompt_num_tokens(empty) is False


# --- Chat-template formatting (APPLY_CHAT_TEMPLATE) --------------------------


class _ChatTokenizer:
    """Fake chat tokenizer: renders a template and records add_special_tokens.

    ``apply_chat_template`` emulates a real template by prepending a BOS/role
    header and appending the generation prompt; ``__call__`` prepends id 99 only
    when ``add_special_tokens`` is True, so a doubled BOS is observable in tests.
    """

    pad_token_id = 0
    eos_token_id = 2
    chat_template = "{{ messages }}"

    def __init__(self) -> None:
        self.calls: list = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        assert add_generation_prompt is True
        assert [m["role"] for m in messages] == ["user"]
        return f"<s>[USER]{messages[0]['content']}[/USER][ASSISTANT]"

    def __call__(self, text, add_special_tokens=True, return_attention_mask=False, padding=False):
        assert isinstance(text, str)
        self.calls.append(add_special_tokens)
        base = [len(w) for w in text.split()]
        return {"input_ids": ([99] + base) if add_special_tokens else base}


class _DecodingTokenizer:
    """Decodes known turn-end ids back to their marker strings."""

    eos_token_id = 2
    _TABLE = {2: "</s>", 128001: "<|end_of_text|>", 128009: "<|eot_id|>"}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._TABLE.get(int(i), "?") for i in ids)


def _gen_cfg_model(eos):
    return types.SimpleNamespace(generation_config=types.SimpleNamespace(eos_token_id=eos))


def test_special_tokens_for_matches_template_flag() -> None:
    # Plain prompts let the tokenizer add BOS; a rendered template already has it.
    assert special_tokens_for(False) is True
    assert special_tokens_for(True) is False


def test_format_prompt_passthrough_when_disabled() -> None:
    assert format_prompt(_ChatTokenizer(), "hi there", apply_chat_template=False) == "hi there"


def test_format_prompt_wraps_user_turn_with_generation_prompt() -> None:
    out = format_prompt(_ChatTokenizer(), "hi there", apply_chat_template=True)
    assert out == "<s>[USER]hi there[/USER][ASSISTANT]"


def test_format_prompt_missing_template_raises() -> None:
    # _RecordingTokenizer has no chat_template attribute.
    with pytest.raises(ValueError, match="no chat_template"):
        format_prompt(_RecordingTokenizer(), "hi", apply_chat_template=True)


def test_encode_prompt_ids_chat_template_skips_special_tokens() -> None:
    tok = _ChatTokenizer()
    ids = encode_prompt_ids(tok, "ab cde", apply_chat_template=True)
    # The rendered template already carries BOS/headers, so raw tokenization must
    # not re-add them (no leading id 99) -> add_special_tokens=False.
    assert tok.calls == [False]
    assert 99 not in ids


def test_encode_prompt_ids_plain_adds_special_tokens() -> None:
    tok = _ChatTokenizer()
    ids = encode_prompt_ids(tok, "ab cde", apply_chat_template=False)
    assert tok.calls == [True]
    assert ids[0] == 99


def test_apply_chat_template_mismatch_raises() -> None:
    # A row generated under the template but scored without it (or vice versa)
    # changes the sampled prefix, so scoring must fail loudly.
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=7,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
        apply_chat_template=True,
    )
    with pytest.raises(ValueError, match="apply_chat_template mismatch"):
        _prepare_log_probs_raw_logits(
            items=[item],
            tokenizer=tok,
            model=_FixedModel(),
            pad_token_id=0,
            device="cpu",
            apply_chat_template=False,
        )


def test_apply_chat_template_match_does_not_raise() -> None:
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
        apply_chat_template=False,
    )
    _, prompt_lens = _prepare_log_probs_raw_logits(
        items=[item],
        tokenizer=tok,
        model=_FixedModel(),
        pad_token_id=0,
        device="cpu",
        apply_chat_template=False,
    )
    assert prompt_lens == [2]


def test_absent_apply_chat_template_warns_and_proceeds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ips_matrix, "_WARNED_MISSING_APPLY_CHAT_TEMPLATE", False)
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
        apply_chat_template=None,  # legacy dataset predates the flag
    )
    with caplog.at_level(logging.WARNING, logger="ips_matrix"):
        _, prompt_lens = _prepare_log_probs_raw_logits(
            items=[item],
            tokenizer=tok,
            model=_FixedModel(),
            pad_token_id=0,
            device="cpu",
            apply_chat_template=False,
        )
    assert prompt_lens == [2]
    assert any("apply_chat_template" in rec.message for rec in caplog.records)


def test_chat_eos_ids_from_model_generation_config_dedups() -> None:
    ids = chat_template_eos_token_ids(_DecodingTokenizer(), _gen_cfg_model([128001, 128009, 128009]))
    assert ids == [128001, 128009]


def test_chat_eos_ids_scalar_and_fallback() -> None:
    assert chat_template_eos_token_ids(_DecodingTokenizer(), _gen_cfg_model(128009)) == [128009]
    # No model -> fall back to tokenizer.eos_token_id.
    assert chat_template_eos_token_ids(_DecodingTokenizer(), None) == [2]


def test_chat_eos_ids_none_safe() -> None:
    class _NoEos:
        eos_token_id = None

    assert chat_template_eos_token_ids(_NoEos(), None) == []


def test_chat_stop_strings_decode_markers() -> None:
    stops = chat_template_stop_strings(_DecodingTokenizer(), _gen_cfg_model([128009, 128001]))
    assert stops == ["<|eot_id|>", "<|end_of_text|>"]


# --- Exact-token provenance guard (vLLM re-encoding) ------------------------


def test_exact_token_ids_false_raises() -> None:
    # A vLLM rollout re-encodes completions from text, so its ids are not the
    # tokens actually sampled; pi_0 cannot be estimated for them -> hard reject.
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=4,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
        exact_token_ids=False,
    )
    with pytest.raises(ValueError, match="exact_token_ids=False"):
        _prepare_log_probs_raw_logits(
            items=[item],
            tokenizer=tok,
            model=_FixedModel(),
            pad_token_id=0,
            device="cpu",
            apply_chat_template=False,
        )


def test_exact_token_ids_true_does_not_raise() -> None:
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
        exact_token_ids=True,
    )
    _, prompt_lens = _prepare_log_probs_raw_logits(
        items=[item],
        tokenizer=tok,
        model=_FixedModel(),
        pad_token_id=0,
        device="cpu",
        apply_chat_template=False,
    )
    assert prompt_lens == [2]


def test_absent_exact_token_ids_warns_and_proceeds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(ips_matrix, "_WARNED_MISSING_EXACT_TOKEN_IDS", False)
    tok = _FixedTokenizer(n_prompt_tokens=2)
    item = RowMassWorkItem(
        compact_row_index=0,
        prompt_text="whatever",
        gen_ids=[1, 2],
        sampled_positions=[0, 1],
        prompt_num_tokens=2,
        exact_token_ids=None,  # legacy dataset predates the flag
    )
    with caplog.at_level(logging.WARNING, logger="ips_matrix"):
        _, prompt_lens = _prepare_log_probs_raw_logits(
            items=[item],
            tokenizer=tok,
            model=_FixedModel(),
            pad_token_id=0,
            device="cpu",
            apply_chat_template=False,
        )
    assert prompt_lens == [2]
    assert any("exact_token_ids" in rec.message for rec in caplog.records)


def test_input_jsonl_has_exact_token_ids(tmp_path: Path) -> None:
    new = tmp_path / "new.jsonl"
    new.write_text(
        json.dumps({"prompt_text": "x", "exact_token_ids": True}) + "\n", encoding="utf-8"
    )
    assert input_jsonl_has_exact_token_ids(new) is True

    legacy = tmp_path / "old.jsonl"
    legacy.write_text(json.dumps({"prompt_text": "x"}) + "\n", encoding="utf-8")
    assert input_jsonl_has_exact_token_ids(legacy) is False
