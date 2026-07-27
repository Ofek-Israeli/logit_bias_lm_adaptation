from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))

from inference_backend import vllm_generate_from_input_ids  # noqa: E402


class _RecordingClient:
    """Records how the vLLM client was invoked and returns fixed completions."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate_texts(
        self,
        *,
        prompts=None,
        prompt_token_ids=None,
        max_new_tokens,
        temperature,
        top_p=None,
        stop=None,
    ) -> list[str]:
        self.calls.append(
            {
                "prompts": prompts,
                "prompt_token_ids": prompt_token_ids,
                "max_new_tokens": max_new_tokens,
                "stop": stop,
            }
        )
        n = len(prompts) if prompts is not None else len(prompt_token_ids)
        return ["gen"] * n


class _NoDecodePromptTokenizer:
    """Encodes completion text; fails if the prompt is decoded to text."""

    pad_token_id = 0

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):  # pragma: no cover - guard
        raise AssertionError("prompt must be sent as token ids, not decoded text")


def test_vllm_sends_exact_token_id_prompt() -> None:
    client = _RecordingClient()
    tok = _NoDecodePromptTokenizer()
    input_ids = torch.tensor([[5, 6, 7], [8, 9, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long)
    gen_cfg = types.SimpleNamespace(max_new_tokens=4, temperature=1.0, top_p=None)

    out = vllm_generate_from_input_ids(
        vllm_client=client,
        tokenizer=tok,
        input_ids=input_ids,
        generation_config=gen_cfg,
        pad_token_id=0,
        attention_mask=attention_mask,
        stop_strings=["Problem:"],
    )

    assert len(client.calls) == 1
    call = client.calls[0]
    # The exact prompt ids are sent (padding stripped via the attention mask);
    # the decode->re-tokenize round-trip that could alter the prefix is gone.
    assert call["prompts"] is None
    assert call["prompt_token_ids"] == [[5, 6, 7], [8, 9]]
    assert call["stop"] == ["Problem:"]

    # Output keeps each exact prompt prefix, then the (re-encoded) completion.
    assert out.shape[0] == 2
    assert out[0, :3].tolist() == [5, 6, 7]
    assert out[1, :2].tolist() == [8, 9]
