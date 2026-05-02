"""Backend-agnostic inference adapters (vLLM primary, HF fallback)."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import torch

log = logging.getLogger(__name__)


@dataclass
class VllmConfig:
    base_url: str
    served_model_name: str
    api_key: str = ""
    timeout_sec: float = 120.0


@dataclass
class GenerationResult:
    text: str
    completion_tokens: int | None = None


class VllmGenerationClient:
    """Minimal OpenAI-compatible /v1/completions client for vLLM servers."""

    def __init__(self, cfg: VllmConfig) -> None:
        self.cfg = cfg
        self.endpoint = cfg.base_url.rstrip("/") + "/completions"

    def generate_texts(
        self,
        *,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float | None = None,
        stop: list[str] | None = None,
    ) -> list[str]:
        results = self.generate_results(
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        return [r.text for r in results]

    def generate_results(
        self,
        *,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float | None = None,
        stop: list[str] | None = None,
    ) -> list[GenerationResult]:
        payload: dict[str, Any] = {
            "model": self.cfg.served_model_name,
            "prompt": prompts,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        }
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if stop:
            payload["stop"] = [str(x) for x in stop if str(x)]

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key or 'EMPTY'}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"vLLM request failed for {self.endpoint}: {exc}") from exc
        obj = json.loads(raw)
        choices = list(obj.get("choices", []))
        if not choices:
            raise RuntimeError(f"vLLM response missing choices: {obj}")
        usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
        completion_tokens_total = usage.get("completion_tokens")
        completion_tokens_per_choice: int | None = None
        if isinstance(completion_tokens_total, int) and choices:
            completion_tokens_per_choice = int(completion_tokens_total) // max(len(choices), 1)

        by_index: dict[int, GenerationResult] = {}
        for ch in choices:
            idx = int(ch.get("index", len(by_index)))
            by_index[idx] = GenerationResult(
                text=str(ch.get("text", "")),
                completion_tokens=completion_tokens_per_choice,
            )
        return [by_index.get(i, GenerationResult(text="")) for i in range(len(prompts))]


def _extract_stop_strings(extra_generate_kwargs: dict[str, Any]) -> list[str]:
    stop_strings = extra_generate_kwargs.get("stop_strings", [])
    if not isinstance(stop_strings, list):
        return []
    return [str(x) for x in stop_strings if str(x)]


def _generation_config_value(generation_config, key: str, default):
    if generation_config is None:
        return default
    return getattr(generation_config, key, default)


def vllm_generate_from_input_ids(
    *,
    vllm_client: VllmGenerationClient,
    tokenizer,
    input_ids: torch.Tensor,
    generation_config,
    pad_token_id: int | None,
    attention_mask: torch.Tensor | None = None,
    **extra_generate_kwargs,
) -> torch.Tensor:
    """Generate via vLLM and return HF-shaped output token tensor."""
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids, got shape={tuple(input_ids.shape)}")

    prompt_texts: list[str] = []
    prompt_rows: list[torch.Tensor] = []
    for i in range(int(input_ids.shape[0])):
        row = input_ids[i]
        if attention_mask is not None:
            mask = attention_mask[i].bool()
            row = row[mask]
        prompt_rows.append(row.detach().cpu())
        prompt_texts.append(tokenizer.decode(row.tolist(), skip_special_tokens=False))

    max_new_tokens = int(_generation_config_value(generation_config, "max_new_tokens", 128))
    temperature = float(_generation_config_value(generation_config, "temperature", 1.0))
    top_p = _generation_config_value(generation_config, "top_p", None)
    stop = _extract_stop_strings(extra_generate_kwargs)

    gen_texts = vllm_client.generate_texts(
        prompts=prompt_texts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        stop=stop,
    )

    rows: list[torch.Tensor] = []
    for prompt_row, gen_text in zip(prompt_rows, gen_texts):
        gen_ids = tokenizer.encode(str(gen_text), add_special_tokens=False)
        gen_tensor = torch.tensor(gen_ids, dtype=prompt_row.dtype)
        rows.append(torch.cat([prompt_row, gen_tensor], dim=0))

    target_pad = (
        int(pad_token_id)
        if pad_token_id is not None
        else int(getattr(tokenizer, "pad_token_id", 0) or 0)
    )
    max_len = max((int(x.shape[0]) for x in rows), default=0)
    out = torch.full((len(rows), max_len), target_pad, dtype=input_ids.dtype, device=input_ids.device)
    for i, row in enumerate(rows):
        out[i, : int(row.shape[0])] = row.to(input_ids.device)
    return out
