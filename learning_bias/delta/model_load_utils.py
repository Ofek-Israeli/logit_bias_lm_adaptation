"""Utilities for robust model loading across backends and torch versions."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer

from inference_backend import VllmConfig, VllmGenerationClient, vllm_generate_from_input_ids

log = logging.getLogger(__name__)


def _torch_lt_2_6() -> bool:
    raw = str(torch.__version__).split("+", 1)[0]
    parts = raw.split(".")
    nums: list[int] = []
    for p in parts[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 2:
        nums.append(0)
    major, minor = nums[0], nums[1]
    return (major, minor) < (2, 6)


class CausalLMBackendProxy:
    """Model-like proxy that can use vLLM for generation and HF for fallback."""

    def __init__(self, hf_model, tokenizer, vllm_client: VllmGenerationClient | None) -> None:
        self._hf_model = hf_model
        self._tokenizer = tokenizer
        self._vllm_client = vllm_client

    def generate(self, *args, **kwargs):
        # Some paths rely on HF logits processors or stopping criteria objects.
        # Keep those on HF for correctness parity.
        logits_processor = kwargs.get("logits_processor")
        stopping_criteria = kwargs.get("stopping_criteria")
        if self._vllm_client is None or logits_processor is not None or stopping_criteria is not None:
            return self._hf_model.generate(*args, **kwargs)

        # Normalized signature used by this repo:
        #   model.generate(input_ids=..., attention_mask=..., generation_config=..., ...)
        if args:
            input_ids = args[0]
            kwargs = dict(kwargs)
            kwargs["input_ids"] = input_ids
        input_ids = kwargs.pop("input_ids")
        attention_mask = kwargs.pop("attention_mask", None)
        generation_config = kwargs.pop("generation_config", None)
        pad_token_id = kwargs.pop("pad_token_id", None)
        return vllm_generate_from_input_ids(
            vllm_client=self._vllm_client,
            tokenizer=self._tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            pad_token_id=pad_token_id,
            **kwargs,
        )

    def __call__(self, *args, **kwargs):
        return self._hf_model(*args, **kwargs)

    def forward_logits_batch(self, *, input_ids, attention_mask=None):
        with torch.no_grad():
            out = self._hf_model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits

    def __getattr__(self, name: str):
        return getattr(self._hf_model, name)


def _resolve_model_backend(explicit_backend: str | None = None) -> str:
    if explicit_backend:
        return str(explicit_backend).strip().lower()
    env_backend = os.environ.get("LB_MODEL_BACKEND", "").strip().lower()
    if env_backend:
        return env_backend
    try:
        from config_loader import get_model_backend, load_config

        return get_model_backend(load_config())
    except Exception:
        return "transformers"


def _build_vllm_client(*, model_name: str, timeout_sec: float = 120.0) -> VllmGenerationClient | None:
    base_url = os.environ.get("LB_VLLM_BASE_URL", "").strip()
    served_name = os.environ.get("LB_VLLM_SERVED_MODEL_NAME", "").strip() or model_name
    api_key = os.environ.get("LB_VLLM_API_KEY", "").strip()
    if not base_url:
        try:
            from config_loader import get_str, load_config

            cfg = load_config()
            base_url = get_str(cfg, "VLLM_BASE_URL", "").strip()
            served_name = get_str(cfg, "VLLM_SERVED_MODEL_NAME", served_name).strip() or served_name
            api_key = get_str(cfg, "VLLM_API_KEY", api_key).strip()
        except Exception:
            return None
    if not base_url:
        return None
    return VllmGenerationClient(
        VllmConfig(
            base_url=base_url,
            served_model_name=served_name,
            api_key=api_key,
            timeout_sec=float(timeout_sec),
        )
    )


def load_openai_compatible_client(
    model_name: str,
    *,
    timeout_sec: float = 120.0,
) -> VllmGenerationClient:
    """Build an OpenAI-compatible client from env/config with model fallback."""
    client = _build_vllm_client(model_name=model_name, timeout_sec=timeout_sec)
    if client is None:
        raise ValueError(
            "OpenAI-compatible backend requires VLLM_BASE_URL (or LB_VLLM_BASE_URL)."
        )
    return client


def load_causal_lm(model_name: str, trust_remote_code: bool = True, **kwargs):
    """Load AutoModelForCausalLM with safe defaults for older torch.

    For torch<2.6, force safetensors loading to avoid restricted torch.load paths.
    """
    local_kwargs: dict[str, Any] = dict(kwargs)
    backend = _resolve_model_backend(str(local_kwargs.pop("backend", "")).strip() or None)
    if backend == "openai_api":
        raise RuntimeError(
            "MODEL_BACKEND='openai_api' is API-only and does not load local HF weights. "
            "Use load_openai_compatible_client() in API-backed code paths."
        )
    tokenizer = local_kwargs.pop("tokenizer", None)
    force_safetensors = _torch_lt_2_6() and ("use_safetensors" not in local_kwargs)
    if force_safetensors:
        local_kwargs["use_safetensors"] = True
        log.info("torch<2.6 detected; forcing use_safetensors=True for model loading.")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            **local_kwargs,
        )
        if backend != "vllm":
            return model
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        vllm_client = _build_vllm_client(model_name=model_name)
        if vllm_client is None:
            log.warning(
                "MODEL_BACKEND=vllm selected but no vLLM endpoint configured; using HF generation fallback."
            )
        else:
            log.info("Using vLLM primary generation backend at %s", vllm_client.cfg.base_url)
        return CausalLMBackendProxy(model, tokenizer, vllm_client)
    except Exception as exc:
        if local_kwargs.get("use_safetensors"):
            msg = str(exc).lower()
            if (
                "safetensors" in msg
                or "model.safetensors" in msg
                or "does not appear to have a file named" in msg
            ):
                raise RuntimeError(
                    "Model loading requires safetensors in this environment (torch<2.6). "
                    f"Model '{model_name}' appears not to provide safetensors. "
                    "Use a safetensors-capable model or upgrade torch to >=2.6."
                ) from exc
        raise
