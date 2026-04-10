"""Utilities for robust model loading across torch versions."""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForCausalLM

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


def load_causal_lm(model_name: str, trust_remote_code: bool = True, **kwargs):
    """Load AutoModelForCausalLM with safe defaults for older torch.

    For torch<2.6, force safetensors loading to avoid restricted torch.load paths.
    """
    local_kwargs = dict(kwargs)
    force_safetensors = _torch_lt_2_6() and ("use_safetensors" not in local_kwargs)
    if force_safetensors:
        local_kwargs["use_safetensors"] = True
        log.info("torch<2.6 detected; forcing use_safetensors=True for model loading.")
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            **local_kwargs,
        )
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
