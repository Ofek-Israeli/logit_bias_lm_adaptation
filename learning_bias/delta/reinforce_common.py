"""Shared REINFORCE utilities: trajectory sampling, reward, prompt loading, bias export."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.dirname(__file__))
from minerva_prompt import STOP_STRING, build_prompt, get_stop_strings_for_prompt
from hendrycks_stop import build_hendrycks_generate_kwargs
from reward import compute_correctness, compute_reward


class BiasLogitsProcessor(LogitsProcessor):
    """Adds a fixed bias vector to logits during HF generation (training time)."""

    def __init__(self, bias: torch.Tensor):
        self.bias = bias

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bias = self.bias.to(scores.device)
        if bias.shape[-1] < scores.shape[-1]:
            pad = scores.new_zeros(scores.shape[-1] - bias.shape[-1])
            bias = torch.cat([bias, pad])
        return scores + bias


def _forward_logits(model, *, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    if hasattr(model, "forward_logits_batch"):
        return model.forward_logits_batch(input_ids=input_ids, attention_mask=attention_mask)
    with torch.no_grad():
        return model(input_ids=input_ids, attention_mask=attention_mask).logits


@dataclass
class TrajectoryResult:
    token_ids: torch.Tensor      # [T]
    log_probs: torch.Tensor      # [T] per-token log probs under the biased policy
    full_logits: list[torch.Tensor]  # list of [V] tensors per step (for gradient)
    text: str
    num_tokens: int
    reward: float
    correctness: float


def sample_trajectories(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    bias: torch.Tensor,
    num_trajectories: int,
    max_gen_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    gold_solution: str = "",
    reward_mode: str = "correctness",
    max_length_for_reward: int = 256,
    lambda_correctness: float = 1.0,
    lambda_length: float = 1.0,
    stop_strings: list[str] | None = None,
    problem: dict | None = None,
) -> list[TrajectoryResult]:
    """Sample N trajectories from the biased policy for a single prompt.

    Uses a generate-then-score pattern: batched model.generate() with KV
    caching for fast sampling, then per-trajectory forward passes to
    extract logits for the REINFORCE gradient.
    """
    results = []
    device = prompt_ids.device
    vocab_size = bias.shape[0]
    prompt_len = prompt_ids.shape[1]
    bias_device = bias.to(device)

    gen_kwargs: dict = dict(
        max_new_tokens=max_gen_tokens,
        do_sample=True,
        temperature=temperature,
    )
    if top_k > 0:
        gen_kwargs["top_k"] = top_k
    if top_p < 1.0:
        gen_kwargs["top_p"] = top_p
    gen_config = GenerationConfig(**gen_kwargs)

    bias_proc = BiasLogitsProcessor(bias)
    if stop_strings is None:
        if isinstance(problem, dict) and isinstance(problem.get("problem"), str):
            prompt_text = build_prompt(str(problem["problem"]), problem)
            stop_strings = get_stop_strings_for_prompt(prompt_text, problem)
        else:
            stop_strings = [STOP_STRING]

    # Phase 1: Batched generation -- all N trajectories in one call
    expanded_ids = prompt_ids.expand(num_trajectories, -1)
    expanded_mask = torch.ones_like(expanded_ids)
    with torch.no_grad():
        extra_generate_kwargs = build_hendrycks_generate_kwargs(
            tokenizer=tokenizer,
            problem=problem,
            input_ids=expanded_ids,
            stop_strings=stop_strings,
        )
        all_outputs = model.generate(
            expanded_ids,
            attention_mask=expanded_mask,
            generation_config=gen_config,
            logits_processor=[bias_proc],
            pad_token_id=tokenizer.pad_token_id,
            **extra_generate_kwargs,
        )

    # Phase 2: Score each trajectory and collect results
    padded_bias = None

    for i in range(num_trajectories):
        gen_ids = all_outputs[i, prompt_len:]
        gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
        num_tokens = gen_ids.shape[0]

        if num_tokens == 0:
            continue

        score_input = all_outputs[i : i + 1, : prompt_len + num_tokens]
        attn_mask = torch.ones_like(score_input)
        all_logits = _forward_logits(model, input_ids=score_input, attention_mask=attn_mask)[0]

        if padded_bias is None:
            full_logit_dim = all_logits.shape[-1]
            if full_logit_dim > vocab_size:
                padded_bias = torch.cat([bias_device, bias_device.new_zeros(full_logit_dim - vocab_size)])
            else:
                padded_bias = bias_device

        step_logits = []
        token_log_probs = []

        for t in range(num_tokens):
            raw_t = all_logits[prompt_len + t - 1].float()
            biased_t = raw_t + padded_bias
            step_logits.append(biased_t[:vocab_size].detach().cpu())

            log_probs_t = F.log_softmax(biased_t, dim=-1)
            token_log_probs.append(log_probs_t[gen_ids[t]].item())

        gen_text = tokenizer.decode(gen_ids.tolist(), skip_special_tokens=True)

        corr = compute_correctness(gen_text, gold_solution, problem=problem)
        rew = compute_reward(
            gen_text, gold_solution, reward_mode,
            max_length_for_reward, num_tokens,
            lambda_correctness, lambda_length,
            problem=problem,
        )

        results.append(TrajectoryResult(
            token_ids=gen_ids.cpu(),
            log_probs=torch.tensor(token_log_probs),
            full_logits=step_logits,
            text=gen_text,
            num_tokens=num_tokens,
            reward=rew,
            correctness=corr,
        ))

    return results


def center_delta(delta: torch.Tensor) -> torch.Tensor:
    """Subtract mean for hard mean-zero reparameterization."""
    return delta - delta.mean()


def export_bias_vector(bias: torch.Tensor, path: str) -> None:
    """Save bias vector in canonical token order as numpy."""
    np.save(path, bias.detach().cpu().numpy())
