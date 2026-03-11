"""Shared REINFORCE utilities: trajectory sampling, reward, prompt loading, bias export."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.dirname(__file__))
from reward import compute_reward


class BiasLogitsProcessor(LogitsProcessor):
    """Adds a fixed bias vector to logits during HF generation (training time)."""

    def __init__(self, bias: torch.Tensor):
        self.bias = bias

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return scores + self.bias.to(scores.device)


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
) -> list[TrajectoryResult]:
    """Sample N trajectories from the biased policy for a single prompt.

    Returns per-token log-probs and logits needed for the REINFORCE gradient.
    """
    results = []
    device = prompt_ids.device
    vocab_size = bias.shape[0]

    for _ in range(num_trajectories):
        generated_ids = []
        token_log_probs = []
        step_logits = []
        current_ids = prompt_ids.clone()

        for _t in range(max_gen_tokens):
            with torch.no_grad():
                outputs = model(current_ids)
                raw_logits = outputs.logits[0, -1, :vocab_size].float()

            biased_logits = raw_logits + bias.to(raw_logits.device)

            if temperature > 0 and temperature != 1.0:
                biased_logits = biased_logits / temperature

            probs = F.softmax(biased_logits, dim=-1)
            log_probs_all = F.log_softmax(biased_logits, dim=-1)

            if top_k > 0:
                top_vals, top_idx = torch.topk(probs, top_k)
                mask = torch.zeros_like(probs)
                mask.scatter_(0, top_idx, top_vals)
                probs = mask / mask.sum()

            token = torch.multinomial(probs, 1)
            token_id = token.item()

            generated_ids.append(token_id)
            token_log_probs.append(log_probs_all[token_id].item())
            step_logits.append(biased_logits.detach().cpu())

            if token_id == tokenizer.eos_token_id:
                break

            current_ids = torch.cat([current_ids, token.unsqueeze(0)], dim=1)

        gen_tensor = torch.tensor(generated_ids, device="cpu")
        gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        num_tokens = len(generated_ids)

        from reward import compute_correctness
        corr = compute_correctness(gen_text, gold_solution)
        rew = compute_reward(gen_text, gold_solution, reward_mode, max_length_for_reward, num_tokens)

        results.append(TrajectoryResult(
            token_ids=gen_tensor,
            log_probs=torch.tensor(token_log_probs),
            full_logits=step_logits,
            text=gen_text,
            num_tokens=num_tokens,
            reward=rew,
            correctness=corr,
        ))

    return results


def export_bias_vector(bias: torch.Tensor, path: str) -> None:
    """Save bias vector in canonical token order as numpy."""
    np.save(path, bias.detach().cpu().numpy())
