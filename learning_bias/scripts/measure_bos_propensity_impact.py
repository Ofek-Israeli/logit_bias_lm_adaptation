#!/usr/bin/env python3
r"""Quantify the impact of the BOS/tokenization fix on IPS propensities.

The IPS matrix ``M`` is built from ``1 / pi_0(y_t | prefix_t)`` weights. Before the
fix, rollouts were generated with the tokenizer's default ``add_special_tokens=True``
(a leading BOS for Llama/Gemma/Mistral) but the propensities were scored with
``add_special_tokens=False`` (no BOS). This script recomputes the per-token
aggregated ``log(1 / pi_0)`` vector under BOTH tokenizations for the same rollouts
and reports how much they differ -- the quantity that decides whether existing
matrices for a given model family must be regenerated.

Because only the token-dependent part of a propensity error survives the final
softmax (a uniform shift cancels), the headline number is the spread of the
mean-centered difference ``log(1/pi_0)_BOS - log(1/pi_0)_noBOS`` across visited
tokens. It is reported both in absolute nats and relative to the spread of the
BOS-conditioned vector itself.

Usage
-----
Against real confirmatory rollouts (recommended for the actual decision):

    python measure_bos_propensity_impact.py \
        --model-name meta-llama/Meta-Llama-3.1-8B-Instruct \
        --input-jsonl /path/to/confirmatory/outputs.jsonl \
        --num-rows 128 --num-sampled-positions 64 --device cuda:0

Self-contained demo on an ungated proxy (no dataset needed):

    python measure_bos_propensity_impact.py \
        --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --self-generate --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EPS = 1e-12

_DEMO_PROMPTS = [
    "Problem:\nWhat is 2 + 2?\n\nSolution:",
    "Problem:\nCompute the derivative of x^2.\n\nSolution:",
    "Problem:\nA triangle has legs 3 and 4. Find its hypotenuse.\n\nSolution:",
    "Problem:\nSimplify 6/8 to lowest terms.\n\nSolution:",
]


def _encode(tokenizer, text: str, *, add_special_tokens: bool) -> list[int]:
    enc = tokenizer(
        text,
        add_special_tokens=add_special_tokens,
        return_attention_mask=False,
        padding=False,
    )
    return [int(x) for x in enc["input_ids"]]


def _sample_positions(num_tokens: int, *, cap: int, seed: int, row_index: int) -> list[int]:
    import random

    if num_tokens <= 0:
        return []
    if num_tokens <= cap:
        return list(range(num_tokens))
    rng = random.Random(seed * 1_000_003 + row_index * 97_409)
    return sorted(rng.sample(range(num_tokens), cap))


@torch.no_grad()
def _token_logprobs_for_row(
    *, model, tokenizer, prompt_text: str, gen_ids: list[int], add_special_tokens: bool, device: str
) -> tuple[list[int], torch.Tensor]:
    """Return (prompt_ids, log_probs[L, V]) for prompt+gen under a tokenization."""
    prompt_ids = _encode(tokenizer, prompt_text, add_special_tokens=add_special_tokens)
    seq = prompt_ids + [int(x) for x in gen_ids]
    input_ids = torch.tensor([seq], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids).logits.float()[0]
    log_probs = torch.log_softmax(logits, dim=-1)
    return prompt_ids, log_probs


def _accumulate(
    *, model, tokenizer, rows, add_special_tokens, cap, seed, device, vocab_size
):
    """Aggregate sum of 1/pi_0 per token (like M summed over rows) + clamp count."""
    mass = torch.zeros(vocab_size, dtype=torch.float64)
    visits = torch.zeros(vocab_size, dtype=torch.int64)
    clamped = 0
    used = 0
    for row_index, (prompt_text, gen_ids) in enumerate(rows):
        if not gen_ids:
            continue
        prompt_ids, log_probs = _token_logprobs_for_row(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt_text,
            gen_ids=gen_ids,
            add_special_tokens=add_special_tokens,
            device=device,
        )
        prompt_len = len(prompt_ids)
        for pos0 in _sample_positions(len(gen_ids), cap=cap, seed=seed, row_index=row_index):
            predictor_pos = prompt_len + pos0 - 1
            tok_id = int(gen_ids[pos0])
            token_logp = float(log_probs[predictor_pos, tok_id].item())
            p0 = math.exp(token_logp)
            if p0 < EPS:
                p0 = EPS
                clamped += 1
            mass[tok_id] += 1.0 / p0
            visits[tok_id] += 1
            used += 1
    return mass, visits, clamped, used


def _load_rows_from_jsonl(path: Path, *, num_rows: int) -> list[tuple[str, list[int]]]:
    rows: list[tuple[str, list[int]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompt_text = str(obj.get("prompt_text", ""))
            gen = obj.get("generated_token_ids") or obj.get("output_token_ids")
            if not prompt_text or not isinstance(gen, list) or not gen:
                continue
            rows.append((prompt_text, [int(x) for x in gen]))
            if len(rows) >= num_rows:
                break
    return rows


@torch.no_grad()
def _self_generate_rows(*, model, tokenizer, device: str, max_new_tokens: int) -> list[tuple[str, list[int]]]:
    rows: list[tuple[str, list[int]]] = []
    for prompt_text in _DEMO_PROMPTS:
        prompt_ids = _encode(tokenizer, prompt_text, add_special_tokens=True)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_ids = out[0, input_ids.shape[1]:].tolist()
        rows.append((prompt_text, [int(x) for x in gen_ids]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--input-jsonl", default=None, help="Confirmatory JSONL; omit with --self-generate.")
    ap.add_argument("--self-generate", action="store_true", help="Generate a tiny demo rollout set from the model.")
    ap.add_argument("--num-rows", type=int, default=64)
    ap.add_argument("--num-sampled-positions", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=48, help="Only used with --self-generate.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=args.trust_remote_code, torch_dtype=torch.float32
    ).to(args.device)
    model.eval()
    vocab_size = int(model.get_output_embeddings().weight.shape[0])

    if args.self_generate:
        rows = _self_generate_rows(
            model=model, tokenizer=tokenizer, device=args.device, max_new_tokens=args.max_new_tokens
        )
    else:
        if not args.input_jsonl:
            raise SystemExit("Provide --input-jsonl or --self-generate.")
        rows = _load_rows_from_jsonl(Path(args.input_jsonl), num_rows=args.num_rows)
    if not rows:
        raise SystemExit("No usable rows.")

    # Does this tokenizer actually add a special token to a plain prompt?
    probe_with = _encode(tokenizer, _DEMO_PROMPTS[0], add_special_tokens=True)
    probe_without = _encode(tokenizer, _DEMO_PROMPTS[0], add_special_tokens=False)
    adds_special = probe_with != probe_without

    common = dict(model=model, tokenizer=tokenizer, cap=args.num_sampled_positions,
                  seed=args.seed, device=args.device, vocab_size=vocab_size)
    mass_new, visits_new, clamp_new, used_new = _accumulate(rows=rows, add_special_tokens=True, **common)
    mass_old, visits_old, clamp_old, used_old = _accumulate(rows=rows, add_special_tokens=False, **common)

    visited = (visits_new > 0)
    # Per-token log(1/pi_0) aggregate, mean-centered over visited tokens.
    def _centered_log(mass):
        v = torch.log(mass[visited].clamp_min(EPS))
        return v - v.mean()

    log_new = _centered_log(mass_new)
    log_old = _centered_log(mass_old)
    diff = log_new - log_old
    spread_new = float(log_new.std().item())
    spread_diff = float(diff.std().item())
    max_abs_diff = float(diff.abs().max().item()) if diff.numel() else 0.0
    rel = (spread_diff / spread_new) if spread_new > 0 else 0.0

    print("=" * 72)
    print(f"model                : {args.model_name}")
    print(f"tokenizer class      : {type(tokenizer).__name__}")
    print(f"adds special token   : {adds_special}  (BOS id={tokenizer.bos_token_id})")
    print(f"rows / positions     : {len(rows)} rows, cap {args.num_sampled_positions}/row")
    print(f"sampled positions    : {used_new}")
    print(f"visited tokens       : {int(visited.sum().item())}")
    print("-" * 72)
    print(f"clamped p0 (no BOS)  : {clamp_old}")
    print(f"clamped p0 (BOS/new) : {clamp_new}")
    print("-" * 72)
    print(f"spread of centered log(1/pi_0), BOS/new : {spread_new:.6f} nats")
    print(f"spread of (new - old) centered diff     : {spread_diff:.6f} nats")
    print(f"max abs token diff                      : {max_abs_diff:.6f} nats")
    print(f"relative distortion (diff / new spread) : {rel:.4%}")
    print("=" * 72)
    if not adds_special:
        print("VERDICT: tokenizer adds no special token -> matrices are unaffected (bit-identical).")
    elif rel < 0.01:
        print("VERDICT: token-dependent distortion is negligible (<1%); regeneration likely unnecessary.")
    else:
        print("VERDICT: material token-dependent distortion; regenerate M for this model family.")


if __name__ == "__main__":
    main()
