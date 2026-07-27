#!/usr/bin/env python3
"""Train LoRA with TRL GRPO on YAML train split; select best by valid objective; test best."""

from __future__ import annotations

import json
import inspect
import logging
import math
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonlines
import torch
import torch.multiprocessing as mp
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch import distributed as dist
from transformers import (
    AutoTokenizer,
    TrainerCallback,
)
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import compute_checkpoint_schedule, save_metadata
from config_loader import (
    get_apply_chat_template,
    get_math_scorer,
    get_bool,
    get_devices,
    get_float,
    get_int,
    get_str,
    load_config,
    require_designation,
    require_split_yaml_path,
    verify_resume_split_yaml_matches,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml, parse_split_yaml
from evaluate import run_evaluate
from hendrycks_stop import build_hendrycks_generate_kwargs
from model_load_utils import load_causal_lm
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from prompt_encoding import (
    chat_template_eos_token_ids,
    chat_template_stop_strings,
    format_prompt,
    special_tokens_for,
)
from reward import DEFAULT_MATH_SCORER, compute_correctness

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# GRPO algorithm defaults (not exposed as SFT-vs-GRPO toggles).
# Keep this conservative for 8B-class models to reduce rollout/backward peak VRAM.
GRPO_PREFERRED_NUM_GENERATIONS = 4
GRPO_BETA = 0.0
# Long checkpoint evals (especially with large eval_max_new_tokens) can exceed
# the default 30-minute process-group timeout while non-main ranks wait.
DEFAULT_DDP_TIMEOUT_SECONDS = 4 * 60 * 60
_TRAINER_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
LORA_OBJECTIVE_MODE_CORRECTNESS_MINUS_LENGTH = "correctness - length/max_length"
LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH = "corr*T/length"
SUPPORTED_LORA_OBJECTIVE_MODES = {
    LORA_OBJECTIVE_MODE_CORRECTNESS_MINUS_LENGTH,
    LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH,
}


def _normalize_lora_objective_mode(raw_mode: str) -> str:
    mode = str(raw_mode).strip()
    if mode in SUPPORTED_LORA_OBJECTIVE_MODES:
        return mode
    if mode.lower().replace(" ", "") == "corr*t/length":
        return LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH
    raise ValueError(
        "Unknown LORA_GRPO_OBJECTIVE_MODE=%r. Supported: %s"
        % (mode, sorted(SUPPORTED_LORA_OBJECTIVE_MODES))
    )


def _dist_enabled() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank_world() -> tuple[int, int]:
    if _dist_enabled():
        return dist.get_rank(), dist.get_world_size()
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def _barrier() -> None:
    if _dist_enabled():
        dist.barrier()


def _shutdown_process_group(is_main: bool) -> None:
    """Best-effort coordinated teardown for torchrun/DDP ranks."""
    if not _dist_enabled():
        return
    try:
        dist.barrier()
    except Exception as exc:
        if is_main:
            log.warning("Final DDP barrier before shutdown failed: %s", exc)
    try:
        dist.destroy_process_group()
    except Exception as exc:
        if is_main:
            log.warning("destroy_process_group() failed: %s", exc)


def _sync_best_checkpoint_state(best_checkpoint: str, best_objective: float) -> tuple[str, float]:
    """Broadcast best-checkpoint state from rank 0 so all ranks branch identically."""
    if not _dist_enabled():
        return str(best_checkpoint), float(best_objective)
    payload: list[Any] = [str(best_checkpoint), float(best_objective)]
    dist.broadcast_object_list(payload, src=0)
    synced_checkpoint = str(payload[0] or "")
    try:
        synced_objective = float(payload[1])
    except (TypeError, ValueError):
        synced_objective = float("-inf")
    return synced_checkpoint, synced_objective


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def _load_tokenizer_cached_first(model_name: str, trust_remote: bool):
    try:
        tok = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote,
            local_files_only=True,
        )
        log.info("Loaded tokenizer from local cache for %s", model_name)
        return tok
    except Exception:
        log.info("Tokenizer not fully cached for %s; falling back to HF Hub.", model_name)
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)


def _load_model_cached_first(
    model_name: str,
    trust_remote: bool,
    torch_dtype,
    device_map=None,
):
    kwargs = {}
    if device_map is not None:
        kwargs["device_map"] = device_map
    try:
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch_dtype,
            local_files_only=True,
            **kwargs,
        )
        log.info("Loaded model from local cache for %s", model_name)
        return model
    except Exception:
        log.info("Model not fully cached for %s; falling back to HF Hub.", model_name)
        return load_causal_lm(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch_dtype,
            **kwargs,
        )


def _normalize_available_cuda_devices(configured_devices: list[str]) -> list[str]:
    """Return configured CUDA devices that are valid in this process.

    Device ordinals are interpreted in the process-local CUDA namespace
    (respecting CUDA_VISIBLE_DEVICES), i.e. valid ordinals are 0..N-1 where
    N == torch.cuda.device_count().
    """
    if not torch.cuda.is_available():
        return []
    n_visible = torch.cuda.device_count()
    out: list[str] = []
    seen: set[str] = set()
    for dev in configured_devices:
        if not str(dev).startswith("cuda:"):
            continue
        try:
            idx = int(str(dev).split(":", 1)[1])
        except (ValueError, IndexError):
            continue
        if idx < 0 or idx >= n_visible:
            continue
        name = f"cuda:{idx}"
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def _resolve_split_subsets(split_yaml_path: str) -> tuple[str, str, str]:
    """Infer train/valid/test subset names from the split YAML."""
    splits = parse_split_yaml(split_yaml_path)
    available = set(splits.keys())

    train_candidates = ("train", "training")
    valid_candidates = ("valid", "val", "validation", "dev")
    test_candidates = ("test", "testing", "eval", "evaluation")

    def _pick(kind: str, candidates: tuple[str, ...]) -> str:
        for name in candidates:
            if name in available:
                return name
        raise ValueError(
            f"Could not infer {kind} subset from SPLIT_YAML_PATH={split_yaml_path}. "
            f"Available subsets: {sorted(available)}"
        )

    return (
        _pick("train", train_candidates),
        _pick("validation", valid_candidates),
        _pick("test", test_candidates),
    )


def _resolve_num_generations(effective_batch: int, preferred: int = GRPO_PREFERRED_NUM_GENERATIONS) -> int:
    """Pick G <= preferred such that TRL's divisibility constraint holds (G | effective_batch)."""
    if effective_batch <= 0:
        raise ValueError(f"effective_batch must be positive, got {effective_batch}")
    upper = min(preferred, effective_batch)
    for g in range(upper, 0, -1):
        if effective_batch % g == 0:
            return g
    return 1


def _discover_latest_trainer_checkpoint(checkpoints_dir: Path) -> tuple[Path, int]:
    """Return latest Trainer checkpoint directory and its global step."""
    candidates: list[tuple[int, Path]] = []
    if checkpoints_dir.exists():
        for entry in checkpoints_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _TRAINER_CHECKPOINT_RE.match(entry.name)
            if not m:
                continue
            candidates.append((int(m.group(1)), entry))
    if not candidates:
        raise FileNotFoundError(
            "No trainer checkpoints found for resume in "
            f"{checkpoints_dir}. Expected directories like checkpoint-<step>."
        )
    candidates.sort(key=lambda item: item[0])
    step, path = candidates[-1]
    return path, step


def _load_existing_checkpoint_metrics(metrics_path: Path) -> tuple[set[int], str, float]:
    """Load seen eval steps and best checkpoint metrics from prior run state."""
    seen_steps: set[int] = set()
    best_checkpoint = ""
    best_objective = float("-inf")
    if not metrics_path.exists():
        return seen_steps, best_checkpoint, best_objective
    with jsonlines.open(str(metrics_path), mode="r") as reader:
        for row in reader:
            if not isinstance(row, dict):
                continue
            step = row.get("step")
            if isinstance(step, int):
                seen_steps.add(step)
            try:
                objective = float(row.get("val_objective", float("-inf")))
            except (TypeError, ValueError):
                objective = float("-inf")
            checkpoint = str(row.get("checkpoint", "")).strip()
            if checkpoint and objective > best_objective:
                best_objective = objective
                best_checkpoint = checkpoint
    return seen_steps, best_checkpoint, best_objective


def _build_grpo_train_rows(
    tokenizer,
    problems: list[dict],
    force_mc_explanation_then_answer: bool,
    apply_chat_template: bool = False,
) -> list[dict]:
    """One row per problem: prompt + columns forwarded to the GRPO reward.

    When ``apply_chat_template`` is set, each row's ``prompt`` is a single-turn
    conversational message list; TRL renders it with the tokenizer's chat template
    (``add_generation_prompt=True``) at rollout time, matching the eval path. The
    conversational path is used rather than a pre-rendered string because TRL
    tokenizes plain-string prompts with ``add_special_tokens=True`` (line ~1779 of
    trl/trainer/grpo_trainer.py), which would double the BOS; ``apply_chat_template``
    (tokenize=True) instead encodes with ``add_special_tokens=False``.
    """
    rows: list[dict] = []
    skipped_empty = 0
    for problem in problems:
        solution = str(problem.get("solution", "")).strip()
        if not solution:
            skipped_empty += 1
            continue
        prompt_raw = build_prompt(
            problem["problem"],
            problem,
            force_mc_explanation_then_answer=force_mc_explanation_then_answer,
        )
        if apply_chat_template:
            # Conversational prompt; TRL applies the template internally so the
            # training prefix matches the eval/scoring prefix byte-for-byte.
            prompt: Any = [{"role": "user", "content": prompt_raw}]
        else:
            # Text round-trip to normalize whitespace, not a scoring/conditioning path:
            # TRL/GRPO re-tokenizes `prompt` itself downstream, and skip_special_tokens
            # would strip any BOS anyway, so add_special_tokens=False is intentional here
            # (unlike the propensity passes, which must keep the BOS -- see prompt_encoding).
            prompt_ids = tokenizer(prompt_raw, truncation=False, add_special_tokens=False)["input_ids"]
            prompt = tokenizer.decode(prompt_ids, skip_special_tokens=True)
        rows.append(
            {
                "prompt": prompt,
                "solution": solution,
                "problem_json": json.dumps(problem, default=str),
            }
        )
    if skipped_empty > 0:
        log.warning("Skipped %d train rows with empty gold solution.", skipped_empty)
    if not rows:
        raise ValueError("No GRPO train rows were built from the train split.")
    return rows


def _objective_from_components(
    *,
    correctness: float,
    num_tokens: int,
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
) -> float:
    if objective_mode == LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH:
        if int(num_tokens) <= 0:
            return 0.0
        return float(correctness) * (float(reward_t) / float(num_tokens))
    return (lambda_correctness * float(correctness)) - (lambda_length * (float(num_tokens) / float(reward_t)))


def _objective_from_eval_summary(
    *,
    correctness: float,
    mean_gen_length: float,
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
) -> float:
    if objective_mode == LORA_OBJECTIVE_MODE_CORR_T_OVER_LENGTH:
        if float(mean_gen_length) <= 0.0:
            return 0.0
        return float(correctness) * (float(reward_t) / float(mean_gen_length))
    return (lambda_correctness * float(correctness)) - (
        lambda_length * (float(mean_gen_length) / float(reward_t))
    )


def _completion_to_text(completion: Any) -> str:
    """Normalize a GRPO completion to plain text.

    TRL yields string completions for plain-string prompts and conversational
    completions (``[{"role": "assistant", "content": ...}]``) when prompts are
    conversational (the ``apply_chat_template`` path). Both must score identically.
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(
            str(msg.get("content", "")) for msg in completion if isinstance(msg, dict)
        )
    return str(completion)


def _make_grpo_objective_reward(
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
):
    """Reward callable for GRPOTrainer objective modes."""
    if reward_t <= 0:
        raise ValueError(f"LORA_GRPO_REWARD_T must be > 0, got {reward_t}")

    def reward(
        prompts: list,
        completions: list,
        completion_ids: list,
        solution: list[str],
        problem_json: list[str],
        **kwargs: Any,
    ) -> list[float]:
        _ = (prompts, kwargs)
        out: list[float] = []
        for comp, comp_ids, sol, pj in zip(completions, completion_ids, solution, problem_json, strict=True):
            problem = json.loads(pj)
            num_tokens = len(comp_ids)
            correctness = compute_correctness(
                _completion_to_text(comp),
                sol,
                problem=problem,
                math_scorer=math_scorer,
            )
            out.append(
                _objective_from_components(
                    correctness=float(correctness),
                    num_tokens=num_tokens,
                    reward_t=reward_t,
                    lambda_correctness=lambda_correctness,
                    lambda_length=lambda_length,
                    objective_mode=objective_mode,
                )
            )
        return out

    return reward


def _evaluate_correctness(
    model,
    tokenizer,
    problems: list[dict],
    batch_size: int,
    max_new_tokens: int,
    force_mc_explanation_then_answer: bool,
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
    apply_chat_template: bool = False,
    math_scorer: str = DEFAULT_MATH_SCORER,
) -> dict[str, float]:
    rank, world = _get_rank_world()
    shard = problems[rank::max(world, 1)]
    device = next(model.parameters()).device
    # Under a chat template, halt on the model's turn-end eos / marker.
    chat_eos_ids = chat_template_eos_token_ids(tokenizer, model) if apply_chat_template else []
    chat_stops = chat_template_stop_strings(tokenizer, model) if apply_chat_template else []

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    local_correct = 0
    local_total = 0
    local_token_sum = 0.0
    local_objective_sum = 0.0
    for i in range(0, len(shard), max(batch_size, 1)):
        batch = shard[i : i + max(batch_size, 1)]
        raw_prompts = [
            build_prompt(
                p["problem"],
                p,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
            )
            for p in batch
        ]
        if not raw_prompts:
            continue
        prompts = [
            format_prompt(tokenizer, rp, apply_chat_template=apply_chat_template)
            for rp in raw_prompts
        ]
        stop_strings = get_stop_strings_for_prompt(raw_prompts[0], batch[0])
        stop_strings = stop_strings + [s for s in chat_stops if s not in stop_strings]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=special_tokens_for(apply_chat_template),
        ).to(device)
        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=batch[0],
                input_ids=encoded["input_ids"],
                stop_strings=stop_strings,
            )
            if chat_eos_ids:
                extra_generate_kwargs["eos_token_id"] = chat_eos_ids
            out = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )

        prompt_len = encoded["input_ids"].shape[1]
        for row_idx, problem in enumerate(batch):
            gen_ids = out[row_idx, prompt_len:]
            gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            num_tokens = int(gen_ids.shape[0])
            c = compute_correctness(
                gen_text,
                problem["solution"],
                problem=problem,
                math_scorer=math_scorer,
            )
            objective = _objective_from_components(
                correctness=float(c),
                num_tokens=num_tokens,
                reward_t=reward_t,
                lambda_correctness=lambda_correctness,
                lambda_length=lambda_length,
                objective_mode=objective_mode,
            )
            local_correct += int(c)
            local_total += 1
            local_token_sum += float(num_tokens)
            local_objective_sum += float(objective)

    tokenizer.padding_side = orig_padding_side

    counts = torch.tensor(
        [float(local_correct), float(local_total), float(local_token_sum), float(local_objective_sum)],
        dtype=torch.float64,
        device=device,
    )
    if _dist_enabled():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    correct = int(counts[0].item())
    total = int(counts[1].item())
    token_sum = float(counts[2].item())
    objective_sum = float(counts[3].item())
    return {
        "correct": float(correct),
        "total": float(total),
        "correctness": (correct / total) if total > 0 else 0.0,
        "total_gen_tokens": token_sum,
        "mean_gen_length": (token_sum / total) if total > 0 else 0.0,
        "objective": (objective_sum / total) if total > 0 else 0.0,
    }


def _evaluate_correctness_local(
    model,
    tokenizer,
    problems: list[dict],
    batch_size: int,
    max_new_tokens: int,
    force_mc_explanation_then_answer: bool,
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
    apply_chat_template: bool = False,
    math_scorer: str = DEFAULT_MATH_SCORER,
) -> dict[str, float]:
    """Evaluate correctness on a local problem shard (no distributed collectives)."""
    device = next(model.parameters()).device
    # Under a chat template, halt on the model's turn-end eos / marker.
    chat_eos_ids = chat_template_eos_token_ids(tokenizer, model) if apply_chat_template else []
    chat_stops = chat_template_stop_strings(tokenizer, model) if apply_chat_template else []

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    local_correct = 0
    local_total = 0
    local_token_sum = 0.0
    local_objective_sum = 0.0
    for i in range(0, len(problems), max(batch_size, 1)):
        batch = problems[i : i + max(batch_size, 1)]
        raw_prompts = [
            build_prompt(
                p["problem"],
                p,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
            )
            for p in batch
        ]
        if not raw_prompts:
            continue
        prompts = [
            format_prompt(tokenizer, rp, apply_chat_template=apply_chat_template)
            for rp in raw_prompts
        ]
        stop_strings = get_stop_strings_for_prompt(raw_prompts[0], batch[0])
        stop_strings = stop_strings + [s for s in chat_stops if s not in stop_strings]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=special_tokens_for(apply_chat_template),
        ).to(device)
        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=batch[0],
                input_ids=encoded["input_ids"],
                stop_strings=stop_strings,
            )
            if chat_eos_ids:
                extra_generate_kwargs["eos_token_id"] = chat_eos_ids
            out = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )

        prompt_len = encoded["input_ids"].shape[1]
        for row_idx, problem in enumerate(batch):
            gen_ids = out[row_idx, prompt_len:]
            gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            num_tokens = int(gen_ids.shape[0])
            c = compute_correctness(
                gen_text,
                problem["solution"],
                problem=problem,
                math_scorer=math_scorer,
            )
            objective = _objective_from_components(
                correctness=float(c),
                num_tokens=num_tokens,
                reward_t=reward_t,
                lambda_correctness=lambda_correctness,
                lambda_length=lambda_length,
                objective_mode=objective_mode,
            )
            local_correct += int(c)
            local_total += 1
            local_token_sum += float(num_tokens)
            local_objective_sum += float(objective)

    tokenizer.padding_side = orig_padding_side
    return {
        "correct": float(local_correct),
        "total": float(local_total),
        "correctness": (local_correct / local_total) if local_total > 0 else 0.0,
        "total_gen_tokens": local_token_sum,
        "mean_gen_length": (local_token_sum / local_total) if local_total > 0 else 0.0,
        "objective": (local_objective_sum / local_total) if local_total > 0 else 0.0,
    }


def _lora_eval_worker(
    device: str,
    model_name: str,
    trust_remote: bool,
    adapter_path: str,
    problems: list[dict],
    batch_size: int,
    max_new_tokens: int,
    force_mc_explanation_then_answer: bool,
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
    apply_chat_template: bool,
    math_scorer: str,
    dtype_name: str,
    result_queue: mp.Queue,
) -> None:
    """Worker process that evaluates one shard on a specific GPU."""
    try:
        from peft import PeftModel

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_name, torch.float32)

        tokenizer = _load_tokenizer_cached_first(model_name, trust_remote)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = _load_model_cached_first(
            model_name=model_name,
            trust_remote=trust_remote,
            torch_dtype=torch_dtype,
            device_map=device,
        )
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        model.eval()

        metrics = _evaluate_correctness_local(
            model=model,
            tokenizer=tokenizer,
            problems=problems,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            force_mc_explanation_then_answer=force_mc_explanation_then_answer,
            reward_t=reward_t,
            lambda_correctness=lambda_correctness,
            lambda_length=lambda_length,
            objective_mode=objective_mode,
            apply_chat_template=apply_chat_template,
            math_scorer=math_scorer,
        )
        result_queue.put({"status": "ok", "metrics": metrics})
    except Exception as exc:  # pragma: no cover - surfaced to parent process
        result_queue.put({"status": "error", "error": str(exc)})


def _evaluate_correctness_all_gpus(
    devices: list[str],
    model_name: str,
    trust_remote: bool,
    adapter_path: str,
    problems: list[dict],
    batch_size: int,
    max_new_tokens: int,
    force_mc_explanation_then_answer: bool,
    reward_t: int,
    lambda_correctness: float,
    lambda_length: float,
    objective_mode: str,
    torch_dtype,
    apply_chat_template: bool = False,
    math_scorer: str = DEFAULT_MATH_SCORER,
) -> dict[str, float]:
    """Evaluate adapter checkpoint by sharding examples across all configured GPUs."""
    if not devices:
        raise ValueError("No devices provided for multi-GPU evaluation.")
    ctx = mp.get_context("spawn")

    dtype_name = (
        "bfloat16"
        if torch_dtype == torch.bfloat16
        else "float16" if torch_dtype == torch.float16 else "float32"
    )
    chunks: list[list[dict]] = [[] for _ in devices]
    for idx, problem in enumerate(problems):
        chunks[idx % len(devices)].append(problem)

    active: list[tuple[mp.Process, mp.Queue, str]] = []
    for device, chunk in zip(devices, chunks, strict=False):
        if not chunk:
            continue
        queue: mp.Queue = ctx.Queue()
        proc = ctx.Process(
            target=_lora_eval_worker,
            args=(
                device,
                model_name,
                trust_remote,
                adapter_path,
                chunk,
                batch_size,
                max_new_tokens,
                force_mc_explanation_then_answer,
                reward_t,
                lambda_correctness,
                lambda_length,
                objective_mode,
                apply_chat_template,
                math_scorer,
                dtype_name,
                queue,
            ),
        )
        proc.start()
        active.append((proc, queue, device))

    total_correct = 0.0
    total_count = 0.0
    total_gen_tokens = 0.0
    total_objective = 0.0
    try:
        for proc, queue, device in active:
            resp = queue.get()
            proc.join()
            if resp.get("status") != "ok":
                raise RuntimeError(f"Multi-GPU eval worker failed on {device}: {resp.get('error')}")
            metrics = resp["metrics"]
            total_correct += float(metrics["correct"])
            total_count += float(metrics["total"])
            total_gen_tokens += float(metrics.get("total_gen_tokens", 0.0))
            total_objective += float(metrics.get("objective", 0.0)) * float(metrics["total"])
    finally:
        for proc, _queue, _device in active:
            if proc.is_alive():
                proc.terminate()
                proc.join()

    return {
        "correct": float(total_correct),
        "total": float(total_count),
        "correctness": (total_correct / total_count) if total_count > 0 else 0.0,
        "total_gen_tokens": total_gen_tokens,
        "mean_gen_length": (total_gen_tokens / total_count) if total_count > 0 else 0.0,
        "objective": (total_objective / total_count) if total_count > 0 else 0.0,
    }


class _CheckpointEvalCallback(TrainerCallback):
    """Schedule checkpoint saves and evaluate valid objective on each one."""

    def __init__(
        self,
        thresholds: list[int],
        run_dir: Path,
        eval_fn,
        resume_step: int = 0,
        existing_steps: set[int] | None = None,
        best_checkpoint: str = "",
        best_objective: float = float("-inf"),
    ) -> None:
        self.thresholds = sorted(int(t) for t in thresholds if int(t) > 0)
        self._next_idx = 0
        if resume_step > 0:
            while self._next_idx < len(self.thresholds) and self.thresholds[self._next_idx] <= resume_step:
                self._next_idx += 1
        self._seen_steps: set[int] = set(existing_steps or set())
        self.run_dir = run_dir
        self.eval_fn = eval_fn
        self.best_checkpoint = str(best_checkpoint).strip()
        self.best_objective = float(best_objective)
        self.valid_metrics_path = run_dir / "valid_checkpoint_metrics.jsonl"
        self.train_log_path = run_dir / "train_log.jsonl"

    def on_step_end(self, args, state, control, **kwargs):
        while self._next_idx < len(self.thresholds) and state.global_step >= self.thresholds[self._next_idx]:
            control.should_save = True
            self._next_idx += 1
        return control

    def on_save(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if self.has_seen_step(step):
            return control

        checkpoint_path = str(Path(args.output_dir) / f"checkpoint-{step}")
        metrics = self.eval_fn(checkpoint_path, step)
        self.record_evaluation(
            step=step,
            checkpoint_path=checkpoint_path,
            metrics=metrics,
            is_world_process_zero=bool(state.is_world_process_zero),
        )
        return control

    def has_seen_step(self, step: int) -> bool:
        return int(step) in self._seen_steps

    def record_evaluation(
        self,
        step: int,
        checkpoint_path: str,
        metrics: dict[str, float],
        is_world_process_zero: bool,
    ) -> None:
        step_i = int(step)
        if step_i in self._seen_steps:
            return
        self._seen_steps.add(step_i)
        if not is_world_process_zero:
            return

        with jsonlines.open(str(self.valid_metrics_path), mode="a") as w:
            w.write(metrics)
        with jsonlines.open(str(self.train_log_path), mode="a") as w:
            w.write(metrics)

        if metrics["val_objective"] > self.best_objective:
            self.best_objective = metrics["val_objective"]
            self.best_checkpoint = checkpoint_path
            log.info(
                "New best checkpoint: %s (val_objective=%.4f, val_correctness=%.4f)",
                checkpoint_path,
                self.best_objective,
                float(metrics.get("val_correctness", 0.0)),
            )


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "train-lora")
    _set_all_seeds(get_int(cfg, "LORA_SEED", 42))

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    output_root = get_str(cfg, "OUTPUT_DIR", "outputs")
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    run_name = get_str(cfg, "RUN_NAME", "").strip()
    resume_run_dir = get_str(cfg, "RESUME_RUN_DIR", "").strip()

    train_split, valid_split, test_split = _resolve_split_subsets(split_yaml)
    grpo_max_completion_length = get_int(cfg, "LORA_GRPO_MAX_COMPLETION_LENGTH", 256)
    eval_max_new_tokens = get_int(cfg, "LORA_EVAL_MAX_NEW_TOKENS", 256)
    reward_t = get_int(cfg, "LORA_GRPO_REWARD_T", grpo_max_completion_length)
    reward_lambda_correctness = get_float(cfg, "LORA_GRPO_REWARD_LAMBDA_CORRECTNESS", 1.0)
    reward_lambda_length = get_float(cfg, "LORA_GRPO_REWARD_LAMBDA_LENGTH", 1.0)
    objective_mode = _normalize_lora_objective_mode(
        get_str(cfg, "LORA_GRPO_OBJECTIVE_MODE", LORA_OBJECTIVE_MODE_CORRECTNESS_MINUS_LENGTH)
    )
    train_bs = get_int(cfg, "LORA_PER_DEVICE_TRAIN_BATCH_SIZE", 1)
    eval_bs = get_int(cfg, "LORA_PER_DEVICE_EVAL_BATCH_SIZE", 4)
    grad_accum = get_int(cfg, "LORA_GRADIENT_ACCUMULATION_STEPS", 1)
    num_epochs = get_int(cfg, "LORA_NUM_EPOCHS", 1)
    lr = get_float(cfg, "LORA_LEARNING_RATE", 2e-4)
    weight_decay = get_float(cfg, "LORA_WEIGHT_DECAY", 0.0)
    warmup_ratio = get_float(cfg, "LORA_WARMUP_RATIO", 0.03)
    num_eval_checkpoints = get_int(cfg, "LORA_NUM_EVAL_CHECKPOINTS", 5)
    ddp_timeout_seconds = get_int(cfg, "LORA_DDP_TIMEOUT_SECONDS", DEFAULT_DDP_TIMEOUT_SECONDS)
    save_total_limit = get_int(cfg, "LORA_SAVE_TOTAL_LIMIT", 0)
    use_bf16 = get_bool(cfg, "LORA_USE_BF16", True)
    use_fp16 = get_bool(cfg, "LORA_USE_FP16", False)
    gradient_checkpointing = get_bool(cfg, "LORA_GRADIENT_CHECKPOINTING", True)
    logging_steps = get_int(cfg, "LORA_LOGGING_STEPS", 10)
    force_mc_explanation_then_answer = get_bool(cfg, "MC_FORCE_EXPLANATION_THEN_ANSWER", True)
    apply_chat_template = get_apply_chat_template(cfg)
    math_scorer = get_math_scorer(cfg)
    lora_eval_cf_config_path = get_str(cfg, "LORA_EVALUATE_CONFIG_PATH", "").strip()

    lora_r = get_int(cfg, "LORA_R", 16)
    lora_alpha = get_int(cfg, "LORA_ALPHA", 32)
    lora_dropout = get_float(cfg, "LORA_DROPOUT", 0.05)
    lora_target_modules = _parse_csv_list(get_str(cfg, "LORA_TARGET_MODULES", "q_proj,v_proj"))

    rank, world_size = _get_rank_world()
    is_main = rank == 0
    configured_device_list = get_devices(cfg)
    device_list = list(configured_device_list)
    requested_cuda_devices = [d for d in device_list if str(d).startswith("cuda:")]
    # In torchrun/DDP, device ordinals are process-local (0..N-1) after applying
    # CUDA_VISIBLE_DEVICES. Normalize sparse config ordinals (e.g. cuda:0,cuda:2,cuda:3)
    # to local contiguous ordinals so downstream eval/device selection stays valid.
    if world_size > 1 and requested_cuda_devices:
        remapped_device_list = [f"cuda:{i}" for i in range(len(requested_cuda_devices))]
        if remapped_device_list != device_list and is_main:
            log.info(
                "DDP remapping DEVICE from configured=%s to process-local=%s "
                "(CUDA_VISIBLE_DEVICES=%s)",
                ",".join(device_list),
                ",".join(remapped_device_list),
                os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"),
            )
        device_list = remapped_device_list
        requested_cuda_devices = [d for d in device_list if str(d).startswith("cuda:")]
    if requested_cuda_devices and not torch.cuda.is_available():
        raise RuntimeError(
            "DEVICE is configured for CUDA GPUs "
            f"({','.join(configured_device_list)}), but torch.cuda.is_available() is False. "
            "Fix CUDA/driver compatibility or force a CPU-only DEVICE."
        )
    if world_size > 1 and requested_cuda_devices:
        expected_world = len(requested_cuda_devices)
        if world_size != expected_world:
            raise RuntimeError(
                f"DDP world_size={world_size} does not match configured DEVICE count={expected_world} "
                f"({','.join(configured_device_list)}). Align torchrun --nproc_per_node with DEVICE."
            )
    eval_devices_all = _normalize_available_cuda_devices(device_list)
    if not eval_devices_all and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        eval_devices_all = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if not eval_devices_all:
        eval_devices_all = [device_list[0]] if device_list else ["cpu"]

    if resume_run_dir:
        run_dir = Path(resume_run_dir).expanduser().resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"RESUME_RUN_DIR not found: {run_dir}")
        verify_resume_split_yaml_matches(run_dir, split_yaml)
    else:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        resolved_name = run_name or timestamp
        model_slug = model_name.replace("/", "_")
        run_dir = Path(output_root) / model_slug / "train_lora" / resolved_name
        run_dir.mkdir(parents=True, exist_ok=True)

    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    resume_checkpoint_path: Path | None = None
    resume_step = 0
    existing_eval_steps: set[int] = set()
    existing_best_checkpoint = ""
    existing_best_objective = float("-inf")
    if resume_run_dir:
        resume_checkpoint_path, resume_step = _discover_latest_trainer_checkpoint(checkpoints_dir)
        existing_eval_steps, existing_best_checkpoint, existing_best_objective = (
            _load_existing_checkpoint_metrics(run_dir / "valid_checkpoint_metrics.jsonl")
        )
        if is_main:
            log.info(
                "Resume mode enabled: run_dir=%s checkpoint=%s step=%d",
                run_dir,
                resume_checkpoint_path,
                resume_step,
            )
            if existing_best_checkpoint:
                log.info(
                    "Restored prior best checkpoint=%s val_objective=%.4f",
                    existing_best_checkpoint,
                    existing_best_objective,
                )

    eval_cf_cfg: dict[str, str] | None = None
    if lora_eval_cf_config_path:
        eval_cf_cfg = load_config(config_path=lora_eval_cf_config_path)
        require_designation(eval_cf_cfg, "evaluate")
        if is_main:
            log.info(
                "Using evaluate config for valid/test scoring: %s",
                lora_eval_cf_config_path,
            )

    if is_main:
        write_config_snapshot(run_dir)
        write_split_yaml_snapshot(run_dir, split_yaml)

    log.info("Loading split YAML: %s", split_yaml)
    if is_main:
        log.info(
            "Auto-resolved split subsets: train=%s valid=%s test=%s",
            train_split,
            valid_split,
            test_split,
        )
    train_problems = load_problems_from_yaml(split_yaml, train_split)
    valid_problems = load_problems_from_yaml(split_yaml, valid_split)
    test_problems = load_problems_from_yaml(split_yaml, test_split)
    if is_main:
        log.info(
            "Loaded splits train=%d valid=%d test=%d",
            len(train_problems),
            len(valid_problems),
            len(test_problems),
        )

    tokenizer = _load_tokenizer_cached_first(model_name, trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    train_rows = _build_grpo_train_rows(
        tokenizer=tokenizer,
        problems=train_problems,
        force_mc_explanation_then_answer=force_mc_explanation_then_answer,
        apply_chat_template=apply_chat_template,
    )
    train_dataset = Dataset.from_list(train_rows)

    effective_batch = max(1, train_bs * max(world_size, 1) * max(grad_accum, 1))
    num_generations = _resolve_num_generations(effective_batch, GRPO_PREFERRED_NUM_GENERATIONS)
    # Keep generation_batch_size compatible with both older and newer TRL checks:
    # - divisible by global micro-batch (legacy expectation)
    # - divisible by num_generations (current expectation in TRL 1.3.x)
    global_micro_batch = max(train_bs * max(world_size, 1), 1)
    generation_batch_size = math.lcm(global_micro_batch, max(num_generations, 1))
    if num_generations < GRPO_PREFERRED_NUM_GENERATIONS and is_main:
        log.warning(
            "Using num_generations=%d (preferred %d): effective_batch=%d must be divisible by G.",
            num_generations,
            GRPO_PREFERRED_NUM_GENERATIONS,
            effective_batch,
        )

    # Legacy estimate based on global micro-batches and grad accumulation.
    # Keep this for diagnostics only; checkpoint scheduling uses trainer max steps.
    micro_batches_per_epoch = max(1, math.ceil(len(train_dataset) / max(train_bs * world_size, 1)))
    update_steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / max(grad_accum, 1)))
    estimated_total_update_steps = max(1, update_steps_per_epoch * max(num_epochs, 1))

    dtype = torch.float32
    if use_bf16:
        dtype = torch.bfloat16
    elif use_fp16:
        dtype = torch.float16

    model = _load_model_cached_first(
        model_name=model_name,
        trust_remote=trust_remote,
        torch_dtype=dtype,
    )
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    # In non-DDP Trainer runs, training effectively occupies the first configured
    # CUDA device (usually cuda:0), even when model params are still on CPU here.
    configured_visible_cuda = _normalize_available_cuda_devices(device_list)
    if configured_visible_cuda:
        train_device = configured_visible_cuda[0]
    elif eval_devices_all and eval_devices_all[0].startswith("cuda:"):
        train_device = eval_devices_all[0]
    else:
        train_device = device_list[0] if device_list else str(next(model.parameters()).device)
    eval_devices = [d for d in eval_devices_all if d != train_device]
    if _dist_enabled() and world_size > 1 and is_main:
        log.info(
            "DDP GRPO: world_size=%d — using distributed batch (effective_batch=%d includes all ranks). "
            "Checkpoint valid/test use this process group (no separate eval GPU pool). "
            "ddp_timeout=%ds.",
            world_size,
            effective_batch,
            ddp_timeout_seconds,
        )
    elif is_main:
        log.info(
            "Training device=%s, eval multi-GPU worker candidates=%s",
            train_device,
            ",".join(eval_devices) if eval_devices else "(none)",
        )
        if len(eval_devices_all) > 1 and eval_devices:
            log.info(
                "Valid/test generation uses spawn workers on %s; training stays on %s to avoid "
                "DataParallel and VRAM contention with GRPO.",
                ",".join(eval_devices),
                train_device,
            )

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.train()
    if is_main:
        model.print_trainable_parameters()

    save_total = None if save_total_limit <= 0 else save_total_limit
    grpo_config_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "overwrite_output_dir": False,
        "num_train_epochs": float(num_epochs),
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "per_device_train_batch_size": train_bs,
        "gradient_accumulation_steps": grad_accum,
        "logging_steps": max(logging_steps, 1),
        "save_strategy": "steps",
        "save_steps": max(estimated_total_update_steps + 1, 10_000_000),
        "save_total_limit": save_total,
        "report_to": [],
        "remove_unused_columns": False,
        "seed": get_int(cfg, "LORA_SEED", 42),
        "data_seed": get_int(cfg, "LORA_SEED", 42),
        "bf16": bool(use_bf16),
        "fp16": bool(use_fp16 and not use_bf16),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "ddp_find_unused_parameters": False,
        "ddp_timeout": int(max(ddp_timeout_seconds, 60)),
        "num_generations": num_generations,
        "generation_batch_size": generation_batch_size,
        "torch_empty_cache_steps": 1,
        "max_completion_length": grpo_max_completion_length,
        "beta": GRPO_BETA,
    }
    supported_grpo_config = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    filtered_grpo_config = {k: v for k, v in grpo_config_kwargs.items() if k in supported_grpo_config}
    training_args = GRPOConfig(**filtered_grpo_config)
    if not _dist_enabled() and torch.cuda.is_available():
        # Avoid single-process multi-GPU DataParallel (OOM). GRPOTrainer + Accelerate
        # would otherwise replicate across visible devices. DDP (torchrun) does not hit this path.
        try:
            training_args._n_gpu = 1
        except Exception:
            pass
        if is_main and torch.cuda.device_count() > 1 and len(device_list) > 1:
            log.info(
                "Non-DDP run with %d visible GPUs: forcing single-GPU training (no DataParallel). "
                "Default make behavior auto-uses torchrun for multi-GPU DEVICE configs; "
                "single-process mode is intended only for debug overrides (NO_TORCHRUN=1).",
                torch.cuda.device_count(),
            )

    def _eval_checkpoint(checkpoint_path: str, step: int) -> dict[str, float]:
        model.eval()
        if eval_cf_cfg is not None:
            if is_main:
                eval_result = run_evaluate(
                    cfg=eval_cf_cfg,
                    config_overrides={
                        "EVALUATE_CHECKPOINT_PATH": checkpoint_path,
                        "EVALUATE_SPLIT": valid_split,
                        "SPLIT_YAML_PATH": split_yaml,
                        "MODEL_NAME_OR_PATH": model_name,
                        "TRUST_REMOTE_CODE": trust_remote,
                        "DEVICE": ",".join(device_list),
                        "DELTA_MAX_LENGTH": eval_max_new_tokens,
                        "EVALUATE_EVAL_CHECKPOINT_ZERO": False,
                        "APPLY_CHAT_TEMPLATE": apply_chat_template,
                        "OUTPUT_DIR": str(run_dir / "evaluate_from_lora"),
                    },
                )
                summary = eval_result["summary"]
                total = float(summary.get("val_total", 0.0))
                mean_gen_length = float(summary.get("val_mean_gen_length", 0.0))
                metrics = {
                    "correct": float(summary.get("val_num_correct", 0.0)),
                    "total": total,
                    "correctness": float(summary.get("val_correctness", 0.0)),
                    "mean_gen_length": mean_gen_length,
                    "total_gen_tokens": float(mean_gen_length * total),
                    "objective": (
                        _objective_from_eval_summary(
                            correctness=float(summary.get("val_correctness", 0.0)),
                            mean_gen_length=mean_gen_length,
                            reward_t=reward_t,
                            lambda_correctness=reward_lambda_correctness,
                            lambda_length=reward_lambda_length,
                            objective_mode=objective_mode,
                        )
                    ),
                }
            else:
                metrics = {
                    "correct": 0.0,
                    "total": 0.0,
                    "correctness": 0.0,
                    "mean_gen_length": 0.0,
                    "total_gen_tokens": 0.0,
                    "objective": 0.0,
                }
            _barrier()
        elif _dist_enabled():
            metrics = _evaluate_correctness(
                model=model,
                tokenizer=tokenizer,
                problems=valid_problems,
                batch_size=eval_bs,
                max_new_tokens=eval_max_new_tokens,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                reward_t=reward_t,
                lambda_correctness=reward_lambda_correctness,
                lambda_length=reward_lambda_length,
                objective_mode=objective_mode,
                apply_chat_template=apply_chat_template,
                math_scorer=math_scorer,
            )
        elif len(eval_devices) >= 1:
            if is_main:
                log.info(
                    "Validation checkpoint step=%d using all GPUs: %s",
                    step,
                    ",".join(eval_devices),
                )
                metrics = _evaluate_correctness_all_gpus(
                    devices=eval_devices,
                    model_name=model_name,
                    trust_remote=trust_remote,
                    adapter_path=checkpoint_path,
                    problems=valid_problems,
                    batch_size=eval_bs,
                    max_new_tokens=eval_max_new_tokens,
                    force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                    reward_t=reward_t,
                    lambda_correctness=reward_lambda_correctness,
                    lambda_length=reward_lambda_length,
                    objective_mode=objective_mode,
                    torch_dtype=dtype,
                    apply_chat_template=apply_chat_template,
                    math_scorer=math_scorer,
                )
            else:
                metrics = {
                    "correct": 0.0,
                    "total": 0.0,
                    "correctness": 0.0,
                    "mean_gen_length": 0.0,
                    "total_gen_tokens": 0.0,
                    "objective": 0.0,
                }
        else:
            metrics = _evaluate_correctness_local(
                model=model,
                tokenizer=tokenizer,
                problems=valid_problems,
                batch_size=eval_bs,
                max_new_tokens=eval_max_new_tokens,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                reward_t=reward_t,
                lambda_correctness=reward_lambda_correctness,
                lambda_length=reward_lambda_length,
                objective_mode=objective_mode,
                apply_chat_template=apply_chat_template,
                math_scorer=math_scorer,
            )
        model.train()
        result = {
            "step": step,
            "checkpoint": checkpoint_path,
            "val_correctness": float(metrics["correctness"]),
            "val_objective": float(metrics.get("objective", 0.0)),
            "val_mean_gen_length": float(metrics.get("mean_gen_length", 0.0)),
            "val_total_gen_tokens": float(metrics.get("total_gen_tokens", 0.0)),
            "val_num_correct": int(metrics["correct"]),
            "val_total": int(metrics["total"]),
        }
        if is_main:
            log.info(
                "Checkpoint step=%d val_objective=%.4f val_correctness=%.4f (%d/%d)",
                step,
                result["val_objective"],
                result["val_correctness"],
                result["val_num_correct"],
                result["val_total"],
            )
        return result

    reward_fn = _make_grpo_objective_reward(
        reward_t=reward_t,
        lambda_correctness=reward_lambda_correctness,
        lambda_length=reward_lambda_length,
        objective_mode=objective_mode,
    )
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "processing_class": tokenizer,
        "reward_funcs": reward_fn,
    }
    supported_trainer_args = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    filtered_trainer_kwargs = {
        k: v for k, v in trainer_kwargs.items() if k in supported_trainer_args
    }
    trainer = GRPOTrainer(**filtered_trainer_kwargs)
    train_dataloader = trainer.get_train_dataloader()
    (
        _trainer_num_train_epochs,
        _trainer_num_update_steps_per_epoch,
        _trainer_num_examples,
        _trainer_num_train_samples,
        _trainer_total_train_batch_size,
        _trainer_steps_in_epoch,
        trainer_max_steps,
    ) = trainer.set_initial_training_values(training_args, train_dataloader)
    trainer_step_total = max(int(trainer_max_steps), 1)
    checkpoint_thresholds = compute_checkpoint_schedule(trainer_step_total, max(num_eval_checkpoints, 0))

    if is_main:
        log.info(
            "GRPO effective_batch=%d num_generations=%d generation_batch_size=%d "
            "estimated_total_update_steps=%d trainer_total_steps=%d checkpoint_thresholds=%s "
            "grpo_max_completion_length=%d eval_max_new_tokens=%d reward_t=%d "
            "lambda_correctness=%.4f lambda_length=%.4f objective_mode=%s",
            effective_batch,
            num_generations,
            generation_batch_size,
            estimated_total_update_steps,
            trainer_step_total,
            checkpoint_thresholds,
            grpo_max_completion_length,
            eval_max_new_tokens,
            reward_t,
            reward_lambda_correctness,
            reward_lambda_length,
            objective_mode,
        )

    callback = _CheckpointEvalCallback(
        thresholds=checkpoint_thresholds,
        run_dir=run_dir,
        eval_fn=_eval_checkpoint,
        resume_step=resume_step,
        existing_steps=existing_eval_steps,
        best_checkpoint=existing_best_checkpoint,
        best_objective=existing_best_objective,
    )
    trainer.add_callback(callback)
    try:
        if resume_checkpoint_path is not None:
            trainer.train(resume_from_checkpoint=str(resume_checkpoint_path))
        else:
            trainer.train()

        final_step = int(trainer.state.global_step)
        final_ckpt = str(checkpoints_dir / f"checkpoint-{final_step}")

        # Ensure the final state is a checkpoint candidate when it was not scheduled.
        final_metrics = None
        if not callback.has_seen_step(final_step):
            if is_main:
                trainer.save_model(final_ckpt)
            _barrier()
            final_metrics = _eval_checkpoint(final_ckpt, final_step)
            callback.record_evaluation(
                step=final_step,
                checkpoint_path=final_ckpt,
                metrics=final_metrics,
                is_world_process_zero=is_main,
            )

        # Synchronize callback state before rank-dependent branching so all DDP
        # ranks take identical control flow and do not deadlock at barriers.
        callback.best_checkpoint, callback.best_objective = _sync_best_checkpoint_state(
            callback.best_checkpoint,
            callback.best_objective,
        )

        # Ensure at least one checkpoint-like eval record exists.
        if not callback.best_checkpoint:
            if final_metrics is None:
                if is_main:
                    trainer.save_model(final_ckpt)
                _barrier()
                final_metrics = _eval_checkpoint(final_ckpt, final_step)
            callback.record_evaluation(
                step=final_step,
                checkpoint_path=final_ckpt,
                metrics=final_metrics,
                is_world_process_zero=is_main,
            )
            callback.best_checkpoint = final_ckpt
            callback.best_objective = float(final_metrics["val_objective"])

        callback.best_checkpoint, callback.best_objective = _sync_best_checkpoint_state(
            callback.best_checkpoint,
            callback.best_objective,
        )
        best_checkpoint = callback.best_checkpoint
        _barrier()

        # Load best adapter into current PEFT model for final test eval.
        try:
            model.load_adapter(best_checkpoint, adapter_name="best_eval", is_trainable=False)
            model.set_adapter("best_eval")
        except Exception as exc:
            if is_main:
                log.warning(
                    "Could not switch adapter to best checkpoint %s; using current weights (%s)",
                    best_checkpoint,
                    exc,
                )

        model.eval()
        if eval_cf_cfg is not None:
            if is_main:
                eval_result = run_evaluate(
                    cfg=eval_cf_cfg,
                    config_overrides={
                        "EVALUATE_CHECKPOINT_PATH": best_checkpoint,
                        "EVALUATE_SPLIT": test_split,
                        "SPLIT_YAML_PATH": split_yaml,
                        "MODEL_NAME_OR_PATH": model_name,
                        "TRUST_REMOTE_CODE": trust_remote,
                        "DEVICE": ",".join(device_list),
                        "DELTA_MAX_LENGTH": eval_max_new_tokens,
                        "EVALUATE_EVAL_CHECKPOINT_ZERO": False,
                        "APPLY_CHAT_TEMPLATE": apply_chat_template,
                        "OUTPUT_DIR": str(run_dir / "evaluate_from_lora"),
                    },
                )
                summary = eval_result["summary"]
                total = float(summary.get("val_total", 0.0))
                mean_gen_length = float(summary.get("val_mean_gen_length", 0.0))
                test_metrics = {
                    "correct": float(summary.get("val_num_correct", 0.0)),
                    "total": total,
                    "correctness": float(summary.get("val_correctness", 0.0)),
                    "mean_gen_length": mean_gen_length,
                    "total_gen_tokens": float(mean_gen_length * total),
                    "objective": (
                        _objective_from_eval_summary(
                            correctness=float(summary.get("val_correctness", 0.0)),
                            mean_gen_length=mean_gen_length,
                            reward_t=reward_t,
                            lambda_correctness=reward_lambda_correctness,
                            lambda_length=reward_lambda_length,
                            objective_mode=objective_mode,
                        )
                    ),
                }
            else:
                test_metrics = {
                    "correct": 0.0,
                    "total": 0.0,
                    "correctness": 0.0,
                    "mean_gen_length": 0.0,
                    "total_gen_tokens": 0.0,
                    "objective": 0.0,
                }
            _barrier()
        elif _dist_enabled():
            test_metrics = _evaluate_correctness(
                model=model,
                tokenizer=tokenizer,
                problems=test_problems,
                batch_size=eval_bs,
                max_new_tokens=eval_max_new_tokens,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                reward_t=reward_t,
                lambda_correctness=reward_lambda_correctness,
                lambda_length=reward_lambda_length,
                objective_mode=objective_mode,
                apply_chat_template=apply_chat_template,
                math_scorer=math_scorer,
            )
        elif len(eval_devices) >= 1:
            if is_main:
                log.info("Final test evaluation using all GPUs: %s", ",".join(eval_devices))
                test_metrics = _evaluate_correctness_all_gpus(
                    devices=eval_devices,
                    model_name=model_name,
                    trust_remote=trust_remote,
                    adapter_path=best_checkpoint,
                    problems=test_problems,
                    batch_size=eval_bs,
                    max_new_tokens=eval_max_new_tokens,
                    force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                    reward_t=reward_t,
                    lambda_correctness=reward_lambda_correctness,
                    lambda_length=reward_lambda_length,
                    objective_mode=objective_mode,
                    torch_dtype=dtype,
                    apply_chat_template=apply_chat_template,
                    math_scorer=math_scorer,
                )
            else:
                test_metrics = {
                    "correct": 0.0,
                    "total": 0.0,
                    "correctness": 0.0,
                    "mean_gen_length": 0.0,
                    "total_gen_tokens": 0.0,
                    "objective": 0.0,
                }
        else:
            test_metrics = _evaluate_correctness_local(
                model=model,
                tokenizer=tokenizer,
                problems=test_problems,
                batch_size=eval_bs,
                max_new_tokens=eval_max_new_tokens,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                reward_t=reward_t,
                lambda_correctness=reward_lambda_correctness,
                lambda_length=reward_lambda_length,
                objective_mode=objective_mode,
                apply_chat_template=apply_chat_template,
                math_scorer=math_scorer,
            )

        if is_main:
            with open(run_dir / "best_checkpoint.txt", "w") as f:
                f.write(best_checkpoint)

            out = {
                "best_checkpoint": best_checkpoint,
                "best_val_objective": callback.best_objective,
                "test_correctness": float(test_metrics["correctness"]),
                "test_objective": float(test_metrics.get("objective", 0.0)),
                "test_mean_gen_length": float(test_metrics.get("mean_gen_length", 0.0)),
                "test_num_correct": int(test_metrics["correct"]),
                "test_total": int(test_metrics["total"]),
            }
            with open(run_dir / "test_metrics.json", "w") as f:
                json.dump(out, f, indent=2)

            save_metadata(
                run_dir / "metadata.json",
                {
                    "designation": "train-lora",
                    "training_method": "grpo",
                    "grpo_num_generations": num_generations,
                    "grpo_generation_batch_size": generation_batch_size,
                    "grpo_max_completion_length": grpo_max_completion_length,
                    "eval_max_new_tokens": eval_max_new_tokens,
                    "reward_t": reward_t,
                    "reward_lambda_correctness": reward_lambda_correctness,
                    "reward_lambda_length": reward_lambda_length,
                    "grpo_objective_mode": objective_mode,
                    "grpo_effective_batch": effective_batch,
                    "grpo_beta": GRPO_BETA,
                    "apply_chat_template": bool(apply_chat_template),
                    "math_scorer": math_scorer,
                    "ddp_world_size": world_size,
                    "model_name": model_name,
                    "devices": device_list,
                    "train_split": train_split,
                    "valid_split": valid_split,
                    "test_split": test_split,
                    "split_yaml": split_yaml,
                    "train_examples": len(train_dataset),
                    "valid_examples": len(valid_problems),
                    "test_examples": len(test_problems),
                    "num_epochs": num_epochs,
                    "per_device_train_batch_size": train_bs,
                    "per_device_eval_batch_size": eval_bs,
                    "gradient_accumulation_steps": grad_accum,
                    "ddp_timeout_seconds": int(max(ddp_timeout_seconds, 60)),
                    "checkpoint_thresholds": checkpoint_thresholds,
                    "num_eval_checkpoints": num_eval_checkpoints,
                    "best_checkpoint": best_checkpoint,
                    "best_val_objective": callback.best_objective,
                    "test_objective": out["test_objective"],
                    "test_correctness": out["test_correctness"],
                },
            )

            print("\n=== LoRA split (GRPO) training ===")
            print(f"Run dir: {run_dir}")
            print(f"Best checkpoint: {best_checkpoint}")
            print(f"Best valid objective: {callback.best_objective:.4f}")
            print(
                "Test objective: "
                f"{out['test_objective']:.4f} | "
                "Test correctness: "
                f"{out['test_correctness']:.4f} ({out['test_num_correct']}/{out['test_total']})"
            )
    finally:
        _shutdown_process_group(is_main)


if __name__ == "__main__":
    main()
