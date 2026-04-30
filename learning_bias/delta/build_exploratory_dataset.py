#!/usr/bin/env python3
"""Materialize the counterfactual dataset used by the logZ pipeline.

This script builds a JSONL artifact where each row is a
``CounterfactualExample``:

- pick a training problem and generate a trajectory from its prompt;
- choose one or more positions along that trajectory;
- choose one or more candidate fixed tokens at each position;
- generate continuations after forcing each candidate token;
- score each continuation with the configured reward function.

The resulting rows are consumed later by ``learn_deltas.py`` in
``learn-deltas-from-dataset`` mode to aggregate ``sum_z/count_z`` and derive
``z``, ``logz``, and centered delta vectors.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import (
    get_build_logz_use_worker_pool,
    get_model_backend,
    get_designation,
    get_bool,
    get_delta_logz_pipeline_mode,
    get_devices,
    get_float,
    get_int,
    get_reward_mode,
    get_str,
    load_config,
    require_split_yaml_path,
    write_config_snapshot,
    write_split_yaml_snapshot,
    validate_runtime_config,
)
from dataset_artifacts import (
    CounterfactualExample,
    SCHEMA_VERSION,
    write_dataset_metadata,
)
from dataset_subset import load_problems_from_yaml
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from hendrycks_stop import build_hendrycks_generate_kwargs
from model_load_utils import load_causal_lm
from reward import compute_correctness, compute_reward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
# Flush JSONL output periodically so long runs leave usable partial artifacts.
ONLINE_FLUSH_EVERY_ROWS = 256
# Emit progress logs every N problems (plus first/last).
PROGRESS_LOG_EVERY_PROBLEMS = 10


def _normalize_output_dir(base_out: str, configured: str) -> Path:
    """Resolve dataset output directory from config values.

    Behavior:
    - If ``configured`` is non-empty:
      - absolute path => use as-is;
      - relative path => resolve under ``base_out``.
    - Otherwise create a timestamped default path under
      ``<base_out>/logz_datasets/<timestamp>/counterfactual_dataset``.
    """
    if configured.strip():
        p = Path(configured)
        if not p.is_absolute():
            return (Path(base_out) / p).resolve()
        return p.resolve()
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    return (Path(base_out) / "logz_datasets" / stamp / "counterfactual_dataset").resolve()


def _resolve_mode_temperatures(cfg: dict[str, str], paper_mode: bool) -> tuple[float, float, float]:
    """Return (trajectory, continuation, fixed-token) temperatures.

    ``paper_mode`` (paper z-first) uses dedicated DELTA_PAPER_* knobs.
    Legacy mode intentionally ignores these and uses 1.0 for all sampling
    temperatures so behavior stays deterministic with old defaults.
    """
    if not paper_mode:
        return (1.0, 1.0, 1.0)
    traj_temp = get_float(cfg, "DELTA_PAPER_TRAJECTORY_TEMPERATURE", 0.7)
    continuation_temp = get_float(cfg, "DELTA_PAPER_CONTINUATION_TEMPERATURE", 0.7)
    fixed_token_temp = get_float(cfg, "DELTA_PAPER_FIXED_TOKEN_TEMPERATURE", 1.0)
    if traj_temp <= 0.0 or continuation_temp <= 0.0 or fixed_token_temp <= 0.0:
        raise ValueError("Paper-mode temperatures must all be > 0.")
    return (traj_temp, continuation_temp, fixed_token_temp)


def _validate_candidate_count(
    *,
    paper_mode: bool,
    num_candidate_tok: int,
    vocab_size: int | None = None,
) -> None:
    """Validate DELTA_NUM_CANDIDATE_TOKENS for active mode.

    In paper mode, candidate-token sampling is part of the method and therefore
    requires a strictly positive candidate count not exceeding vocab size.
    """
    if not paper_mode:
        return
    if num_candidate_tok <= 0:
        raise ValueError(
            "DELTA_NUM_CANDIDATE_TOKENS must be > 0 in paper z-first mode "
            "for build_counterfactual_dataset."
        )
    if vocab_size is not None and num_candidate_tok > vocab_size:
        raise ValueError(
            "DELTA_NUM_CANDIDATE_TOKENS exceeds tokenizer vocab size in "
            "paper z-first mode."
        )


def _build_generation_configs(
    *,
    max_length: int,
    paper_mode: bool,
    traj_temp: float,
    continuation_temp: float,
) -> tuple[GenerationConfig, GenerationConfig]:
    """Build generation configs for trajectory and continuation phases.

    Two generation passes are used:
    - trajectory generation from the prompt (defines sampled positions/prefixes);
    - continuation generation for forced-token contexts.
    """
    traj_cfg = GenerationConfig(
        max_new_tokens=max_length,
        do_sample=paper_mode,
        temperature=traj_temp,
    )
    cont_cfg = GenerationConfig(
        max_new_tokens=max_length,
        do_sample=paper_mode,
        temperature=continuation_temp,
    )
    return traj_cfg, cont_cfg


def _sample_tokens_from_logits(
    logits: torch.Tensor,
    *,
    k: int,
    temperature: float,
) -> list[int]:
    """Sample ``k`` unique token ids from next-token logits.

    Sampling is temperature-scaled and performed *without replacement*, then
    sorted to keep downstream processing stable/reproducible.
    """
    probs = torch.softmax(logits.to(torch.float32) / float(temperature), dim=-1)
    sampled = torch.multinomial(probs, num_samples=int(k), replacement=False)
    return sorted(int(x) for x in sampled.detach().cpu().tolist())


def _write_example_row(fp, row: CounterfactualExample) -> None:
    """Append one ``CounterfactualExample`` row to JSONL output."""
    fp.write(json.dumps(row.to_dict(), default=str) + "\n")


def _flush_examples_if_needed(fp, *, rows_since_flush: int, flush_every_rows: int) -> int:
    """Flush output file every ``flush_every_rows`` writes.

    Returns the updated in-memory counter (0 after flush).
    """
    if rows_since_flush >= flush_every_rows:
        fp.flush()
        return 0
    return rows_since_flush


def _materialize_rows_for_problem(
    *,
    problem_index: int,
    prob: dict,
    model,
    tokenizer,
    device: str,
    reward_mode: str,
    max_length: int,
    lambda_c: float,
    lambda_l: float,
    num_sampled_pos: int,
    num_candidate_tok: int,
    num_continuations: int,
    cont_batch_size: int,
    seed: int,
    paper_mode: bool,
    fixed_token_temp: float,
    gen_config_traj: GenerationConfig,
    gen_config_cont: GenerationConfig,
    vocab_size: int,
) -> list[CounterfactualExample]:
    """Materialize all counterfactual rows for one training problem.

    High-level procedure:
    1) Build prompt and sample one trajectory.
    2) Select positions from the trajectory.
    3) For each position, build candidate fixed tokens:
       - paper mode: sample from model next-token distribution;
       - legacy mode: uniform/random vocab sampling (or full vocab).
    4) For each (position, token) pair, force that token and generate
       ``num_continuations`` suffixes.
    5) Score each suffix and emit a ``CounterfactualExample`` row.
    """
    rows: list[CounterfactualExample] = []
    prompt_text = build_prompt(prob["problem"], prob)
    stop_strings = get_stop_strings_for_prompt(prompt_text, prob)
    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

    # Phase 1: sample one trajectory from the original prompt.
    with torch.no_grad():
        traj_generate_kwargs = build_hendrycks_generate_kwargs(
            tokenizer=tokenizer,
            problem=prob,
            input_ids=prompt_ids,
            stop_strings=stop_strings,
        )
        traj_outputs = model.generate(
            prompt_ids,
            generation_config=gen_config_traj,
            pad_token_id=tokenizer.pad_token_id,
            **traj_generate_kwargs,
        )
    gen_ids = traj_outputs[0, prompt_ids.shape[1] :]
    gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
    traj_len = int(gen_ids.shape[0])
    if traj_len <= 0:
        return rows

    # Per-problem deterministic RNG so worker execution order does not affect
    # which positions/tokens are sampled for a given problem index.
    rng = random.Random(seed * 1_000_003 + problem_index)
    if 0 < num_sampled_pos < traj_len:
        positions = sorted(rng.sample(range(traj_len), num_sampled_pos))
    else:
        positions = list(range(traj_len))

    # Build all (context, forced_token_id, position) triplets for this problem.
    row_contexts: list[tuple[torch.Tensor, int, int]] = []
    for pos in positions:
        context_ids = torch.cat([prompt_ids[0], gen_ids[:pos]])
        if paper_mode:
            # Paper z-first: choose candidate tokens from the model's
            # next-token distribution at this exact prefix.
            with torch.no_grad():
                logits = model(context_ids.unsqueeze(0)).logits[0, -1, :]
            sampled_tokens = _sample_tokens_from_logits(
                logits,
                k=int(num_candidate_tok),
                temperature=fixed_token_temp,
            )
        else:
            # Legacy path: choose candidates uniformly (or exhaust vocab).
            if 0 < num_candidate_tok < vocab_size:
                sampled_tokens = sorted(rng.sample(range(vocab_size), num_candidate_tok))
            else:
                sampled_tokens = list(range(vocab_size))
        for tok_id in sampled_tokens:
            row_contexts.append((context_ids, tok_id, pos))

    # Phase 2: batched continuation generation for forced-token rows.
    for chunk_start in range(0, len(row_contexts), cont_batch_size):
        chunk = row_contexts[chunk_start : chunk_start + cont_batch_size]
        if not chunk:
            continue
        max_row_len = max(ctx.shape[0] + 1 for ctx, _, _ in chunk)
        input_rows = []
        attn_rows = []
        for ctx, tok_id, _ in chunk:
            row = torch.cat([ctx, torch.tensor([tok_id], device=device, dtype=ctx.dtype)])
            pad_len = max_row_len - row.shape[0]
            if pad_len > 0:
                row = torch.cat(
                    [
                        torch.full((pad_len,), tokenizer.pad_token_id, device=device, dtype=row.dtype),
                        row,
                    ]
                )
                attn = torch.cat(
                    [
                        torch.zeros(pad_len, device=device, dtype=torch.long),
                        torch.ones(row.shape[0] - pad_len, device=device, dtype=torch.long),
                    ]
                )
            else:
                attn = torch.ones(row.shape[0], device=device, dtype=torch.long)
            input_rows.append(row)
            attn_rows.append(attn)
        input_ids = torch.stack(input_rows)
        attention_mask = torch.stack(attn_rows)

        # Repeat continuation sampling M times per (position, token).
        for _m in range(num_continuations):
            with torch.no_grad():
                cont_generate_kwargs = build_hendrycks_generate_kwargs(
                    tokenizer=tokenizer,
                    problem=prob,
                    input_ids=input_ids,
                    stop_strings=stop_strings,
                )
                continuations = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    generation_config=gen_config_cont,
                    pad_token_id=tokenizer.pad_token_id,
                    **cont_generate_kwargs,
                )

            # Convert sampled continuations into schema rows.
            for j, (_ctx, tok_id, pos) in enumerate(chunk):
                gen_part = continuations[j, input_ids.shape[1] :]
                gen_part = gen_part[gen_part != tokenizer.pad_token_id]
                suffix_ids = gen_part.detach().cpu().tolist()
                suffix_text = tokenizer.decode(suffix_ids, skip_special_tokens=True)
                length = int(len(suffix_ids))
                corrected = bool(
                    compute_correctness(
                        suffix_text,
                        prob["solution"],
                        problem=prob,
                    )
                )
                reward = float(
                    compute_reward(
                        suffix_text,
                        prob["solution"],
                        reward_mode,
                        max_length,
                        length,
                        lambda_c,
                        lambda_l,
                        problem=prob,
                    )
                )
                prompt_ids_list = prompt_ids[0].detach().cpu().tolist()
                prefix_ids = gen_ids[:pos].detach().cpu().tolist()
                sampled_token_text = tokenizer.decode([tok_id], skip_special_tokens=False)
                rows.append(
                    CounterfactualExample(
                        prompt_text=prompt_text,
                        prompt_token_ids=prompt_ids_list,
                        prefix_text=tokenizer.decode(prefix_ids, skip_special_tokens=False),
                        prefix_token_ids=prefix_ids,
                        sampled_token_text=sampled_token_text,
                        sampled_token_id=int(tok_id),
                        suffix_text=suffix_text,
                        suffix_token_ids=suffix_ids,
                        corrected=corrected,
                        length=length,
                        reward=reward,
                        reward_correctness_component=float(corrected),
                        reward_length_component=float(length) / float(max_length),
                    )
                )
    return rows


def _build_materialization_kwargs(
    *,
    reward_mode: str,
    max_length: int,
    lambda_c: float,
    lambda_l: float,
    num_sampled_pos: int,
    num_candidate_tok: int,
    num_continuations: int,
    cont_batch_size: int,
    seed: int,
    paper_mode: bool,
    fixed_token_temp: float,
    gen_config_traj: GenerationConfig,
    gen_config_cont: GenerationConfig,
    vocab_size: int,
) -> dict:
    """Bundle shared row-materialization kwargs for reuse by parent/workers."""
    return {
        "reward_mode": reward_mode,
        "max_length": max_length,
        "lambda_c": lambda_c,
        "lambda_l": lambda_l,
        "num_sampled_pos": num_sampled_pos,
        "num_candidate_tok": num_candidate_tok,
        "num_continuations": num_continuations,
        "cont_batch_size": cont_batch_size,
        "seed": seed,
        "paper_mode": paper_mode,
        "fixed_token_temp": fixed_token_temp,
        "gen_config_traj": gen_config_traj,
        "gen_config_cont": gen_config_cont,
        "vocab_size": vocab_size,
    }


def _worker_materialize_loop(
    *,
    task_queue,
    result_queue,
    device: str,
    model_name: str,
    trust_remote: bool,
    kwargs: dict,
    model_backend: str,
) -> None:
    """Worker process loop for distributed row materialization.

    Each worker owns one model instance on one device. It receives
    ``(problem_index, problem_dict)`` tasks and returns serialized row dicts via
    ``result_queue``. Any exception is reported as a structured ``("error",...)``
    payload so the parent can fail fast.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch.float16,
            device_map=device,
            backend=model_backend,
            tokenizer=tokenizer,
        )
        model.eval()
        while True:
            item = task_queue.get()
            if item is None:
                break
            problem_index, prob = item
            rows = _materialize_rows_for_problem(
                problem_index=problem_index,
                prob=prob,
                model=model,
                tokenizer=tokenizer,
                device=device,
                **kwargs,
            )
            result_queue.put(
                (
                    "ok",
                    int(problem_index),
                    [row.to_dict() for row in rows],
                )
            )
    except Exception as exc:
        result_queue.put(("error", -1, repr(exc)))


def _write_serialized_rows(
    fp,
    row_dicts: list[dict],
    *,
    count: int,
    rows_since_flush: int,
) -> tuple[int, int]:
    """Write already-serialized row dicts and update counters."""
    for row_dict in row_dicts:
        fp.write(json.dumps(row_dict, default=str) + "\n")
        count += 1
        rows_since_flush += 1
        rows_since_flush = _flush_examples_if_needed(
            fp,
            rows_since_flush=rows_since_flush,
            flush_every_rows=ONLINE_FLUSH_EVERY_ROWS,
        )
    return count, rows_since_flush


def _log_progress(
    *,
    completed_problems: int,
    total_problems: int,
    count_rows: int,
    every_problems: int = PROGRESS_LOG_EVERY_PROBLEMS,
) -> None:
    """Log coarse progress for long-running dataset materialization."""
    should_log = (
        completed_problems == total_problems
        or completed_problems == 1
        or completed_problems % every_problems == 0
    )
    if should_log:
        log.info(
            "build_counterfactual_dataset progress: problems=%d/%d rows_written=%d",
            completed_problems,
            total_problems,
            count_rows,
        )


def main() -> None:
    """Entry point for build_counterfactual_dataset artifact creation.

    Steps:
    - load and validate configuration;
    - resolve output directory and resume/overwrite policy;
    - load tokenizer/model config and generation settings;
    - materialize rows either single-process or multi-worker;
    - write dataset metadata + config/split snapshots.
    """
    cfg = load_config()
    validate_runtime_config(cfg)
    designation = get_designation(cfg)
    if designation not in {"build_counterfactual_dataset", "build-logz-dataset", "learn-deltas"}:
        raise ValueError(
            "build_counterfactual_dataset.py requires designation 'build_counterfactual_dataset' "
            "(or legacy 'build-logz-dataset') or 'learn-deltas' "
            "(for learn-deltas pipeline pre-step), "
            f"but config has {designation!r}."
        )

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    model_backend = get_model_backend(cfg)
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")

    tau = get_float(cfg, "DELTA_TAU", 1.0)
    reward_mode = get_reward_mode(cfg)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    num_sampled_pos = get_int(cfg, "DELTA_NUM_SAMPLED_POSITIONS", 2)
    num_candidate_tok = get_int(cfg, "DELTA_NUM_CANDIDATE_TOKENS", 0)
    num_continuations = get_int(cfg, "DELTA_NUM_CONTINUATIONS", 1)
    cont_batch_size = get_int(cfg, "DELTA_CONTINUATION_BATCH_SIZE", 8)
    seed = get_int(cfg, "DELTA_SEED", 42)
    pipeline_mode = get_delta_logz_pipeline_mode(cfg)
    paper_mode = pipeline_mode == "paper_z_first"
    traj_temp, continuation_temp, fixed_token_temp = _resolve_mode_temperatures(cfg, paper_mode)

    dataset_out_cfg = get_str(cfg, "DELTA_DATASET_OUTPUT_DIR", "")
    allow_overwrite = get_bool(cfg, "DELTA_DATASET_OVERWRITE", False)
    allow_resume = get_bool(cfg, "DELTA_DATASET_RESUME", True)

    out_dir = _normalize_output_dir(output_dir, dataset_out_cfg)
    examples_path = out_dir / "examples.jsonl"
    if examples_path.exists() and not allow_overwrite:
        if allow_resume:
            log.info("Dataset exists and resume is enabled; reusing existing dataset: %s", out_dir)
            return
        raise FileExistsError(
            f"Dataset already exists at {examples_path}. "
            "Enable DELTA_DATASET_OVERWRITE or DELTA_DATASET_RESUME."
        )
    if allow_overwrite and out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep Python/NumPy/PyTorch RNGs deterministic for reproducibility.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    problems = load_problems_from_yaml(split_yaml, "train")
    log.info("Loaded %d train problems for dataset materialization", len(problems))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size
    _validate_candidate_count(
        paper_mode=paper_mode,
        num_candidate_tok=num_candidate_tok,
        vocab_size=vocab_size,
    )
    gen_config_traj, gen_config_cont = _build_generation_configs(
        max_length=max_length,
        paper_mode=paper_mode,
        traj_temp=traj_temp,
        continuation_temp=continuation_temp,
    )

    use_worker_pool = get_build_logz_use_worker_pool(cfg)
    if use_worker_pool:
        log.info("build_counterfactual_dataset: auto multi-GPU worker mode enabled (devices=%s)", devices)
    else:
        log.info("build_counterfactual_dataset: single-process mode on device=%s", device)
    log.info("build_counterfactual_dataset: writing examples online to %s", examples_path)

    mat_kwargs = _build_materialization_kwargs(
        reward_mode=reward_mode,
        max_length=max_length,
        lambda_c=lambda_c,
        lambda_l=lambda_l,
        num_sampled_pos=num_sampled_pos,
        num_candidate_tok=num_candidate_tok,
        num_continuations=num_continuations,
        cont_batch_size=cont_batch_size,
        seed=seed,
        paper_mode=paper_mode,
        fixed_token_temp=fixed_token_temp,
        gen_config_traj=gen_config_traj,
        gen_config_cont=gen_config_cont,
        vocab_size=vocab_size,
    )

    # Running counters for output bookkeeping.
    count = 0
    rows_since_flush = 0
    examples_fp = examples_path.open("w", encoding="utf-8")
    try:
        if not use_worker_pool:
            model = load_causal_lm(
                model_name,
                trust_remote_code=trust_remote,
                torch_dtype=torch.float16,
                device_map=device,
                backend=model_backend,
                tokenizer=tokenizer,
            )
            model.eval()
            for i, prob in enumerate(problems):
                rows = _materialize_rows_for_problem(
                    problem_index=i,
                    prob=prob,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    **mat_kwargs,
                )
                for row in rows:
                    _write_example_row(examples_fp, row)
                    count += 1
                    rows_since_flush += 1
                    rows_since_flush = _flush_examples_if_needed(
                        examples_fp,
                        rows_since_flush=rows_since_flush,
                        flush_every_rows=ONLINE_FLUSH_EVERY_ROWS,
                    )
                _log_progress(
                    completed_problems=i + 1,
                    total_problems=len(problems),
                    count_rows=count,
                )
        else:
            ctx = mp.get_context("spawn")
            task_queue = ctx.Queue()
            result_queue = ctx.Queue()
            workers = []
            for dev in devices:
                p = ctx.Process(
                    target=_worker_materialize_loop,
                    kwargs={
                        "task_queue": task_queue,
                        "result_queue": result_queue,
                        "device": dev,
                        "model_name": model_name,
                        "trust_remote": trust_remote,
                        "kwargs": mat_kwargs,
                        "model_backend": model_backend,
                    },
                )
                p.start()
                workers.append(p)
            for i, prob in enumerate(problems):
                task_queue.put((i, prob))
            for _ in workers:
                task_queue.put(None)
            log.info(
                "build_counterfactual_dataset: dispatched %d problems to %d workers",
                len(problems),
                len(workers),
            )

            pending: dict[int, list[dict]] = {}
            next_idx = 0
            completed = 0
            for _ in range(len(problems)):
                status, idx, payload = result_queue.get()
                if status != "ok":
                    raise RuntimeError(f"Worker failed during build_counterfactual_dataset: {payload}")
                pending[int(idx)] = payload
                completed += 1
                while next_idx in pending:
                    row_dicts = pending.pop(next_idx)
                    count, rows_since_flush = _write_serialized_rows(
                        examples_fp,
                        row_dicts,
                        count=count,
                        rows_since_flush=rows_since_flush,
                    )
                    next_idx += 1
                _log_progress(
                    completed_problems=completed,
                    total_problems=len(problems),
                    count_rows=count,
                )
            for p in workers:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
    finally:
        examples_fp.flush()
        examples_fp.close()

    write_dataset_metadata(
        out_dir,
        metadata={
            "schema_version": SCHEMA_VERSION,
            "model_name": model_name,
            "tokenizer_name": model_name,
            "split_yaml": split_yaml,
            "subset": "train",
            "tau": tau,
            "reward_mode": reward_mode,
            "reward_lambda_correctness": lambda_c,
            "reward_lambda_length": lambda_l,
            "length_penalty_enabled": reward_mode == "correctness - length/max_length",
            "num_sampled_positions": num_sampled_pos,
            "num_candidate_tokens": num_candidate_tok,
            "num_continuations": num_continuations,
            "logz_pipeline_mode": pipeline_mode,
            "paper_mode_sampling_enabled": paper_mode,
            "trajectory_temperature": traj_temp,
            "continuation_temperature": continuation_temp,
            "fixed_token_temperature": fixed_token_temp if paper_mode else None,
            "max_length": max_length,
            "seed": seed,
            "num_rows": count,
        },
        examples_filename="examples.jsonl",
    )
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)
    with open(out_dir / "dataset_info.json", "w") as f:
        json.dump({"path": str(examples_path), "num_rows": count}, f, indent=2)
    print(str(out_dir))
    log.info("Saved counterfactual dataset with %d rows at %s", count, out_dir)


if __name__ == "__main__":
    main()

