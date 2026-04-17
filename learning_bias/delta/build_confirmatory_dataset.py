#!/usr/bin/env python3
"""Materialize a Q dataset: generated outputs + correctness on train split."""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import queue
import random
import signal
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import (
    get_confirmatory_store_explanation_only,
    get_bool,
    get_designation,
    get_devices,
    get_float,
    get_int,
    get_mc_force_explanation_then_answer,
    get_str,
    load_config,
    require_split_yaml_path,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from model_load_utils import load_causal_lm
from reward import compute_correctness
from response_format import extract_explanation_only, extract_final_answer_letter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

ONLINE_FLUSH_EVERY_ROWS = 256
PROGRESS_LOG_EVERY_PROBLEMS = 10
SCORER_TASK_QUEUE_MAXSIZE = 16
SCORER_TIMEOUT_SEC = 30
_HUMANEVAL_BENCHMARKS = {"humaneval", "humaneval_instruct", "humaneval_64"}


def _normalize_output_dir(base_out: str, configured: str, run_name: str) -> Path:
    if configured.strip():
        p = Path(configured)
        if not p.is_absolute():
            return (Path(base_out) / p).resolve()
        return p.resolve()
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_slug = run_name.strip() if run_name.strip() else stamp
    return (Path(base_out) / "q_datasets" / run_slug).resolve()


def _build_generation_config(max_length: int, temperature: float) -> GenerationConfig:
    if temperature <= 0.0:
        return GenerationConfig(max_new_tokens=max_length, do_sample=False, temperature=1.0)
    return GenerationConfig(max_new_tokens=max_length, do_sample=True, temperature=temperature)


def _write_rows_if_needed(fp, rows: list[dict], *, count: int, rows_since_flush: int) -> tuple[int, int]:
    for row in rows:
        fp.write(json.dumps(row, default=str) + "\n")
        count += 1
        rows_since_flush += 1
        if rows_since_flush >= ONLINE_FLUSH_EVERY_ROWS:
            fp.flush()
            rows_since_flush = 0
    return count, rows_since_flush


def _is_humaneval_problem(prob: dict) -> bool:
    return str(prob.get("benchmark", "")).lower() in _HUMANEVAL_BENCHMARKS


def _compute_correctness_with_timeout(
    *,
    generated_text: str,
    solution: str,
    problem: dict,
    timeout_sec: int = SCORER_TIMEOUT_SEC,
) -> bool:
    def _alarm_handler(_signum, _frame):
        raise TimeoutError(f"compute_correctness timed out after {timeout_sec}s")

    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(int(timeout_sec))
    try:
        return bool(compute_correctness(generated_text, solution, problem=problem))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def _score_rows_for_problem(*, prob: dict, rows: list[dict]) -> tuple[list[dict], int, int]:
    num_correct = 0
    num_score_errors = 0
    for row in rows:
        generated_text = str(row.get("generated_text_full", row.get("generated_text", "")))
        predicted_answer_letter = extract_final_answer_letter(generated_text, strict=True)
        row["predicted_answer_label"] = (
            f"({predicted_answer_letter})" if predicted_answer_letter is not None else None
        )
        try:
            is_correct = _compute_correctness_with_timeout(
                generated_text=generated_text,
                solution=prob["solution"],
                problem=prob,
            )
        except Exception as exc:
            log.warning(
                "Correctness scoring failed (problem_index=%s sample_id=%s): %s",
                row.get("problem_index"),
                row.get("sample_id"),
                exc,
            )
            is_correct = False
            num_score_errors += 1
        row["correctness"] = is_correct
        row["correct"] = is_correct
        if is_correct:
            num_correct += 1
    return rows, num_correct, num_score_errors


def _scorer_worker_loop(*, task_queue, result_queue) -> None:
    try:
        while True:
            item = task_queue.get()
            if item is None:
                break
            problem_index, prob, rows = item
            scored_rows, num_correct, num_score_errors = _score_rows_for_problem(prob=prob, rows=rows)
            result_queue.put(("ok", int(problem_index), scored_rows, int(num_correct), int(num_score_errors)))
    except Exception as exc:
        result_queue.put(("error", -1, repr(exc), 0, 0))


def _drain_scored_results_nonblocking(
    *,
    scorer_result_queue,
    pending_scored: dict[int, tuple[list[dict], int, int]],
) -> None:
    while True:
        try:
            status, idx, rows, num_correct, num_score_errors = scorer_result_queue.get_nowait()
        except queue.Empty:
            break
        if status != "ok":
            raise RuntimeError(f"Scorer worker failed during build_confirmatory_dataset: {rows}")
        pending_scored[int(idx)] = (rows, int(num_correct), int(num_score_errors))


def _log_progress(*, completed_problems: int, total_problems: int, count_rows: int) -> None:
    should_log = (
        completed_problems == total_problems
        or completed_problems == 1
        or completed_problems % PROGRESS_LOG_EVERY_PROBLEMS == 0
    )
    if should_log:
        log.info(
            "build_confirmatory_dataset progress: problems=%d/%d rows_written=%d",
            completed_problems,
            total_problems,
            count_rows,
        )


def _generate_rows_for_problem(
    *,
    problem_index: int,
    prob: dict,
    model,
    tokenizer,
    device: str,
    num_outputs_per_example: int,
    generation_batch_size: int,
    seed: int,
    gen_config: GenerationConfig,
    force_mc_explanation_then_answer: bool,
    confirmatory_store_explanation_only: bool,
) -> list[dict]:
    prompt_text = build_prompt(
        prob["problem"],
        prob,
        force_mc_explanation_then_answer=force_mc_explanation_then_answer,
    )
    stop_strings = get_stop_strings_for_prompt(prompt_text, prob)
    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

    out_rows: list[dict] = []
    for start in range(0, num_outputs_per_example, generation_batch_size):
        this_batch = min(generation_batch_size, num_outputs_per_example - start)
        input_ids = prompt_ids.repeat(this_batch, 1)
        attention_mask = torch.ones_like(input_ids)
        batch_seed = int(seed * 1_000_003 + problem_index * 97_409 + start)
        # Keep per-batch sampling deterministic without relying on the
        # `generator` kwarg, which is not accepted in some transformers versions.
        torch.manual_seed(batch_seed)
        if device.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=stop_strings,
                tokenizer=tokenizer,
            )
        prompt_len = input_ids.shape[1]
        for local_j in range(this_batch):
            sample_id = start + local_j
            gen_ids = outputs[local_j, prompt_len:]
            gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
            gen_token_ids = gen_ids.detach().cpu().tolist()
            generated_text_full = tokenizer.decode(gen_token_ids, skip_special_tokens=True)
            generated_text = (
                extract_explanation_only(generated_text_full)
                if confirmatory_store_explanation_only
                else generated_text_full
            )
            out_rows.append(
                {
                    "problem_index": int(prob.get("index", problem_index)),
                    "dataset_position": int(problem_index),
                    "sample_id": int(sample_id),
                    "prompt_text": prompt_text,
                    "generated_text": generated_text,
                    "generated_text_full": generated_text_full,
                    # Keep both key styles so downstream tools can consume this
                    # dataset without additional conversion.
                    "output_token_ids": gen_token_ids,
                    "generated_token_ids": gen_token_ids,
                    "generated_num_tokens": int(len(gen_token_ids)),
                    "solution": prob["solution"],
                    "benchmark": prob.get("benchmark"),
                    "hf_split": prob.get("hf_split"),
                    "subject": prob.get("subject"),
                    "level": prob.get("level"),
                }
            )
    return out_rows


def _worker_loop(
    *,
    task_queue,
    result_queue,
    device: str,
    model_name: str,
    trust_remote: bool,
    num_outputs_per_example: int,
    generation_batch_size: int,
    seed: int,
    gen_config: GenerationConfig,
    force_mc_explanation_then_answer: bool,
    confirmatory_store_explanation_only: bool,
) -> None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch.float16,
            device_map=device,
        )
        model.eval()
        while True:
            item = task_queue.get()
            if item is None:
                break
            problem_index, prob = item
            rows = _generate_rows_for_problem(
                problem_index=int(problem_index),
                prob=prob,
                model=model,
                tokenizer=tokenizer,
                device=device,
                num_outputs_per_example=num_outputs_per_example,
                generation_batch_size=generation_batch_size,
                seed=seed,
                gen_config=gen_config,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                confirmatory_store_explanation_only=confirmatory_store_explanation_only,
            )
            result_queue.put(("ok", int(problem_index), rows))
    except Exception as exc:
        result_queue.put(("error", -1, repr(exc)))


def main() -> None:
    cfg = load_config()
    designation = get_designation(cfg)
    if designation not in {"build_confirmatory_dataset", "build-q-dataset", "build_q_dataset"}:
        raise ValueError(
            "build_confirmatory_dataset.py requires designation 'build_confirmatory_dataset' "
            "(or legacy 'build_q_dataset'/'build-q-dataset'), "
            f"but config has {designation!r}."
        )

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    run_name = get_str(cfg, "RUN_NAME", "")
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    num_outputs_per_example = get_int(cfg, "DELTA_NUM_OUTPUTS_PER_EXAMPLE", 1)
    temperature = get_float(cfg, "TEMPERATURE", 1.0)
    generation_batch_size = get_int(cfg, "Q_DATASET_BATCH_SIZE", 8)
    q_dataset_output_dir = get_str(cfg, "Q_DATASET_OUTPUT_DIR", "")
    allow_overwrite = get_bool(cfg, "Q_DATASET_OVERWRITE", False)
    allow_resume = get_bool(cfg, "Q_DATASET_RESUME", True)
    seed = get_int(cfg, "DELTA_SEED", 42)
    num_epochs = get_int(cfg, "DELTA_NUM_EPOCHS", 1)
    resume_path = get_str(cfg, "DELTA_RESUME_PATH", "")
    resume_run_dir = get_str(cfg, "RESUME_RUN_DIR", "")
    force_mc_explanation_then_answer = get_mc_force_explanation_then_answer(cfg)
    confirmatory_store_explanation_only = get_confirmatory_store_explanation_only(cfg)

    if num_outputs_per_example <= 0:
        raise ValueError("DELTA_NUM_OUTPUTS_PER_EXAMPLE must be > 0")
    if generation_batch_size <= 0:
        raise ValueError("Q_DATASET_BATCH_SIZE must be > 0")

    out_dir = _normalize_output_dir(output_dir, q_dataset_output_dir, run_name)
    outputs_path = out_dir / "outputs.jsonl"
    if outputs_path.exists() and not allow_overwrite:
        if allow_resume:
            log.info("Q dataset exists and resume is enabled; reusing existing dataset: %s", out_dir)
            print(str(out_dir))
            return
        raise FileExistsError(
            f"Q dataset already exists at {outputs_path}. Enable Q_DATASET_OVERWRITE or Q_DATASET_RESUME."
        )
    if allow_overwrite and out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    problems = load_problems_from_yaml(split_yaml, "train")
    log.info("Loaded %d train problems for build_confirmatory_dataset", len(problems))

    gen_config = _build_generation_config(max_length=max_length, temperature=temperature)
    use_worker_pool = len(devices) > 1 and all(d.startswith("cuda:") for d in devices)
    configured_scorer_workers = get_int(cfg, "Q_DATASET_SCORER_WORKERS", 0)
    has_humaneval = any(_is_humaneval_problem(p) for p in problems)
    scorer_workers = configured_scorer_workers if configured_scorer_workers > 0 else (1 if has_humaneval else 0)
    if use_worker_pool:
        log.info("build_confirmatory_dataset: multi-GPU worker mode enabled (devices=%s)", devices)
    else:
        log.info("build_confirmatory_dataset: single-process mode on device=%s", device)
    if scorer_workers > 0:
        log.info(
            "build_confirmatory_dataset: decoupled correctness scoring enabled (workers=%d)",
            scorer_workers,
        )
    else:
        log.info("build_confirmatory_dataset: correctness scoring in main process")
    log.info("build_confirmatory_dataset: writing outputs online to %s", outputs_path)

    total_rows = 0
    total_correct = 0
    total_score_errors = 0
    rows_since_flush = 0
    outputs_fp = outputs_path.open("w", encoding="utf-8")
    try:
        if not use_worker_pool:
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            model = load_causal_lm(
                model_name,
                trust_remote_code=trust_remote,
                torch_dtype=torch.float16,
                device_map=device,
            )
            model.eval()
            for i, prob in enumerate(problems):
                rows = _generate_rows_for_problem(
                    problem_index=i,
                    prob=prob,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    num_outputs_per_example=num_outputs_per_example,
                    generation_batch_size=generation_batch_size,
                    seed=seed,
                    gen_config=gen_config,
                    force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                    confirmatory_store_explanation_only=confirmatory_store_explanation_only,
                )
                rows, num_correct, num_score_errors = _score_rows_for_problem(prob=prob, rows=rows)
                total_rows, rows_since_flush = _write_rows_if_needed(
                    outputs_fp,
                    rows,
                    count=total_rows,
                    rows_since_flush=rows_since_flush,
                )
                total_correct += num_correct
                total_score_errors += num_score_errors
                _log_progress(
                    completed_problems=i + 1,
                    total_problems=len(problems),
                    count_rows=total_rows,
                )
        else:
            ctx = mp.get_context("spawn")
            task_queue = ctx.Queue()
            result_queue = ctx.Queue()
            workers = []
            for dev in devices:
                p = ctx.Process(
                    target=_worker_loop,
                    kwargs={
                        "task_queue": task_queue,
                        "result_queue": result_queue,
                        "device": dev,
                        "model_name": model_name,
                        "trust_remote": trust_remote,
                        "num_outputs_per_example": num_outputs_per_example,
                        "generation_batch_size": generation_batch_size,
                        "seed": seed,
                        "gen_config": gen_config,
                        "force_mc_explanation_then_answer": force_mc_explanation_then_answer,
                        "confirmatory_store_explanation_only": confirmatory_store_explanation_only,
                    },
                )
                p.start()
                workers.append(p)
            for i, prob in enumerate(problems):
                task_queue.put((i, prob))
            for _ in workers:
                task_queue.put(None)
            log.info(
                "build_confirmatory_dataset: dispatched %d problems to %d workers",
                len(problems),
                len(workers),
            )

            scorer_ctx = None
            scorer_task_queue = None
            scorer_result_queue = None
            scorer_procs: list[mp.Process] = []
            if scorer_workers > 0:
                scorer_ctx = mp.get_context("spawn")
                scorer_task_queue = scorer_ctx.Queue(maxsize=SCORER_TASK_QUEUE_MAXSIZE)
                # Keep result queue unbounded to avoid circular backpressure
                # deadlocks when task and result queues can both fill.
                scorer_result_queue = scorer_ctx.Queue()
                for _ in range(scorer_workers):
                    p = scorer_ctx.Process(
                        target=_scorer_worker_loop,
                        kwargs={
                            "task_queue": scorer_task_queue,
                            "result_queue": scorer_result_queue,
                        },
                    )
                    p.start()
                    scorer_procs.append(p)

            pending_generated: dict[int, list[dict]] = {}
            pending_scored: dict[int, tuple[list[dict], int, int]] = {}
            next_idx_to_score = 0
            next_idx = 0
            completed = 0
            for _ in range(len(problems)):
                status, idx, payload = result_queue.get()
                if status != "ok":
                    raise RuntimeError(f"Worker failed during build_confirmatory_dataset: {payload}")
                pending_generated[int(idx)] = payload
                completed += 1

                while next_idx_to_score in pending_generated:
                    rows = pending_generated.pop(next_idx_to_score)
                    if scorer_workers > 0:
                        scorer_task_queue.put((next_idx_to_score, problems[next_idx_to_score], rows))
                    else:
                        scored_rows, num_correct, num_score_errors = _score_rows_for_problem(
                            prob=problems[next_idx_to_score],
                            rows=rows,
                        )
                        pending_scored[next_idx_to_score] = (scored_rows, num_correct, num_score_errors)
                    next_idx_to_score += 1

                if scorer_workers > 0:
                    _drain_scored_results_nonblocking(
                        scorer_result_queue=scorer_result_queue,
                        pending_scored=pending_scored,
                    )

                while next_idx in pending_scored:
                    rows, num_correct, num_score_errors = pending_scored.pop(next_idx)
                    total_rows, rows_since_flush = _write_rows_if_needed(
                        outputs_fp,
                        rows,
                        count=total_rows,
                        rows_since_flush=rows_since_flush,
                    )
                    total_correct += num_correct
                    total_score_errors += num_score_errors
                    next_idx += 1
                _log_progress(
                    completed_problems=completed,
                    total_problems=len(problems),
                    count_rows=total_rows,
                )

            if scorer_workers > 0:
                for _ in scorer_procs:
                    scorer_task_queue.put(None)
                while next_idx < len(problems):
                    status, idx, rows, num_correct, num_score_errors = scorer_result_queue.get()
                    if status != "ok":
                        raise RuntimeError(f"Scorer worker failed during build_confirmatory_dataset: {rows}")
                    pending_scored[int(idx)] = (rows, int(num_correct), int(num_score_errors))
                    while next_idx in pending_scored:
                        rows, num_correct, num_score_errors = pending_scored.pop(next_idx)
                        total_rows, rows_since_flush = _write_rows_if_needed(
                            outputs_fp,
                            rows,
                            count=total_rows,
                            rows_since_flush=rows_since_flush,
                        )
                        total_correct += num_correct
                        total_score_errors += num_score_errors
                        next_idx += 1
                for p in scorer_procs:
                    p.join(timeout=5.0)
                    if p.is_alive():
                        p.terminate()

            for p in workers:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
    finally:
        outputs_fp.flush()
        outputs_fp.close()

    total_examples = len(problems)
    expected_rows = total_examples * num_outputs_per_example
    if total_rows != expected_rows:
        raise RuntimeError(
            "build_confirmatory_dataset row-count invariant failed: "
            f"expected {expected_rows} rows ({total_examples} * {num_outputs_per_example}) "
            f"but wrote {total_rows}."
        )
    correctness = float(total_correct / max(total_rows, 1))

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "designation": "build_confirmatory_dataset",
                "model_name": model_name,
                "devices": devices,
                "split_yaml": split_yaml,
                "subset": "train",
                "run_name": run_name,
                "resume_run_dir": resume_run_dir,
                "max_length": max_length,
                "num_outputs_per_example": num_outputs_per_example,
                "temperature": temperature,
                "seed": seed,
                "delta_num_epochs": num_epochs,
                "delta_resume_path": resume_path,
                "q_dataset_batch_size": generation_batch_size,
                "mc_force_explanation_then_answer": force_mc_explanation_then_answer,
                "confirmatory_store_explanation_only": confirmatory_store_explanation_only,
                "num_examples": total_examples,
                "expected_num_rows": expected_rows,
                "num_rows": total_rows,
                "num_correct": total_correct,
                "correctness": correctness,
                "q_dataset_scorer_workers": int(scorer_workers),
                "num_scoring_errors": int(total_score_errors),
            },
            f,
            indent=2,
        )

    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)
    with open(out_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "path": str(outputs_path),
                "num_examples": total_examples,
                "expected_num_rows": expected_rows,
                "num_rows": total_rows,
                "num_correct": total_correct,
                "correctness": correctness,
                "q_dataset_scorer_workers": int(scorer_workers),
                "num_scoring_errors": int(total_score_errors),
            },
            f,
            indent=2,
        )

    print(str(out_dir))
    log.info(
        "Saved q dataset with %d rows (%d correct, %.4f correctness) at %s",
        total_rows,
        total_correct,
        correctness,
        out_dir,
    )


if __name__ == "__main__":
    main()
