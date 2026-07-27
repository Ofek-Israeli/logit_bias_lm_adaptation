#!/usr/bin/env python3
"""Materialize a confirmatory dataset: generated outputs + correctness on train split."""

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
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from config_loader import (
    get_apply_chat_template,
    get_math_scorer,
    get_model_backend,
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
    validate_runtime_config,
)
from dataset_subset import load_problems_from_yaml
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from hendrycks_stop import build_hendrycks_generate_kwargs
from model_load_utils import load_causal_lm
from prompt_encoding import (
    chat_template_eos_token_ids,
    chat_template_stop_strings,
    encode_prompt_ids,
    special_tokens_for,
)
from reinforce_common import BiasLogitsProcessor
from reward import compute_correctness
from response_format import extract_explanation_only, extract_final_answer_letter
from transform_bias_by_cluster_visits import load_bias_vector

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


def _resolve_output_jsonl_path(
    *,
    base_out: str,
    configured_output_dir: str,
    configured_output_jsonl_path: str,
    run_name: str,
) -> tuple[Path, Path]:
    if configured_output_jsonl_path.strip():
        p = Path(configured_output_jsonl_path)
        if not p.is_absolute():
            p = Path(base_out) / p
        outputs_path = p.resolve()
        return outputs_path.parent, outputs_path

    out_dir = _normalize_output_dir(base_out, configured_output_dir, run_name)
    return out_dir, out_dir / "outputs.jsonl"


def _build_generation_config(max_length: int, temperature: float) -> GenerationConfig:
    if temperature <= 0.0:
        return GenerationConfig(max_new_tokens=max_length, do_sample=False, temperature=1.0)
    return GenerationConfig(max_new_tokens=max_length, do_sample=True, temperature=temperature)


def _load_bias_tensor(bias_pt_path: str, device: str) -> torch.Tensor | None:
    """Load an optional decode-time logit bias vector onto ``device``.

    Returns None when no path is configured. The vector is loaded as a 1D
    float tensor; zero-padding to vocab size is handled by BiasLogitsProcessor.
    """
    if not bias_pt_path.strip():
        return None
    bias_np = load_bias_vector(bias_pt_path)
    if bias_np.ndim != 1:
        raise ValueError(f"Confirmatory-dataset bias vector must be 1D, got shape={bias_np.shape}")
    return torch.from_numpy(np.ascontiguousarray(bias_np)).to(torch.float32).to(device)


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
    math_scorer: str,
    timeout_sec: int = SCORER_TIMEOUT_SEC,
) -> bool:
    def _alarm_handler(_signum, _frame):
        raise TimeoutError(f"compute_correctness timed out after {timeout_sec}s")

    prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(int(timeout_sec))
    try:
        return bool(
            compute_correctness(
                generated_text, solution, problem=problem, math_scorer=math_scorer
            )
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def _score_rows_for_problem(
    *, prob: dict, rows: list[dict], math_scorer: str
) -> tuple[list[dict], int, int]:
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
                math_scorer=math_scorer,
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
        row["math_scorer"] = math_scorer
        if is_correct:
            num_correct += 1
    return rows, num_correct, num_score_errors


def _scorer_worker_loop(*, task_queue, result_queue, math_scorer: str) -> None:
    try:
        while True:
            item = task_queue.get()
            if item is None:
                break
            problem_index, prob, rows = item
            scored_rows, num_correct, num_score_errors = _score_rows_for_problem(
                prob=prob, rows=rows, math_scorer=math_scorer
            )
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
            raise RuntimeError(f"Scorer worker failed during confirmatory-dataset: {rows}")
        pending_scored[int(idx)] = (rows, int(num_correct), int(num_score_errors))


def _log_progress(*, completed_problems: int, total_problems: int, count_rows: int) -> None:
    should_log = (
        completed_problems == total_problems
        or completed_problems == 1
        or completed_problems % PROGRESS_LOG_EVERY_PROBLEMS == 0
    )
    if should_log:
        log.info(
            "confirmatory-dataset progress: problems=%d/%d rows_written=%d",
            completed_problems,
            total_problems,
            count_rows,
        )


def _collect_existing_problem_samples(outputs_path: Path) -> tuple[dict[int, set[int]], int]:
    present: dict[int, set[int]] = {}
    total_rows = 0
    with outputs_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in existing dataset at line {line_no}: {outputs_path}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in existing dataset at line {line_no}: {outputs_path}")
            if "problem_index" not in obj or "sample_id" not in obj:
                raise ValueError(
                    f"Existing dataset row must contain problem_index and sample_id at line {line_no}: {outputs_path}"
                )
            problem_index = int(obj["problem_index"])
            sample_id = int(obj["sample_id"])
            present.setdefault(problem_index, set()).add(sample_id)
            total_rows += 1
    return present, total_rows


def _build_generation_tasks(
    *,
    problems: list[dict],
    num_outputs_per_example: int,
    present_problem_to_samples: dict[int, set[int]],
) -> tuple[list[tuple[int, dict, list[int]]], int]:
    expected_sample_ids = set(range(num_outputs_per_example))
    tasks: list[tuple[int, dict, list[int]]] = []
    total_missing_rows = 0
    for dataset_position, prob in enumerate(problems):
        problem_index = int(prob.get("index", dataset_position))
        present = present_problem_to_samples.get(problem_index, set())
        missing = sorted(expected_sample_ids - present)
        if missing:
            tasks.append((dataset_position, prob, missing))
            total_missing_rows += len(missing)
    return tasks, total_missing_rows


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
    apply_chat_template: bool,
    sample_ids_to_generate: list[int] | None = None,
    bias: torch.Tensor | None = None,
) -> list[dict]:
    prompt_text = build_prompt(
        prob["problem"],
        prob,
        force_mc_explanation_then_answer=force_mc_explanation_then_answer,
    )
    stop_strings = get_stop_strings_for_prompt(prompt_text, prob)
    if apply_chat_template:
        # Chat models end a turn with a special token, not the harness stop
        # strings; halt on the model's eos and the decoded turn-end marker.
        eos_ids = chat_template_eos_token_ids(tokenizer, model)
        if eos_ids:
            gen_config.eos_token_id = eos_ids
        stop_strings = list(stop_strings) + [
            s for s in chat_template_stop_strings(tokenizer, model) if s not in stop_strings
        ]
    # Route generation-time tokenization through the shared helper so the prompt
    # prefix (including any leading BOS or chat-template headers) is byte-identical
    # to the propensity / log-prob scoring passes in ips_matrix.py and
    # logprob_shift.py. apply_chat_template must match across all three.
    prompt_token_ids = encode_prompt_ids(
        tokenizer, prompt_text, apply_chat_template=apply_chat_template
    )
    prompt_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)

    # Provenance for the scoring guard: the vLLM backend returns completions as
    # text and re-encodes them, so those ids are not guaranteed to be the tokens
    # actually sampled (decode->encode is lossy). Bias generation sets a logits
    # processor, which forces the HF path (exact ids) even under the vLLM backend.
    used_vllm_path = (getattr(model, "_vllm_client", None) is not None) and (bias is None)
    exact_token_ids = not used_vllm_path
    generation_backend = "vllm" if used_vllm_path else "transformers"

    requested_sample_ids = (
        sorted(set(int(x) for x in sample_ids_to_generate))
        if sample_ids_to_generate is not None
        else list(range(num_outputs_per_example))
    )

    out_rows: list[dict] = []
    for start_idx in range(0, len(requested_sample_ids), generation_batch_size):
        batch_sample_ids = requested_sample_ids[start_idx : start_idx + generation_batch_size]
        this_batch = len(batch_sample_ids)
        input_ids = prompt_ids.repeat(this_batch, 1)
        attention_mask = torch.ones_like(input_ids)
        batch_seed = int(seed * 1_000_003 + problem_index * 97_409 + int(batch_sample_ids[0]))
        # Keep per-batch sampling deterministic without relying on the
        # `generator` kwarg, which is not accepted in some transformers versions.
        torch.manual_seed(batch_seed)
        if device.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)
        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=prob,
                input_ids=input_ids,
                stop_strings=stop_strings,
            )
            if bias is not None:
                extra_generate_kwargs["logits_processor"] = [BiasLogitsProcessor(bias)]
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )
        prompt_len = input_ids.shape[1]
        for local_j in range(this_batch):
            sample_id = int(batch_sample_ids[local_j])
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
                    "example_idx": int(prob.get("index", problem_index)),
                    "dataset_position": int(problem_index),
                    "sample_id": int(sample_id),
                    "prompt_text": prompt_text,
                    "generated_text": generated_text,
                    "generated_text_full": generated_text_full,
                    # Recorded so scoring passes can assert their re-tokenization
                    # of prompt_text matches the prefix used at generation time.
                    "prompt_num_tokens": int(len(prompt_token_ids)),
                    # Records whether the chat template was applied so scoring can
                    # fail loudly on a template mismatch (mirrors prompt_num_tokens).
                    "apply_chat_template": bool(apply_chat_template),
                    # Whether output_token_ids are the exact sampled tokens (True)
                    # or re-encoded from text (False, vLLM path). The propensity /
                    # log-prob scoring passes reject exact_token_ids=False because
                    # pi_0 would be estimated for tokens that were never sampled.
                    "exact_token_ids": bool(exact_token_ids),
                    "generation_backend": generation_backend,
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
    apply_chat_template: bool,
    model_backend: str,
    bias_pt_path: str,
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
            backend=model_backend,
            tokenizer=tokenizer,
        )
        model.eval()
        bias = _load_bias_tensor(bias_pt_path, device)
        while True:
            item = task_queue.get()
            if item is None:
                break
            task_idx, problem_index, prob, sample_ids_to_generate = item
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
                apply_chat_template=apply_chat_template,
                sample_ids_to_generate=sample_ids_to_generate,
                bias=bias,
            )
            result_queue.put(("ok", int(task_idx), rows))
    except Exception as exc:
        result_queue.put(("error", -1, repr(exc)))


def main() -> None:
    cfg = load_config()
    validate_runtime_config(cfg)
    designation = get_designation(cfg)
    if designation != "confirmatory-dataset":
        raise ValueError(
            "confirmatory_dataset.py requires designation 'confirmatory-dataset', "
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
    generation_batch_size = get_int(cfg, "CONFIRMATORY_DATASET_BATCH_SIZE", 8)
    q_dataset_output_dir = get_str(cfg, "CONFIRMATORY_DATASET_OUTPUT_DIR", "")
    q_dataset_output_jsonl_path = get_str(cfg, "CONFIRMATORY_DATASET_OUTPUT_JSONL_PATH", "")
    bias_pt_path = get_str(cfg, "CONFIRMATORY_DATASET_BIAS_PT_PATH", "")
    allow_overwrite = get_bool(cfg, "CONFIRMATORY_DATASET_OVERWRITE", False)
    allow_resume = get_bool(cfg, "CONFIRMATORY_DATASET_RESUME", True)
    seed = get_int(cfg, "DELTA_SEED", 42)
    num_epochs = get_int(cfg, "DELTA_NUM_EPOCHS", 1)
    resume_path = get_str(cfg, "DELTA_RESUME_PATH", "")
    resume_run_dir = get_str(cfg, "RESUME_RUN_DIR", "")
    force_mc_explanation_then_answer = get_mc_force_explanation_then_answer(cfg)
    confirmatory_store_explanation_only = get_confirmatory_store_explanation_only(cfg)
    apply_chat_template = get_apply_chat_template(cfg)
    math_scorer = get_math_scorer(cfg)
    model_backend = get_model_backend(cfg)

    if num_outputs_per_example <= 0:
        raise ValueError("DELTA_NUM_OUTPUTS_PER_EXAMPLE must be > 0")
    if generation_batch_size <= 0:
        raise ValueError("CONFIRMATORY_DATASET_BATCH_SIZE must be > 0")

    out_dir, outputs_path = _resolve_output_jsonl_path(
        base_out=output_dir,
        configured_output_dir=q_dataset_output_dir,
        configured_output_jsonl_path=q_dataset_output_jsonl_path,
        run_name=run_name,
    )
    existing_problem_to_samples: dict[int, set[int]] = {}
    existing_rows = 0
    if outputs_path.exists():
        if allow_overwrite:
            outputs_path.unlink()
        elif allow_resume:
            existing_problem_to_samples, existing_rows = _collect_existing_problem_samples(outputs_path)
            log.info(
                "confirmatory-dataset: found existing JSONL (%d rows, %d problem groups) at %s",
                existing_rows,
                len(existing_problem_to_samples),
                outputs_path,
            )
        else:
            raise FileExistsError(
                f"Confirmatory dataset already exists at {outputs_path}. "
                f"Enable CONFIRMATORY_DATASET_OVERWRITE or CONFIRMATORY_DATASET_RESUME."
            )

    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    problems = load_problems_from_yaml(split_yaml, "train")
    log.info("Loaded %d train problems for confirmatory-dataset", len(problems))
    generation_tasks, missing_rows_before = _build_generation_tasks(
        problems=problems,
        num_outputs_per_example=num_outputs_per_example,
        present_problem_to_samples=existing_problem_to_samples,
    )
    if not generation_tasks:
        log.info("confirmatory-dataset: no missing rows; dataset already complete.")
        print(str(out_dir))
        return

    gen_config = _build_generation_config(max_length=max_length, temperature=temperature)
    use_worker_pool = len(devices) > 1 and all(d.startswith("cuda:") for d in devices)
    configured_scorer_workers = get_int(cfg, "CONFIRMATORY_DATASET_SCORER_WORKERS", 0)
    has_humaneval = any(_is_humaneval_problem(p) for p in problems)
    scorer_workers = configured_scorer_workers if configured_scorer_workers > 0 else (1 if has_humaneval else 0)
    if use_worker_pool:
        log.info("confirmatory-dataset: multi-GPU worker mode enabled (devices=%s)", devices)
    else:
        log.info("confirmatory-dataset: single-process mode on device=%s", device)
    if scorer_workers > 0:
        log.info(
            "confirmatory-dataset: decoupled correctness scoring enabled (workers=%d)",
            scorer_workers,
        )
    else:
        log.info("confirmatory-dataset: correctness scoring in main process")
    log.info("confirmatory-dataset: writing outputs online to %s", outputs_path)
    if bias_pt_path.strip():
        log.info("confirmatory-dataset: applying decode-time logit bias from %s", bias_pt_path)
    else:
        log.info("confirmatory-dataset: no decode-time logit bias (unbiased generation)")

    total_rows = int(existing_rows)
    rows_written_this_run = 0
    total_correct = 0
    total_score_errors = 0
    rows_since_flush = 0
    outputs_fp = outputs_path.open("a", encoding="utf-8")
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
                backend=model_backend,
                tokenizer=tokenizer,
            )
            model.eval()
            bias = _load_bias_tensor(bias_pt_path, device)
            for completed_idx, (i, prob, sample_ids_to_generate) in enumerate(generation_tasks, start=1):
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
                    apply_chat_template=apply_chat_template,
                    sample_ids_to_generate=sample_ids_to_generate,
                    bias=bias,
                )
                rows, num_correct, num_score_errors = _score_rows_for_problem(
                    prob=prob, rows=rows, math_scorer=math_scorer
                )
                rows_written_this_run += len(rows)
                total_rows, rows_since_flush = _write_rows_if_needed(
                    outputs_fp,
                    rows,
                    count=total_rows,
                    rows_since_flush=rows_since_flush,
                )
                total_correct += num_correct
                total_score_errors += num_score_errors
                _log_progress(
                    completed_problems=completed_idx,
                    total_problems=len(generation_tasks),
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
                        "apply_chat_template": apply_chat_template,
                        "model_backend": model_backend,
                        "bias_pt_path": bias_pt_path,
                    },
                )
                p.start()
                workers.append(p)
            for task_idx, (i, prob, sample_ids_to_generate) in enumerate(generation_tasks):
                task_queue.put((task_idx, i, prob, sample_ids_to_generate))
            for _ in workers:
                task_queue.put(None)
            log.info(
                "confirmatory-dataset: dispatched %d problems to %d workers",
                len(generation_tasks),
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
                            "math_scorer": math_scorer,
                        },
                    )
                    p.start()
                    scorer_procs.append(p)

            pending_generated: dict[int, list[dict]] = {}
            pending_scored: dict[int, tuple[list[dict], int, int]] = {}
            next_idx_to_score = 0
            next_idx = 0
            completed = 0
            for _ in range(len(generation_tasks)):
                status, idx, payload = result_queue.get()
                if status != "ok":
                    raise RuntimeError(f"Worker failed during confirmatory-dataset: {payload}")
                pending_generated[int(idx)] = payload
                completed += 1

                while next_idx_to_score in pending_generated:
                    rows = pending_generated.pop(next_idx_to_score)
                    if scorer_workers > 0:
                        scorer_task_queue.put((next_idx_to_score, generation_tasks[next_idx_to_score][1], rows))
                    else:
                        scored_rows, num_correct, num_score_errors = _score_rows_for_problem(
                            prob=generation_tasks[next_idx_to_score][1],
                            rows=rows,
                            math_scorer=math_scorer,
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
                    rows_written_this_run += len(rows)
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
                    total_problems=len(generation_tasks),
                    count_rows=total_rows,
                )

            if scorer_workers > 0:
                for _ in scorer_procs:
                    scorer_task_queue.put(None)
                while next_idx < len(generation_tasks):
                    status, idx, rows, num_correct, num_score_errors = scorer_result_queue.get()
                    if status != "ok":
                        raise RuntimeError(f"Scorer worker failed during confirmatory-dataset: {rows}")
                    pending_scored[int(idx)] = (rows, int(num_correct), int(num_score_errors))
                    while next_idx in pending_scored:
                        rows, num_correct, num_score_errors = pending_scored.pop(next_idx)
                        rows_written_this_run += len(rows)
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
    if total_rows < expected_rows:
        raise RuntimeError(
            "confirmatory-dataset row-count invariant failed: "
            f"expected at least {expected_rows} rows ({total_examples} * {num_outputs_per_example}) "
            f"but found {total_rows}."
        )
    correctness = float(total_correct / max(total_rows, 1))

    # Best-effort provenance: record which tokenizer produced the prompt ids so a
    # later scoring pass can confirm it re-tokenizes with the same one. Loading is
    # cache-backed (workers already fetched it) and must never break a finished run.
    try:
        _meta_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
        tokenizer_class = type(_meta_tokenizer).__name__
    except Exception:  # noqa: BLE001 - provenance only
        tokenizer_class = None

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "designation": "confirmatory-dataset",
                "model_name": model_name,
                "model_name_or_path": model_name,
                "apply_chat_template": bool(apply_chat_template),
                "prompt_add_special_tokens": bool(special_tokens_for(apply_chat_template)),
                # MATH answer-extraction variant behind `correct`/`correctness`.
                # "flex" is not comparable to published lm-eval numbers.
                "math_scorer": math_scorer,
                # Configured generation backend. vLLM rollouts record
                # exact_token_ids=False per row (completions are re-encoded from
                # text) and are rejected by the propensity/log-prob scoring guard.
                "model_backend": model_backend,
                "tokenizer_class": tokenizer_class,
                "devices": devices,
                "split_yaml": split_yaml,
                "subset": "train",
                "run_name": run_name,
                "resume_run_dir": resume_run_dir,
                "max_length": max_length,
                "num_outputs_per_example": num_outputs_per_example,
                "rows_missing_before_resume": int(missing_rows_before),
                "rows_existing_before_resume": int(existing_rows),
                "rows_written_this_run": int(rows_written_this_run),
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
                "bias_pt_path": bias_pt_path or None,
                "biased_generation": bool(bias_pt_path.strip()),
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
                "bias_pt_path": bias_pt_path or None,
                "biased_generation": bool(bias_pt_path.strip()),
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
