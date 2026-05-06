#!/usr/bin/env python3
"""Evaluate one closed-form checkpoint with selectable heads and modes."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonlines
import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_bool,
    get_mc_force_explanation_then_answer,
    get_mc_strict_final_answer_parsing,
    get_devices,
    get_float,
    get_int,
    get_model_backend,
    get_reward_mode,
    get_str,
    load_config,
    require_designation,
    require_split_yaml_path,
    validate_runtime_config,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from minerva_prompt import build_prompt, get_stop_strings_for_prompt
from model_load_utils import load_causal_lm, load_openai_compatible_client
from reinforce_common import center_delta
from reward import compute_correctness, compute_reward
from val_evaluator import evaluate_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

def _write_predictions(predictions: list[dict], path: Path) -> None:
    with jsonlines.open(str(path), mode="w") as w:
        for p in predictions:
            w.write(p)


def _label_to_filename(label: str) -> str:
    return label.replace("/", "_").replace(" ", "_")


def _normalize_config_override_value(value: Any) -> str:
    if isinstance(value, bool):
        return "y" if value else "n"
    return str(value)


def _is_lora_adapter_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "adapter_config.json").is_file():
        return False
    return (path / "adapter_model.safetensors").exists() or (path / "adapter_model.bin").exists()


def _evaluate_lora_adapter_validation(
    *,
    adapter_path: Path | None,
    model_name: str,
    devices: list[str],
    trust_remote: bool,
    problems: list[dict],
    max_length: int,
    reward_mode: str,
    lambda_c: float,
    lambda_l: float,
    eval_cf_batch_size: int,
    eval_cf_worker_chunk_size: int,
    collect_predictions: bool,
    progress_log_every_batches: int,
    force_mc_explanation_then_answer: bool,
    strict_mc_final_answer_parsing: bool,
    progress_label: str,
) -> dict[str, Any]:
    device = devices[0] if devices else ("cuda:0" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda:") and not torch.cuda.is_available():
        device = "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_pool = len(devices) > 1 and all(str(d).startswith("cuda:") for d in devices)
    if use_pool:
        from gpu_worker_pool import GPUWorkerPool

        pool = GPUWorkerPool(
            devices,
            model_name,
            trust_remote,
            adapter_path=str(adapter_path) if adapter_path is not None else "",
        )
        bias = torch.zeros(int(tokenizer.vocab_size), dtype=torch.float32)
        try:
            return pool.evaluate_validation_distributed(
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                batch_size=eval_cf_batch_size,
                collect_predictions=collect_predictions,
                progress_label=progress_label,
                progress_log_every_batches=progress_log_every_batches,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
                worker_chunk_size=eval_cf_worker_chunk_size,
            )
        finally:
            pool.shutdown()

    torch_dtype = torch.float16 if str(device).startswith("cuda:") else torch.float32
    model = load_causal_lm(
        model_name,
        trust_remote_code=trust_remote,
        torch_dtype=torch_dtype,
        device_map=device,
        backend="transformers",
        tokenizer=tokenizer,
    )
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
    model.eval()
    vocab_size = int(model.get_input_embeddings().weight.shape[0])
    bias = torch.zeros(vocab_size, dtype=torch.float32)
    try:
        return evaluate_validation(
            model,
            tokenizer,
            bias,
            problems,
            max_gen_tokens=max_length,
            reward_mode=reward_mode,
            max_length=max_length,
            lambda_correctness=lambda_c,
            lambda_length=lambda_l,
            batch_size=eval_cf_batch_size,
            collect_predictions=collect_predictions,
            progress_label=progress_label,
            progress_log_every_batches=progress_log_every_batches,
            force_mc_explanation_then_answer=force_mc_explanation_then_answer,
            strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
        )
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _approx_completion_tokens(text: str) -> int:
    stripped = str(text).strip()
    if not stripped:
        return 0
    return max(1, len(stripped.split()))


def _evaluate_validation_api_only(
    *,
    model_name: str,
    problems: list[dict],
    max_length: int,
    reward_mode: str,
    lambda_c: float,
    lambda_l: float,
    eval_cf_batch_size: int,
    force_mc_explanation_then_answer: bool,
    strict_mc_final_answer_parsing: bool,
    collect_predictions: bool,
    progress_label: str,
    progress_log_every_batches: int,
) -> dict[str, Any]:
    client = load_openai_compatible_client(model_name=model_name)

    total = len(problems)
    correct = 0
    total_reward = 0.0
    total_gen_length = 0
    predictions: list[dict[str, Any]] = []
    if eval_cf_batch_size <= 0:
        raise ValueError(f"EVAL_CF_BATCH_SIZE must be > 0 for api-only backend, got {eval_cf_batch_size}")
    num_batches = (total + eval_cf_batch_size - 1) // eval_cf_batch_size
    started = time.perf_counter()

    for batch_idx, start in enumerate(range(0, total, eval_cf_batch_size), start=1):
        batch_problems = problems[start : start + eval_cf_batch_size]
        prompts = [
            build_prompt(
                p["problem"],
                p,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
            )
            for p in batch_problems
        ]
        stop_strings = (
            get_stop_strings_for_prompt(prompts[0], batch_problems[0]) if prompts and batch_problems else ["Problem:"]
        )
        results = client.generate_results(
            prompts=prompts,
            max_new_tokens=max_length,
            temperature=0.0,
            top_p=1.0,
            stop=stop_strings,
        )

        for problem, result in zip(batch_problems, results):
            gen_text = result.text
            num_tokens = (
                int(result.completion_tokens)
                if result.completion_tokens is not None
                else _approx_completion_tokens(gen_text)
            )
            c = compute_correctness(
                gen_text,
                problem["solution"],
                problem=problem,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
            )
            r = compute_reward(
                gen_text,
                problem["solution"],
                reward_mode,
                max_length,
                num_tokens,
                lambda_c,
                lambda_l,
                problem=problem,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
            )
            correct += int(c)
            total_reward += float(r)
            total_gen_length += int(num_tokens)
            if collect_predictions:
                predictions.append(
                    {
                        "index": problem["index"],
                        "generated": gen_text,
                        "correct": bool(c),
                        "reward": float(r),
                        "num_tokens": int(num_tokens),
                    }
                )

        if progress_log_every_batches > 0:
            should_log = (
                batch_idx % progress_log_every_batches == 0
                or batch_idx == num_batches
            )
            if should_log:
                processed = min(start + eval_cf_batch_size, total)
                pct = (100.0 * processed / max(total, 1))
                elapsed = time.perf_counter() - started
                label = progress_label or "validation/api_only"
                log.info(
                    "%s progress: batch=%d/%d processed=%d/%d (%.1f%%) elapsed=%.1fs",
                    label,
                    batch_idx,
                    num_batches,
                    processed,
                    total,
                    pct,
                    elapsed,
                )

    elapsed = time.perf_counter() - started
    out: dict[str, Any] = {
        "val_correctness": float(correct / max(total, 1)),
        "val_mean_reward": float(total_reward / max(total, 1)),
        "val_mean_gen_length": float(total_gen_length / max(total, 1)),
        "val_num_correct": int(correct),
        "val_total": int(total),
        "val_total_gen_tokens": int(total_gen_length),
        "elapsed_s": float(elapsed),
    }
    if collect_predictions:
        out["predictions"] = predictions
    return out


def _to_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.tensor(x).float()


def _align_head_vector_to_vocab(vec: torch.Tensor, *, target_vocab_size: int, head_name: str) -> torch.Tensor:
    """Align head tensor first dimension with runtime model vocab size.

    If checkpoint vectors are shorter, zero-pad the tail. If longer, crop the tail.
    This avoids implicit shape-dependent behavior in logits processors.
    """
    if target_vocab_size <= 0:
        raise ValueError(f"Invalid target vocab size: {target_vocab_size}")
    if vec.ndim not in {1, 2}:
        raise ValueError(
            f"Checkpoint head '{head_name}' must be rank-1 or rank-2 for vocab alignment, got {tuple(vec.shape)}"
        )
    current_size = int(vec.shape[0])
    if current_size == target_vocab_size:
        return vec
    if current_size > target_vocab_size:
        log.warning(
            "Checkpoint head '%s' vocab dimension (%d) is larger than runtime model vocab (%d); "
            "cropping tail entries.",
            head_name,
            current_size,
            target_vocab_size,
        )
        return vec[:target_vocab_size] if vec.ndim == 1 else vec[:target_vocab_size, :]

    pad_rows = target_vocab_size - current_size
    log.warning(
        "Checkpoint head '%s' vocab dimension (%d) is smaller than runtime model vocab (%d); "
        "zero-padding tail entries.",
        head_name,
        current_size,
        target_vocab_size,
    )
    if vec.ndim == 1:
        pad = torch.zeros((pad_rows,), dtype=vec.dtype, device=vec.device)
        return torch.cat([vec, pad], dim=0)
    pad = torch.zeros((pad_rows, int(vec.shape[1])), dtype=vec.dtype, device=vec.device)
    return torch.cat([vec, pad], dim=0)


def run_eval_closed_form_cp(
    *,
    cfg: dict[str, str] | None = None,
    checkpoint_override: str = "",
    split_override: str = "",
    batch_size_override: int = 0,
    worker_chunk_size_override: int = 0,
    config_overrides: dict[str, Any] | None = None,
    require_designation_check: bool = True,
) -> dict[str, Any]:
    if cfg is None:
        cfg = load_config()
    else:
        cfg = dict(cfg)
    validate_runtime_config(cfg)
    if config_overrides:
        for key, value in config_overrides.items():
            cfg[str(key)] = _normalize_config_override_value(value)
    if require_designation_check:
        require_designation(cfg, "eval-closed-form-cp")

    backend = get_model_backend(cfg)
    checkpoint_path = checkpoint_override or get_str(cfg, "EVAL_CF_CHECKPOINT_PATH", "")
    eval_checkpoint_zero = get_bool(cfg, "EVAL_CF_EVAL_CHECKPOINT_ZERO", True)
    zero_only_eval = eval_checkpoint_zero and bool(str(checkpoint_path).strip())

    cp: Path | None = None
    if checkpoint_path.strip():
        cp = Path(checkpoint_path)

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", ""))
    split = split_override or get_str(cfg, "EVAL_CF_SPLIT", "valid")
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    mean_zero = get_bool(cfg, "DELTA_MEAN_ZERO", False)
    lambda_c = get_float(cfg, "REWARD_LAMBDA_CORRECTNESS", 1.0)
    lambda_l = get_float(cfg, "REWARD_LAMBDA_LENGTH", 1.0)
    output_dir = get_str(cfg, "OUTPUT_DIR", "outputs")
    eval_cf_batch_size = get_int(cfg, "EVAL_CF_BATCH_SIZE", 8)
    eval_cf_worker_chunk_size = get_int(cfg, "EVAL_CF_WORKER_CHUNK_SIZE", 0)
    force_mc_explanation_then_answer = get_mc_force_explanation_then_answer(cfg)
    strict_mc_final_answer_parsing = get_mc_strict_final_answer_parsing(cfg)
    if eval_cf_batch_size <= 0:
        raise ValueError(f"EVAL_CF_BATCH_SIZE must be > 0, got {eval_cf_batch_size}")
    if eval_cf_worker_chunk_size < 0:
        raise ValueError(f"EVAL_CF_WORKER_CHUNK_SIZE must be >= 0, got {eval_cf_worker_chunk_size}")
    if batch_size_override > 0:
        eval_cf_batch_size = int(batch_size_override)
    elif batch_size_override < 0:
        raise ValueError(f"batch_size_override must be > 0 when provided, got {batch_size_override}")
    if worker_chunk_size_override > 0:
        eval_cf_worker_chunk_size = int(worker_chunk_size_override)
    elif worker_chunk_size_override < 0:
        raise ValueError(
            f"worker_chunk_size_override must be >= 0 when provided, got {worker_chunk_size_override}"
        )

    if backend != "openai_api" and not cp and not eval_checkpoint_zero:
        raise ValueError(
            "EVAL_CF_CHECKPOINT_PATH is required unless EVAL_CF_EVAL_CHECKPOINT_ZERO=y "
            "(baseline-only evaluation)."
        )
    if backend != "openai_api" and cp and not zero_only_eval and not cp.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {cp}")
    if backend != "openai_api" and cp and zero_only_eval and not cp.exists():
        log.warning(
            "EVAL_CF_CHECKPOINT_PATH=%s not found; proceeding with zero-bias-only eval.",
            cp,
        )

    log.info(
        "Starting eval-closed-form-cp: checkpoint=%s split=%s backend=%s eval_checkpoint_zero=%s zero_only=%s",
        cp if cp is not None else "<none>",
        split,
        backend,
        eval_checkpoint_zero,
        zero_only_eval,
    )
    log.info("Model=%s devices=%s trust_remote=%s", model_name, devices, trust_remote)
    log.info(
        "Validation dispatch settings: batch_size=%d worker_chunk_size=%d",
        eval_cf_batch_size,
        eval_cf_worker_chunk_size,
    )

    log.info("Loading split from %s (subset=%s)", split_yaml, split)
    problems = load_problems_from_yaml(split_yaml, split)
    log.info("Loaded %d validation problems", len(problems))

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_closed_form_cp" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)
    save_generated_answers = get_bool(cfg, "EVAL_CF_SAVE_GENERATED_ANSWERS", False)
    answers_dir = out_dir / get_str(cfg, "EVAL_CF_ANSWERS_DIR", "predictions")
    if save_generated_answers:
        answers_dir.mkdir(parents=True, exist_ok=True)
        log.info("Generated answers will be saved under: %s", answers_dir)

    rows: list[dict[str, Any]] = []

    if backend == "openai_api":
        if not eval_checkpoint_zero:
            raise ValueError(
                "MODEL_BACKEND='openai_api' currently supports only baseline evaluation. "
                "Set EVAL_CF_EVAL_CHECKPOINT_ZERO=y."
            )
        if cp is not None:
            log.info(
                "Ignoring EVAL_CF_CHECKPOINT_PATH=%s for MODEL_BACKEND='openai_api' baseline-only evaluation.",
                cp,
            )
        reward_mode_api = get_reward_mode(cfg)
        progress_every = max(1, (len(problems) + 79) // 80)
        baseline_metrics = _evaluate_validation_api_only(
            model_name=model_name,
            problems=problems,
            max_length=max_length,
            reward_mode=reward_mode_api,
            lambda_c=lambda_c,
            lambda_l=lambda_l,
            eval_cf_batch_size=eval_cf_batch_size,
            force_mc_explanation_then_answer=force_mc_explanation_then_answer,
            strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
            collect_predictions=save_generated_answers,
            progress_label="baseline/checkpoint_0",
            progress_log_every_batches=progress_every,
        )
        baseline_row: dict[str, Any] = {
            "checkpoint": 0,
            "step": 0,
            "cumulative_reward_evals": 0,
            "tag": "checkpoint_0_baseline",
            "val_correctness": float(baseline_metrics["val_correctness"]),
            "val_mean_reward": float(baseline_metrics["val_mean_reward"]),
            "val_mean_gen_length": float(baseline_metrics["val_mean_gen_length"]),
            "val_num_correct": int(baseline_metrics["val_num_correct"]),
            "val_total": int(baseline_metrics["val_total"]),
            "eval_backend": "openai_api",
        }
        if save_generated_answers and "predictions" in baseline_metrics:
            preds_path = answers_dir / "val_predictions_0001_baseline_checkpoint_0.jsonl"
            _write_predictions(baseline_metrics.pop("predictions"), preds_path)
            baseline_row["val_predictions_path"] = str(preds_path)
        rows.append(baseline_row)

        with jsonlines.open(str(out_dir / "train_log.jsonl"), mode="w") as metrics_writer:
            metrics_writer.write(baseline_row)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "summary.csv", index=False)
        df.to_json(out_dir / "summary.json", orient="records", indent=2)
        with open(out_dir / "best_checkpoint.txt", "w") as f:
            f.write("checkpoint_0_baseline")
        save_metadata(
            out_dir / "metadata.json",
            {
                "designation": "eval-closed-form-cp",
                "checkpoint": checkpoint_path or "",
                "split_yaml": split_yaml,
                "split": split,
                "model_name": model_name,
                "devices": devices,
                "max_length": int(max_length),
                "reward_mode": reward_mode_api,
                "backend": backend,
                "api_only_mode": True,
                "eval_checkpoint_zero": True,
                "save_generated_answers": save_generated_answers,
                "mc_strict_final_answer_parsing": strict_mc_final_answer_parsing,
                "timestamp": timestamp,
            },
        )
        print("\n=== eval-closed-form-cp summary ===")
        print(df[["checkpoint", "val_correctness", "val_num_correct", "val_mean_gen_length"]].to_string(index=False))
        print(f"Artifacts: {out_dir}")
        return {"out_dir": str(out_dir), "summary": baseline_row}

    if cp is not None and _is_lora_adapter_checkpoint(cp):
        reward_mode_lora = get_reward_mode(cfg)
        progress_every = max(1, (len(problems) + 79) // 80)
        if eval_checkpoint_zero:
            log.info("Evaluating checkpoint-0 baseline using base model (no LoRA adapter)")
            baseline_metrics = _evaluate_lora_adapter_validation(
                adapter_path=None,
                model_name=model_name,
                devices=devices,
                trust_remote=trust_remote,
                problems=problems,
                max_length=max_length,
                reward_mode=reward_mode_lora,
                lambda_c=lambda_c,
                lambda_l=lambda_l,
                eval_cf_batch_size=eval_cf_batch_size,
                eval_cf_worker_chunk_size=eval_cf_worker_chunk_size,
                collect_predictions=save_generated_answers,
                progress_log_every_batches=progress_every,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
                progress_label="baseline/checkpoint_0",
            )
            baseline_row = {
                "checkpoint": 0,
                "step": 0,
                "cumulative_reward_evals": 0,
                "tag": "checkpoint_0_baseline",
                "val_correctness": float(baseline_metrics["val_correctness"]),
                "val_mean_reward": float(baseline_metrics["val_mean_reward"]),
                "val_mean_gen_length": float(baseline_metrics["val_mean_gen_length"]),
                "val_num_correct": int(baseline_metrics["val_num_correct"]),
                "val_total": int(baseline_metrics["val_total"]),
                "eval_backend": "base_model",
            }
            if save_generated_answers and "predictions" in baseline_metrics:
                preds_path = answers_dir / "val_predictions_0001_baseline_checkpoint_0.jsonl"
                _write_predictions(baseline_metrics.pop("predictions"), preds_path)
                baseline_row["val_predictions_path"] = str(preds_path)
            rows.append(baseline_row)

        if zero_only_eval:
            log.info("Skipping LoRA adapter load due to EVAL_CF_EVAL_CHECKPOINT_ZERO=y and non-empty checkpoint path.")
        else:
            log.info("Detected LoRA adapter checkpoint directory: %s", cp)
            lora_metrics = _evaluate_lora_adapter_validation(
                adapter_path=cp,
                model_name=model_name,
                devices=devices,
                trust_remote=trust_remote,
                problems=problems,
                max_length=max_length,
                reward_mode=reward_mode_lora,
                lambda_c=lambda_c,
                lambda_l=lambda_l,
                eval_cf_batch_size=eval_cf_batch_size,
                eval_cf_worker_chunk_size=eval_cf_worker_chunk_size,
                collect_predictions=save_generated_answers,
                progress_log_every_batches=progress_every,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
                progress_label="lora_adapter_eval",
            )
            lora_row: dict[str, Any] = {
                "checkpoint": str(cp),
                "step": 0,
                "cumulative_reward_evals": 0,
                "val_correctness": float(lora_metrics["val_correctness"]),
                "val_mean_reward": float(lora_metrics["val_mean_reward"]),
                "val_mean_gen_length": float(lora_metrics["val_mean_gen_length"]),
                "val_num_correct": int(lora_metrics["val_num_correct"]),
                "val_total": int(lora_metrics["val_total"]),
                "eval_backend": "lora_adapter",
            }
            if save_generated_answers and "predictions" in lora_metrics:
                seq = "0002" if rows else "0001"
                preds_path = answers_dir / f"val_predictions_{seq}_lora_adapter_eval.jsonl"
                _write_predictions(lora_metrics.pop("predictions"), preds_path)
                lora_row["val_predictions_path"] = str(preds_path)
            rows.append(lora_row)

        if not rows:
            raise RuntimeError("No evaluation rows were produced for LoRA checkpoint path.")

        with jsonlines.open(str(out_dir / "train_log.jsonl"), mode="w") as metrics_writer:
            for row in rows:
                metrics_writer.write(row)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "summary.csv", index=False)
        df.to_json(out_dir / "summary.json", orient="records", indent=2)
        best_row = rows[-1]
        with open(out_dir / "best_checkpoint.txt", "w") as f:
            f.write(str(best_row["checkpoint"]))
        save_metadata(
            out_dir / "metadata.json",
            {
                "designation": "eval-closed-form-cp",
                "checkpoint": str(cp),
                "split_yaml": split_yaml,
                "split": split,
                "model_name": model_name,
                "devices": devices,
                "max_length": int(max_length),
                "reward_mode": reward_mode_lora,
                "eval_checkpoint_zero": eval_checkpoint_zero,
                "eval_zero_only": zero_only_eval,
                "save_generated_answers": save_generated_answers,
                "mc_strict_final_answer_parsing": strict_mc_final_answer_parsing,
                "eval_backend": "lora_adapter",
                "timestamp": timestamp,
            },
        )
        print("\n=== eval-closed-form-cp summary ===")
        print(df[["checkpoint", "val_correctness", "val_num_correct", "val_mean_gen_length"]].to_string(index=False))
        print(f"Artifacts: {out_dir}")
        return {"out_dir": str(out_dir), "summary": best_row}

    if cp is None and eval_checkpoint_zero:
        log.info("Running baseline-only evaluation (no checkpoint path provided).")
        zero_only_eval = True

    if cp is not None and _is_lora_adapter_checkpoint(cp) is False and cp.suffix != ".pt":
        raise ValueError(
            "Unsupported checkpoint path. eval-closed-form-cp accepts only:\n"
            "1) LoRA adapter checkpoint directories, or\n"
            "2) .pt vector checkpoints from transform_vector_matrix_with_tau / "
            "transform_laplacian_smoothing / cluster-bias-from-visits."
        )

    runtime_vocab_size = 0
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer_vocab_size = int(tokenizer.vocab_size)
    try:
        runtime_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote)
        runtime_vocab_size = int(getattr(runtime_cfg, "vocab_size", 0) or 0)
    except Exception as exc:
        log.warning("Could not load model config for vocab-size alignment: %s", exc)
    if runtime_vocab_size <= 0:
        runtime_vocab_size = tokenizer_vocab_size

    vector_bias: torch.Tensor | None = None
    reward_mode_vector = get_reward_mode(cfg)
    if cp is not None and not zero_only_eval:
        ckpt = torch.load(str(cp), map_location="cpu", weights_only=False)
        if isinstance(ckpt, torch.Tensor):
            vector_bias = _to_tensor(ckpt).flatten()
        elif isinstance(ckpt, dict) and "delta" in ckpt:
            vector_bias = _to_tensor(ckpt["delta"]).flatten()
            meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
            reward_mode_meta = str(meta.get("reward_mode") or meta.get("reward_fn") or "").strip()
            if reward_mode_meta:
                reward_mode_vector = reward_mode_meta
        else:
            raise ValueError(
                "Unsupported .pt checkpoint format. Accepted .pt payloads are:\n"
                "- 1D tensor vector (transform outputs), or\n"
                "- dict containing a 1D 'delta' tensor (cluster-bias-from-visits output)."
            )
        if vector_bias.ndim != 1:
            raise ValueError(f"Resolved checkpoint bias must be 1D, got shape={tuple(vector_bias.shape)}")
        vector_bias = _align_head_vector_to_vocab(
            vector_bias,
            target_vocab_size=runtime_vocab_size,
            head_name="delta",
        )
        if mean_zero:
            vector_bias = center_delta(vector_bias)

    use_pool = len(devices) > 1 and all(d.startswith("cuda:") for d in devices)
    model = None
    pool = None
    if use_pool:
        from gpu_worker_pool import GPUWorkerPool

        log.info("Using distributed GPU worker pool across devices=%s", devices)
        pool = GPUWorkerPool(devices, model_name, trust_remote)
    else:
        log.info("Loading single-process model on device=%s", device)
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote,
            torch_dtype=torch.float16,
            device_map=device,
            tokenizer=tokenizer,
        )
        model.eval()
        log.info("Model ready in single-process mode")

    eval_calls = 0

    def _eval_bias(bias: torch.Tensor, label: str, *, reward_mode_used: str) -> dict[str, Any]:
        nonlocal eval_calls
        eval_calls += 1
        progress_every = max(1, (len(problems) + 79) // 80)
        if pool is not None:
            result = pool.evaluate_validation_distributed(
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode_used,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                batch_size=eval_cf_batch_size,
                worker_chunk_size=eval_cf_worker_chunk_size,
                collect_predictions=save_generated_answers,
                progress_label=label,
                progress_log_every_batches=progress_every,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
            )
        else:
            if model is None:
                raise RuntimeError("Internal error: model is not initialized for single-device evaluation.")
            result = evaluate_validation(
                model,
                tokenizer,
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode_used,
                max_length=max_length,
                lambda_correctness=lambda_c,
                lambda_length=lambda_l,
                batch_size=eval_cf_batch_size,
                collect_predictions=save_generated_answers,
                progress_label=label,
                progress_log_every_batches=progress_every,
                force_mc_explanation_then_answer=force_mc_explanation_then_answer,
                strict_mc_final_answer_parsing=strict_mc_final_answer_parsing,
            )
        if save_generated_answers and "predictions" in result:
            safe_label = _label_to_filename(label)
            preds_path = answers_dir / f"val_predictions_{eval_calls:04d}_{safe_label}.jsonl"
            _write_predictions(result.pop("predictions"), preds_path)
            result["val_predictions_path"] = str(preds_path)
        return result

    if eval_checkpoint_zero:
        zero_bias = torch.zeros(runtime_vocab_size, dtype=torch.float32)
        baseline_metrics = _eval_bias(zero_bias, "baseline/checkpoint_0", reward_mode_used=reward_mode_vector)
        baseline_row: dict[str, Any] = {
            "checkpoint": 0,
            "step": 0,
            "cumulative_reward_evals": 0,
            "tag": "checkpoint_0_baseline",
            "val_correctness": baseline_metrics["val_correctness"],
            "val_mean_reward": baseline_metrics["val_mean_reward"],
            "val_mean_gen_length": baseline_metrics["val_mean_gen_length"],
            "val_num_correct": baseline_metrics["val_num_correct"],
            "val_total": baseline_metrics["val_total"],
        }
        if "val_predictions_path" in baseline_metrics:
            baseline_row["val_predictions_path"] = baseline_metrics["val_predictions_path"]
        rows.append(baseline_row)

    if not zero_only_eval:
        if vector_bias is None:
            raise RuntimeError("Internal error: expected resolved vector bias for checkpoint evaluation.")
        metrics = _eval_bias(vector_bias.float(), "checkpoint_eval", reward_mode_used=reward_mode_vector)
        entry: dict[str, Any] = {
            "checkpoint": str(cp),
            "step": 0,
            "cumulative_reward_evals": 0,
            "val_correctness": metrics["val_correctness"],
            "val_mean_reward": metrics["val_mean_reward"],
            "val_mean_gen_length": metrics["val_mean_gen_length"],
            "val_num_correct": metrics["val_num_correct"],
            "val_total": metrics["val_total"],
            "eval_backend": "vector_checkpoint",
        }
        if "val_predictions_path" in metrics:
            entry["val_predictions_path"] = metrics["val_predictions_path"]
        rows.append(entry)

    if not rows:
        raise RuntimeError("No evaluation rows were produced.")

    with jsonlines.open(str(out_dir / "train_log.jsonl"), mode="w") as metrics_writer:
        for row in rows:
            metrics_writer.write(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)

    best_checkpoint_value = rows[-1]["checkpoint"]
    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(best_checkpoint_value))

    save_metadata(
        out_dir / "metadata.json",
        {
            "designation": "eval-closed-form-cp",
            "checkpoint": str(cp) if cp is not None else "",
            "split_yaml": split_yaml,
            "split": split,
            "model_name": model_name,
            "devices": devices,
            "max_length": int(max_length),
            "reward_mode": reward_mode_vector,
            "eval_checkpoint_zero": eval_checkpoint_zero,
            "eval_zero_only": zero_only_eval,
            "accepted_checkpoint_sources": [
                "transform_vector_matrix_with_tau (.pt vector)",
                "transform_laplacian_smoothing (.pt vector)",
                "cluster-bias-from-visits (.pt dict with delta)",
                "LoRA adapter checkpoint directory",
            ],
            "save_generated_answers": save_generated_answers,
            "mc_strict_final_answer_parsing": strict_mc_final_answer_parsing,
            "timestamp": timestamp,
        },
    )

    if pool is not None:
        pool.shutdown()
    if model is not None:
        del model
        torch.cuda.empty_cache()

    print("\n=== eval-closed-form-cp summary ===")
    print(df[["checkpoint", "val_correctness", "val_num_correct", "val_mean_gen_length"]].to_string(index=False))
    print(f"Artifacts: {out_dir}")
    return {"out_dir": str(out_dir), "summary": rows[-1]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one closed-form checkpoint")
    parser.add_argument("--checkpoint", default="", help="Optional checkpoint override")
    parser.add_argument("--split", default="", help="Optional split override")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Validation generation batch size override (<=0 uses config/default)",
    )
    parser.add_argument(
        "--worker-chunk-size",
        type=int,
        default=0,
        help="Problems-per-worker task chunk size override (<=0 uses config/default)",
    )
    args = parser.parse_args()
    run_eval_closed_form_cp(
        checkpoint_override=args.checkpoint,
        split_override=args.split,
        batch_size_override=args.batch_size,
        worker_chunk_size_override=args.worker_chunk_size,
    )


if __name__ == "__main__":
    main()
