#!/usr/bin/env python3
"""Evaluate one closed-form checkpoint with selectable heads and modes."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonlines
import numpy as np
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

TRIPLET_BIAS_SERIES_FORMAT = "token_triplet_taylor3"


def _write_predictions(predictions: list[dict], path: Path) -> None:
    with jsonlines.open(str(path), mode="w") as w:
        for p in predictions:
            w.write(p)


def _label_to_filename(label: str) -> str:
    return label.replace("/", "_").replace(" ", "_")


def _state_dict_to_cpu(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in state_dict.items()}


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


def _cluster_aggregate(values: np.ndarray, cluster_map: np.ndarray, k: int) -> np.ndarray:
    if values.ndim == 1:
        beta = np.zeros(k, dtype=np.float64)
        for i in range(k):
            mask = cluster_map == i
            if mask.any():
                beta[i] = float(np.mean(values[mask]))
        return beta[cluster_map]
    if values.ndim == 2:
        beta = np.zeros((k, values.shape[1]), dtype=np.float64)
        for i in range(k):
            mask = cluster_map == i
            if mask.any():
                beta[i, :] = np.mean(values[mask, :], axis=0)
        return beta[cluster_map]
    raise ValueError(f"Unsupported values shape for cluster aggregation: {values.shape}")


def _to_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.tensor(x).float()


def _is_triplet_series_metadata(meta: dict) -> bool:
    tag = str(meta.get("bias_series_format", "")).strip().lower()
    return tag == TRIPLET_BIAS_SERIES_FORMAT


def _validate_resolved_head_shape(head: str, vec: torch.Tensor, *, is_triplet_series: bool) -> None:
    if is_triplet_series:
        if vec.ndim != 2 or int(vec.shape[1]) != 3:
            raise ValueError(
                f"Triplet checkpoint head '{head}' must have shape [vocab,3], got {tuple(vec.shape)}"
            )
        return
    if vec.ndim != 1:
        raise ValueError(f"Checkpoint head '{head}' must be 1D for non-triplet format, got {tuple(vec.shape)}")


def _resolve_heads(ckpt: dict, want_q: bool, want_logz: bool) -> tuple[dict[str, torch.Tensor], bool]:
    if "delta" not in ckpt:
        raise ValueError("Checkpoint missing required 'delta' tensor")
    meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
    md_q_enable = meta.get("q_enable")
    md_logz_enable = meta.get("logz_enable")
    value_domain = meta.get("value_domain", "delta")
    is_triplet_series = _is_triplet_series_metadata(meta)

    out: dict[str, torch.Tensor] = {}
    delta = _to_tensor(ckpt["delta"])
    if value_domain != "delta":
        raise ValueError(
            f"Checkpoint value_domain={value_domain!r} is not directly evaluable as delta/Q head. "
            "Convert artifact to delta domain first."
        )

    if want_q:
        if md_q_enable is False:
            raise ValueError("Q requested but checkpoint metadata marks q_enable=False")
        if md_q_enable is True or "delta_logz" in ckpt:
            out["q"] = delta
        else:
            raise ValueError("Q requested but checkpoint does not reliably expose Q values")

    if want_logz:
        if "delta_logz" in ckpt:
            out["logz"] = _to_tensor(ckpt["delta_logz"])
        elif "logz" in ckpt:
            out["logz"] = _to_tensor(ckpt["logz"])
        elif md_logz_enable is True and md_q_enable is False:
            out["logz"] = delta
        else:
            raise ValueError("log(z) requested but checkpoint has no log(z) values")

    for head_name, vec in out.items():
        _validate_resolved_head_shape(head_name, vec, is_triplet_series=is_triplet_series)

    return out, is_triplet_series


def _resolve_heads_from_vector(vector_obj, want_q: bool, want_logz: bool) -> dict[str, torch.Tensor]:
    """Resolve head vectors from a raw 1D tensor checkpoint.

    For raw vectors there is no metadata to disambiguate semantics, so exactly one
    requested head must be enabled in config.
    """
    vec = _to_tensor(vector_obj).flatten()
    if vec.ndim != 1:
        raise ValueError(f"Raw vector checkpoint must be 1D after flattening, got {tuple(vec.shape)}")
    if want_q and want_logz:
        raise ValueError(
            "Raw vector checkpoint is ambiguous for both heads enabled. "
            "Set exactly one of EVAL_CF_HEAD_Q / EVAL_CF_HEAD_LOGZ."
        )
    if want_q:
        return {"q": vec}
    if want_logz:
        return {"logz": vec}
    raise ValueError("Enable at least one head: EVAL_CF_HEAD_Q or EVAL_CF_HEAD_LOGZ")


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


def _resolve_ffn_checkpoint_heads(
    ckpt: dict,
    cfg: dict[str, str],
    *,
    model_name: str,
    trust_remote: bool,
    want_q: bool,
    want_logz: bool,
) -> dict[str, torch.Tensor]:
    """Materialize a bias vector from a saved best-FFN checkpoint payload."""
    if "model_state" not in ckpt or "ffn_config" not in ckpt:
        raise ValueError("FFN checkpoint must include both 'model_state' and 'ffn_config'")

    from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
    from pca_embeddings import extract_and_reduce

    ffn_cfg = ckpt.get("ffn_config")
    if not isinstance(ffn_cfg, dict):
        raise ValueError("Invalid FFN checkpoint: 'ffn_config' must be a dict")

    hidden_dims_raw = ffn_cfg.get("hidden_dims", [256, 64])
    if isinstance(hidden_dims_raw, str):
        hidden_dims = parse_hidden_dims(hidden_dims_raw)
    elif isinstance(hidden_dims_raw, list):
        hidden_dims = [int(x) for x in hidden_dims_raw]
    else:
        raise ValueError(f"Unsupported hidden_dims in ffn_config: {type(hidden_dims_raw)!r}")

    activation = str(ffn_cfg.get("activation", "ReLU"))
    dropout = float(ffn_cfg.get("dropout", 0.0))
    use_layernorm = bool(ffn_cfg.get("use_layernorm", False))

    pca_enable = get_bool(cfg, "EVAL_CF_FFN_PCA_ENABLE", True)
    pca_dim = get_int(cfg, "EVAL_CF_FFN_PCA_DIM", 128)
    pca_whiten = get_bool(cfg, "EVAL_CF_FFN_PCA_WHITEN", False)
    pca_seed = get_int(cfg, "EVAL_CF_FFN_PCA_RANDOM_STATE", 42)
    reduced, _pca, _raw_emb = extract_and_reduce(
        model_name,
        pca_enable,
        pca_dim,
        pca_whiten,
        pca_seed,
        device="cpu",
        trust_remote_code=trust_remote,
    )
    reduced_t = torch.from_numpy(reduced).float()

    ffn = TokenBiasFFN(
        input_dim=int(reduced_t.shape[1]),
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
        use_layernorm=use_layernorm,
    ).to("cpu")
    ffn.load_state_dict(ckpt["model_state"], strict=True)
    bias = materialize_bias_vector(ffn, reduced_t, center=False).float()

    head = str(ckpt.get("head", "")).strip().lower()
    if head not in {"q", "logz"}:
        if want_logz and not want_q:
            head = "logz"
        elif want_q and not want_logz:
            head = "q"
        else:
            raise ValueError(
                "FFN checkpoint missing valid 'head' and request is ambiguous. "
                "Set exactly one of EVAL_CF_HEAD_Q / EVAL_CF_HEAD_LOGZ."
            )
    if head == "q" and not want_q:
        raise ValueError("FFN checkpoint head is 'q' but EVAL_CF_HEAD_Q is disabled")
    if head == "logz" and not want_logz:
        raise ValueError("FFN checkpoint head is 'logz' but EVAL_CF_HEAD_LOGZ is disabled")

    return {head: bias}


def _build_ffn_from_cfg(cfg: dict[str, str], prefix: str, input_dim: int, device: str):
    from encoder_model import TokenBiasFFN, parse_hidden_dims

    hidden_dims = parse_hidden_dims(get_str(cfg, f"{prefix}_FFN_HIDDEN_DIMS", "256,64"))
    activation = get_str(cfg, f"{prefix}_FFN_ACTIVATION", "ReLU")
    dropout = get_float(cfg, f"{prefix}_FFN_DROPOUT", 0.0)
    use_layernorm = get_bool(cfg, f"{prefix}_FFN_USE_LAYERNORM", False)
    optimizer_name = get_str(cfg, f"{prefix}_FFN_OPTIMIZER", "Adam")
    lr = get_float(cfg, f"{prefix}_FFN_LR", 0.001)
    weight_decay = get_float(cfg, f"{prefix}_FFN_WEIGHT_DECAY", 0.0)

    ffn = TokenBiasFFN(input_dim, hidden_dims, activation, dropout, use_layernorm).to(device)
    opt_cls = getattr(torch.optim, optimizer_name)
    opt = opt_cls(ffn.parameters(), lr=lr, weight_decay=weight_decay)
    cfg_view = {
        "hidden_dims": hidden_dims,
        "activation": activation,
        "dropout": dropout,
        "use_layernorm": use_layernorm,
    }
    return ffn, opt, cfg_view


def _fit_ffn_exact_epochs(
    *,
    ffn,
    optimizer,
    reduced_t: torch.Tensor,
    targets_t: torch.Tensor,
    num_epochs: int,
    delta_l2_coef: float,
    batch_size: int = 0,
):
    ffn.train()
    final_total_loss = float("inf")
    final_mse_loss = float("inf")
    final_l2_loss = 0.0
    n_samples = int(reduced_t.shape[0])
    use_minibatch = batch_size > 0 and batch_size < n_samples
    for _ in range(1, num_epochs + 1):
        if not use_minibatch:
            pred = ffn(reduced_t).squeeze(-1)
            mse_loss = torch.mean((pred - targets_t) ** 2)
            l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
            loss = mse_loss + (delta_l2_coef * l2_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_total_loss = float(loss.item())
            final_mse_loss = float(mse_loss.item())
            final_l2_loss = float(l2_loss.item())
            continue

        perm = torch.randperm(n_samples, device=reduced_t.device)
        total_loss_acc = 0.0
        mse_loss_acc = 0.0
        l2_loss_acc = 0.0
        seen = 0
        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            xb = reduced_t[idx]
            yb = targets_t[idx]
            pred = ffn(xb).squeeze(-1)
            mse_loss = torch.mean((pred - yb) ** 2)
            l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
            loss = mse_loss + (delta_l2_coef * l2_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_n = int(xb.shape[0])
            total_loss_acc += float(loss.item()) * batch_n
            mse_loss_acc += float(mse_loss.item()) * batch_n
            l2_loss_acc += float(l2_loss.item()) * batch_n
            seen += batch_n
        denom = max(seen, 1)
        final_total_loss = total_loss_acc / denom
        final_mse_loss = mse_loss_acc / denom
        final_l2_loss = l2_loss_acc / denom

    return final_total_loss, final_mse_loss, final_l2_loss


def _fit_ffn_with_intervals(
    *,
    ffn,
    optimizer,
    reduced_t: torch.Tensor,
    targets_t: torch.Tensor,
    num_epochs: int,
    val_interval: int,
    delta_l2_coef: float,
    on_interval_eval,
    batch_size: int = 0,
    early_stop_enable: bool = False,
    early_stop_patience: int = 10,
):
    """Train FFN for exact epochs and run callback every interval.

    The callback receives:
      epoch, total_loss, mse_loss, l2_loss
    and should return evaluation metrics for that snapshot.
    """
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be > 0, got {num_epochs}")
    if val_interval <= 0:
        raise ValueError(f"val_interval must be > 0, got {val_interval}")
    if early_stop_enable and early_stop_patience <= 0:
        raise ValueError(f"early_stop_patience must be > 0, got {early_stop_patience}")

    ffn.train()
    snapshots: list[dict[str, float | int | dict]] = []
    n_samples = int(reduced_t.shape[0])
    use_minibatch = batch_size > 0 and batch_size < n_samples
    best_correctness = float("-inf")
    stale_intervals = 0
    for epoch in range(1, num_epochs + 1):
        if not use_minibatch:
            pred = ffn(reduced_t).squeeze(-1)
            mse_loss = torch.mean((pred - targets_t) ** 2)
            l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
            total_loss = mse_loss + (delta_l2_coef * l2_loss)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            total_loss_v = float(total_loss.item())
            mse_loss_v = float(mse_loss.item())
            l2_loss_v = float(l2_loss.item())
        else:
            perm = torch.randperm(n_samples, device=reduced_t.device)
            total_loss_acc = 0.0
            mse_loss_acc = 0.0
            l2_loss_acc = 0.0
            seen = 0
            for s in range(0, n_samples, batch_size):
                idx = perm[s : s + batch_size]
                xb = reduced_t[idx]
                yb = targets_t[idx]
                pred = ffn(xb).squeeze(-1)
                mse_loss = torch.mean((pred - yb) ** 2)
                l2_loss = pred.pow(2).sum() if delta_l2_coef > 0 else pred.new_zeros(())
                total_loss = mse_loss + (delta_l2_coef * l2_loss)
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                batch_n = int(xb.shape[0])
                total_loss_acc += float(total_loss.item()) * batch_n
                mse_loss_acc += float(mse_loss.item()) * batch_n
                l2_loss_acc += float(l2_loss.item()) * batch_n
                seen += batch_n
            denom = max(seen, 1)
            total_loss_v = total_loss_acc / denom
            mse_loss_v = mse_loss_acc / denom
            l2_loss_v = l2_loss_acc / denom

        should_validate = (epoch % val_interval == 0) or (epoch == num_epochs)
        if not should_validate:
            continue
        metrics = on_interval_eval(
            epoch,
            total_loss_v,
            mse_loss_v,
            l2_loss_v,
        )
        snapshots.append(
            {
                "epoch": epoch,
                "total_loss": total_loss_v,
                "mse_loss": mse_loss_v,
                "l2_loss": l2_loss_v,
                "metrics": metrics,
            }
        )
        if early_stop_enable:
            current_correctness = float(metrics.get("val_correctness", float("-inf")))
            if current_correctness > best_correctness:
                best_correctness = current_correctness
                stale_intervals = 0
            else:
                stale_intervals += 1
                if stale_intervals >= early_stop_patience:
                    log.info(
                        "FFN early stopping at epoch=%d after %d non-improving validation checkpoints",
                        epoch,
                        stale_intervals,
                    )
                    break
    return snapshots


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
    cp: Path | None = None
    if backend == "openai_api":
        if checkpoint_path:
            cp = Path(checkpoint_path)
    else:
        if not checkpoint_path:
            raise ValueError("EVAL_CF_CHECKPOINT_PATH is required")
        cp = Path(checkpoint_path)
        if not cp.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cp}")

    want_q = get_bool(cfg, "EVAL_CF_HEAD_Q", True)
    want_logz = get_bool(cfg, "EVAL_CF_HEAD_LOGZ", False)
    if not (want_q or want_logz):
        raise ValueError("Enable at least one head: EVAL_CF_HEAD_Q or EVAL_CF_HEAD_LOGZ")

    mode_raw = get_bool(cfg, "EVAL_CF_MODE_RAW", True)
    mode_cluster = get_bool(cfg, "EVAL_CF_MODE_CLUSTER", False)
    mode_ffn = get_bool(cfg, "EVAL_CF_MODE_FFN", False)
    eval_checkpoint_zero = get_bool(cfg, "EVAL_CF_EVAL_CHECKPOINT_ZERO", True)
    if not (mode_raw or mode_cluster or mode_ffn):
        raise ValueError("Enable at least one mode: raw/cluster/ffn")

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
    eval_cf_ffn_delta_l2_coef = get_float(cfg, "EVAL_CF_FFN_DELTA_L2_COEF", 0.0)
    eval_cf_ffn_batch_size = get_int(cfg, "EVAL_CF_FFN_BATCH_SIZE", 0)
    eval_cf_batch_size = get_int(cfg, "EVAL_CF_BATCH_SIZE", 8)
    eval_cf_worker_chunk_size = get_int(cfg, "EVAL_CF_WORKER_CHUNK_SIZE", 0)
    eval_cf_ffn_early_stop_enable = get_bool(cfg, "EVAL_CF_FFN_EARLY_STOP_ENABLE", False)
    eval_cf_ffn_early_stop_patience = get_int(cfg, "EVAL_CF_FFN_EARLY_STOP_PATIENCE", 10)
    force_mc_explanation_then_answer = get_mc_force_explanation_then_answer(cfg)
    strict_mc_final_answer_parsing = get_mc_strict_final_answer_parsing(cfg)
    if eval_cf_ffn_batch_size < 0:
        raise ValueError(f"EVAL_CF_FFN_BATCH_SIZE must be >= 0, got {eval_cf_ffn_batch_size}")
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
    if eval_cf_ffn_early_stop_enable and eval_cf_ffn_early_stop_patience <= 0:
        raise ValueError(
            f"EVAL_CF_FFN_EARLY_STOP_PATIENCE must be > 0 when early stopping is enabled, "
            f"got {eval_cf_ffn_early_stop_patience}"
        )
    log.info(
        "Starting eval-closed-form-cp: checkpoint=%s split=%s heads(q=%s,logz=%s) modes(raw=%s,cluster=%s,ffn=%s) backend=%s",
        cp if cp is not None else checkpoint_path or "<api-only>",
        split,
        want_q,
        want_logz,
        mode_raw,
        mode_cluster,
        mode_ffn,
        backend,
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

    if backend == "openai_api":
        if mode_cluster or mode_ffn:
            raise ValueError(
                "MODEL_BACKEND='openai_api' supports only raw evaluation mode in eval-closed-form-cp."
            )
        if not eval_checkpoint_zero:
            raise ValueError(
                "MODEL_BACKEND='openai_api' currently supports only checkpoint-0 baseline. "
                "Set EVAL_CF_EVAL_CHECKPOINT_ZERO=y."
            )
        if cp is not None:
            log.info(
                "Ignoring EVAL_CF_CHECKPOINT_PATH=%s for MODEL_BACKEND='openai_api' (baseline-only path).",
                cp,
            )
        reward_mode = get_reward_mode(cfg)
        progress_every = max(1, (len(problems) + 79) // 80)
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

        baseline_metrics = _evaluate_validation_api_only(
            model_name=model_name,
            problems=problems,
            max_length=max_length,
            reward_mode=reward_mode,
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
            safe_label = _label_to_filename("baseline/checkpoint_0")
            preds_path = answers_dir / f"val_predictions_0001_{safe_label}.jsonl"
            _write_predictions(baseline_metrics.pop("predictions"), preds_path)
            baseline_row["val_predictions_path"] = str(preds_path)

        with jsonlines.open(str(out_dir / "train_log.jsonl"), mode="w") as metrics_writer:
            metrics_writer.write(baseline_row)
        df = pd.DataFrame([baseline_row])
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
                "reward_mode": reward_mode,
                "backend": backend,
                "api_only_mode": True,
                "eval_checkpoint_zero": True,
                "save_generated_answers": save_generated_answers,
                "mc_strict_final_answer_parsing": strict_mc_final_answer_parsing,
                "eval_backend": "openai_api",
                "timestamp": timestamp,
            },
        )
        print("\n=== eval-closed-form-cp summary ===")
        print(
            df[
                [
                    "checkpoint",
                    "val_correctness",
                    "val_num_correct",
                    "val_mean_gen_length",
                ]
            ].to_string(index=False)
        )
        print(f"Artifacts: {out_dir}")
        return {"out_dir": str(out_dir), "summary": baseline_row}

    if cp is not None and _is_lora_adapter_checkpoint(cp):
        log.info("Detected LoRA adapter checkpoint directory: %s", cp)
        reward_mode = get_reward_mode(cfg)
        progress_every = max(1, (len(problems) + 79) // 80)  # About every 10% of validation batches.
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
        baseline_row: dict[str, Any] | None = None
        if eval_checkpoint_zero:
            log.info("Evaluating checkpoint-0 baseline using base model (no LoRA adapter)")
            baseline_metrics = _evaluate_lora_adapter_validation(
                adapter_path=None,
                model_name=model_name,
                devices=devices,
                trust_remote=trust_remote,
                problems=problems,
                max_length=max_length,
                reward_mode=reward_mode,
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
                safe_label = _label_to_filename("baseline/checkpoint_0")
                preds_path = answers_dir / f"val_predictions_0001_{safe_label}.jsonl"
                _write_predictions(baseline_metrics.pop("predictions"), preds_path)
                baseline_row["val_predictions_path"] = str(preds_path)
        else:
            log.info("Skipping checkpoint-0 baseline evaluation (EVAL_CF_EVAL_CHECKPOINT_ZERO=n)")
        metrics = _evaluate_lora_adapter_validation(
            adapter_path=cp,
            model_name=model_name,
            devices=devices,
            trust_remote=trust_remote,
            problems=problems,
            max_length=max_length,
            reward_mode=reward_mode,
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
        entry: dict[str, Any] = {
            "checkpoint": str(cp),
            "step": 0,
            "cumulative_reward_evals": 0,
            "val_correctness": float(metrics["val_correctness"]),
            "val_mean_reward": float(metrics["val_mean_reward"]),
            "val_mean_gen_length": float(metrics["val_mean_gen_length"]),
            "val_num_correct": int(metrics["val_num_correct"]),
            "val_total": int(metrics["val_total"]),
            "eval_backend": "lora_adapter",
        }
        if save_generated_answers and "predictions" in metrics:
            safe_label = _label_to_filename("lora_adapter_eval")
            seq = "0002" if baseline_row is not None else "0001"
            preds_path = answers_dir / f"val_predictions_{seq}_{safe_label}.jsonl"
            _write_predictions(metrics.pop("predictions"), preds_path)
            entry["val_predictions_path"] = str(preds_path)
        with jsonlines.open(str(out_dir / "train_log.jsonl"), mode="w") as metrics_writer:
            if baseline_row is not None:
                metrics_writer.write(baseline_row)
            metrics_writer.write(entry)
        rows: list[dict[str, Any]] = [entry]
        if baseline_row is not None:
            rows.insert(0, baseline_row)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "summary.csv", index=False)
        df.to_json(out_dir / "summary.json", orient="records", indent=2)
        with open(out_dir / "best_checkpoint.txt", "w") as f:
            f.write(str(cp))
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
                "reward_mode": reward_mode,
                "eval_checkpoint_zero": eval_checkpoint_zero,
                "save_generated_answers": save_generated_answers,
                "mc_strict_final_answer_parsing": strict_mc_final_answer_parsing,
                "eval_backend": "lora_adapter",
                "timestamp": timestamp,
            },
        )
        print("\n=== eval-closed-form-cp summary ===")
        print(df[["checkpoint", "val_correctness", "val_num_correct", "val_mean_gen_length"]].to_string(index=False))
        print(f"Artifacts: {out_dir}")
        return {"out_dir": str(out_dir), "summary": entry}

    ckpt = torch.load(str(cp), map_location="cpu", weights_only=False)
    is_triplet_series_ckpt = False
    if isinstance(ckpt, dict):
        if "delta" in ckpt:
            head_vectors, is_triplet_series_ckpt = _resolve_heads(ckpt, want_q, want_logz)
            log.info("Resolved delta checkpoint heads: %s", sorted(head_vectors.keys()))
            if is_triplet_series_ckpt:
                log.info("Detected triplet series checkpoint format: %s", TRIPLET_BIAS_SERIES_FORMAT)
        elif "model_state" in ckpt and "ffn_config" in ckpt:
            head_vectors = _resolve_ffn_checkpoint_heads(
                ckpt,
                cfg,
                model_name=model_name,
                trust_remote=trust_remote,
                want_q=want_q,
                want_logz=want_logz,
            )
            log.info("Resolved FFN checkpoint head(s): %s", sorted(head_vectors.keys()))
        else:
            raise ValueError(
                "Unsupported checkpoint format. Expected either a delta checkpoint "
                "(with 'delta') or a saved FFN checkpoint (with 'model_state' + 'ffn_config')."
            )
        meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
    elif isinstance(ckpt, torch.Tensor):
        head_vectors = _resolve_heads_from_vector(ckpt, want_q, want_logz)
        meta = {}
        log.info("Resolved raw vector checkpoint as head(s): %s", sorted(head_vectors.keys()))
    else:
        raise ValueError(
            "Unsupported checkpoint format. Expected dict checkpoint or raw tensor vector .pt file."
        )
    reward_mode = str(meta.get("reward_mode") or meta.get("reward_fn") or "").strip()
    if not reward_mode:
        reward_mode = get_reward_mode(cfg)
        log.info(
            "Checkpoint metadata missing reward mode; falling back to config reward mode: %s",
            reward_mode,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer_vocab_size = int(tokenizer.vocab_size)
    runtime_vocab_size = 0
    try:
        runtime_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote)
        runtime_vocab_size = int(getattr(runtime_cfg, "vocab_size", 0) or 0)
    except Exception as exc:
        log.warning("Could not load model config for vocab-size alignment: %s", exc)
    if runtime_vocab_size <= 0:
        runtime_vocab_size = tokenizer_vocab_size
    if runtime_vocab_size != tokenizer_vocab_size:
        log.warning(
            "Tokenizer vocab_size (%d) differs from model config vocab_size (%d); "
            "aligning checkpoint heads to model config size.",
            tokenizer_vocab_size,
            runtime_vocab_size,
        )
    log.info(
        "Tokenizer ready (vocab_size=%d); runtime model vocab for bias alignment=%d",
        tokenizer_vocab_size,
        runtime_vocab_size,
    )

    for head_name in list(head_vectors.keys()):
        head_vectors[head_name] = _align_head_vector_to_vocab(
            head_vectors[head_name],
            target_vocab_size=runtime_vocab_size,
            head_name=head_name,
        )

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

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / "eval_closed_form_cp" / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    metrics_path = out_dir / "train_log.jsonl"
    metrics_writer = jsonlines.open(str(metrics_path), mode="w")
    save_generated_answers = get_bool(cfg, "EVAL_CF_SAVE_GENERATED_ANSWERS", False)
    answers_dir = out_dir / get_str(cfg, "EVAL_CF_ANSWERS_DIR", "predictions")
    if save_generated_answers:
        answers_dir.mkdir(parents=True, exist_ok=True)
        log.info("Generated answers will be saved under: %s", answers_dir)
    save_best_ffn = get_bool(cfg, "EVAL_CF_SAVE_BEST_FFN", False)
    best_ffn_dir = out_dir / get_str(cfg, "EVAL_CF_BEST_FFN_DIR", "best_ffn")
    if mode_ffn and save_best_ffn:
        best_ffn_dir.mkdir(parents=True, exist_ok=True)
        log.info("Best FFN snapshots will be saved under: %s", best_ffn_dir)
    plot_enable = get_bool(cfg, "EVAL_CF_PLOT_ENABLE", True)
    plot_writer = None
    if plot_enable:
        from plot_writer import PlotWriter

        plot_dir = out_dir / get_str(cfg, "EVAL_CF_PLOT_DIR", "plots")
        pdflatex = get_str(cfg, "EVAL_CF_PDFLATEX_BIN", "pdflatex") or "pdflatex"
        plot_writer = PlotWriter(str(plot_dir), pdflatex)
    log.info("Artifacts directory: %s", out_dir)
    log.info("Online plotting enabled=%s", plot_writer is not None)

    def _update_plot(step: int) -> None:
        if plot_writer is None:
            return
        plot_writer.update_tex(str(metrics_path), step=step)
        plot_writer.compile_pdf(step=step)
        log.info("Plot refreshed/compiled at step=%s", step)

    def _metric_keys(head: str, mode: str) -> tuple[str, str, str]:
        if mode not in {"raw", "cluster", "ffn"}:
            raise ValueError(f"Unknown mode for plotting: {mode}")
        if head == "q":
            suffix = "" if mode == "raw" else f"_{mode}"
        elif head == "logz":
            suffix = "_logz" if mode == "raw" else f"_{mode}_logz"
        else:
            raise ValueError(f"Unknown head for plotting: {head}")
        return (
            f"val_correctness{suffix}",
            f"val_mean_reward{suffix}",
            f"val_mean_gen_length{suffix}",
        )

    save_metadata(
        out_dir / "metadata.json",
        {
            "designation": "eval-closed-form-cp",
            "checkpoint": str(cp),
            "split_yaml": split_yaml,
            "split": split,
            "heads": list(head_vectors.keys()),
            "modes": {"raw": mode_raw, "cluster": mode_cluster, "ffn": mode_ffn},
            "eval_checkpoint_zero": eval_checkpoint_zero,
            "model_name": model_name,
            "reward_mode": reward_mode,
            "ffn_delta_l2_coef": eval_cf_ffn_delta_l2_coef,
            "eval_batch_size": eval_cf_batch_size,
            "eval_worker_chunk_size": eval_cf_worker_chunk_size,
            "mc_force_explanation_then_answer": force_mc_explanation_then_answer,
            "mc_strict_final_answer_parsing": strict_mc_final_answer_parsing,
            "save_generated_answers": save_generated_answers,
            "save_best_ffn": bool(mode_ffn and save_best_ffn),
            "timestamp": timestamp,
        },
    )

    checkpoint_step = int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0
    entry: dict[str, object] = {
        "checkpoint": str(cp),
        "step": checkpoint_step,
        "cumulative_reward_evals": checkpoint_step,
    }

    eval_calls = 0

    def _eval_bias(bias: torch.Tensor, label: str) -> dict[str, object]:
        nonlocal eval_calls
        eval_calls += 1
        t0 = time.perf_counter()
        log.info("Validation pass %d start: %s", eval_calls, label)
        progress_every = max(1, (len(problems) + 79) // 80)  # About every 10% of validation batches.
        if pool is not None:
            result = pool.evaluate_validation_distributed(
                bias,
                problems,
                max_gen_tokens=max_length,
                reward_mode=reward_mode,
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
                reward_mode=reward_mode,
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
        elapsed = time.perf_counter() - t0
        log.info(
            "Validation pass %d done: %s | val_correctness=%.4f val_reward=%.4f val_len=%.2f elapsed=%.1fs",
            eval_calls,
            label,
            float(result["val_correctness"]),
            float(result["val_mean_reward"]),
            float(result["val_mean_gen_length"]),
            elapsed,
        )
        return result

    def _transform_bias_for_eval(vec: torch.Tensor) -> torch.Tensor:
        if is_triplet_series_ckpt:
            p = vec[:, 0]
            p2 = vec[:, 1]
            p3 = vec[:, 2]
            scaled = p + (p2 / 2.0) + (p3 / 6.0)
        else:
            scaled = vec
        return center_delta(scaled) if mean_zero else scaled

    cluster_map = None
    k_clusters = 0
    best_ffn_paths: dict[str, str] = {}
    initial_plot_row: dict[str, object] = {
        "step": checkpoint_step,
        "cumulative_reward_evals": checkpoint_step,
        "checkpoint": str(cp),
    }
    baseline_metrics: dict[str, float] | None = None
    baseline_row: dict[str, object] | None = None
    if eval_checkpoint_zero:
        zero_bias = torch.zeros(runtime_vocab_size, dtype=torch.float32)
        baseline_metrics = _eval_bias(zero_bias, label="baseline/checkpoint_0")
        baseline_row = {
            "step": 0,
            "cumulative_reward_evals": 0,
            "checkpoint": 0,
            "tag": "checkpoint_0_baseline",
            "val_correctness": baseline_metrics["val_correctness"],
            "val_mean_reward": baseline_metrics["val_mean_reward"],
            "val_mean_gen_length": baseline_metrics["val_mean_gen_length"],
            "val_num_correct": baseline_metrics["val_num_correct"],
        }
    else:
        log.info("Skipping checkpoint-0 baseline evaluation (EVAL_CF_EVAL_CHECKPOINT_ZERO=n)")
    if mode_cluster:
        cluster_map_path = get_str(cfg, "EVAL_CF_CLUSTER_MAP_PATH", "")
        if not cluster_map_path or not Path(cluster_map_path).exists():
            raise FileNotFoundError(f"EVAL_CF_MODE_CLUSTER enabled but cluster map missing: {cluster_map_path!r}")
        cluster_map = np.load(cluster_map_path).astype(np.int64)
        if cluster_map.shape[0] < runtime_vocab_size:
            raise ValueError("Cluster map smaller than tokenizer vocab")
        if cluster_map.shape[0] > runtime_vocab_size:
            cluster_map = cluster_map[:runtime_vocab_size]
        k_clusters = int(cluster_map.max()) + 1
        log.info("Cluster mode enabled with K=%d clusters from %s", k_clusters, cluster_map_path)

    if mode_raw:
        log.info("Evaluating RAW mode")
        for head, vec in head_vectors.items():
            bias = _transform_bias_for_eval(vec)
            metrics = _eval_bias(bias, label=f"raw/{head}")
            entry[f"val_correctness_{head}_raw"] = metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_raw"] = metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_raw"] = metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_raw"] = metrics["val_num_correct"]
            k_corr, k_reward, k_len = _metric_keys(head, "raw")
            initial_plot_row[k_corr] = metrics["val_correctness"]
            initial_plot_row[k_reward] = metrics["val_mean_reward"]
            initial_plot_row[k_len] = metrics["val_mean_gen_length"]
            if baseline_row is not None and baseline_metrics is not None:
                baseline_row[k_corr] = baseline_metrics["val_correctness"]
                baseline_row[k_reward] = baseline_metrics["val_mean_reward"]
                baseline_row[k_len] = baseline_metrics["val_mean_gen_length"]

    if mode_cluster and cluster_map is not None:
        log.info("Evaluating CLUSTER mode")
        for head, vec in head_vectors.items():
            agg = _cluster_aggregate(vec.cpu().numpy().astype(np.float64), cluster_map, k_clusters)
            bias = torch.from_numpy(agg).float()
            bias = _transform_bias_for_eval(bias)
            metrics = _eval_bias(bias, label=f"cluster/{head}")
            entry[f"val_correctness_{head}_cluster"] = metrics["val_correctness"]
            entry[f"val_mean_reward_{head}_cluster"] = metrics["val_mean_reward"]
            entry[f"val_mean_gen_length_{head}_cluster"] = metrics["val_mean_gen_length"]
            entry[f"val_num_correct_{head}_cluster"] = metrics["val_num_correct"]
            k_corr, k_reward, k_len = _metric_keys(head, "cluster")
            initial_plot_row[k_corr] = metrics["val_correctness"]
            initial_plot_row[k_reward] = metrics["val_mean_reward"]
            initial_plot_row[k_len] = metrics["val_mean_gen_length"]
            if baseline_row is not None and baseline_metrics is not None:
                baseline_row[k_corr] = baseline_metrics["val_correctness"]
                baseline_row[k_reward] = baseline_metrics["val_mean_reward"]
                baseline_row[k_len] = baseline_metrics["val_mean_gen_length"]

    if mode_ffn:
        for head in head_vectors.keys():
            k_corr, k_reward, k_len = _metric_keys(head, "ffn")
            if baseline_row is not None and baseline_metrics is not None:
                baseline_row[k_corr] = baseline_metrics["val_correctness"]
                baseline_row[k_reward] = baseline_metrics["val_mean_reward"]
                baseline_row[k_len] = baseline_metrics["val_mean_gen_length"]

    if baseline_row is not None and baseline_metrics is not None:
        metrics_writer.write(baseline_row)
        metrics_writer._fp.flush()
        log.info(
            "Checkpoint 0 baseline: correctness=%.4f (%d/%d)",
            float(baseline_metrics["val_correctness"]),
            int(baseline_metrics["val_num_correct"]),
            int(baseline_metrics["val_total"]),
        )
        _update_plot(step=0)

    if len(initial_plot_row) > 3:
        metrics_writer.write(initial_plot_row)
        metrics_writer._fp.flush()
        _update_plot(step=checkpoint_step)
        if plot_writer is not None:
            log.info("Wrote initial metrics row and refreshed plots")
        else:
            log.info("Wrote initial metrics row (plotting disabled)")

    if mode_ffn:
        from encoder_model import materialize_bias_vector
        from pca_embeddings import extract_and_reduce
        log.info("Evaluating FFN mode")

        pca_enable = get_bool(cfg, "EVAL_CF_FFN_PCA_ENABLE", True)
        pca_dim = get_int(cfg, "EVAL_CF_FFN_PCA_DIM", 128)
        pca_whiten = get_bool(cfg, "EVAL_CF_FFN_PCA_WHITEN", False)
        pca_seed = get_int(cfg, "EVAL_CF_FFN_PCA_RANDOM_STATE", 42)
        reduced, _pca, _raw_emb = extract_and_reduce(
            model_name,
            pca_enable,
            pca_dim,
            pca_whiten,
            pca_seed,
            device="cpu",
            trust_remote_code=trust_remote,
        )
        reduced = reduced[:runtime_vocab_size]
        ffn_device = next(model.parameters()).device if model is not None else device
        reduced_t = torch.from_numpy(reduced).float().to(ffn_device)
        log.info("FFN features ready: dim=%d device=%s", reduced_t.shape[1], ffn_device)

        num_ffn_epochs = get_int(
            cfg,
            "EVAL_CF_FFN_NUM_EPOCHS",
            get_int(cfg, "EVAL_CF_FFN_MAX_EPOCHS", 1000),
        )
        if num_ffn_epochs <= 0:
            raise ValueError(f"EVAL_CF_FFN_NUM_EPOCHS must be > 0, got {num_ffn_epochs}")
        val_interval = get_int(cfg, "EVAL_CF_FFN_VAL_INTERVAL", 50)
        if val_interval <= 0:
            raise ValueError(f"EVAL_CF_FFN_VAL_INTERVAL must be > 0, got {val_interval}")
        delta_l2_coef = eval_cf_ffn_delta_l2_coef
        effective_ffn_batch_size = (
            0
            if eval_cf_ffn_batch_size <= 0 or eval_cf_ffn_batch_size >= int(reduced_t.shape[0])
            else eval_cf_ffn_batch_size
        )
        log.info(
            "FFN mode: exact epochs=%d, validation interval=%d, delta-output L2 coefficient=%g, "
            "batch_size=%s, early_stop=%s (patience=%d)",
            num_ffn_epochs,
            val_interval,
            delta_l2_coef,
            "full-batch" if effective_ffn_batch_size == 0 else str(effective_ffn_batch_size),
            eval_cf_ffn_early_stop_enable,
            eval_cf_ffn_early_stop_patience,
        )

        for head, vec in head_vectors.items():
            log.info("Training FFN for head=%s", head)
            ffn, opt, ffn_cfg = _build_ffn_from_cfg(cfg, "EVAL_CF", reduced_t.shape[1], ffn_device)
            target_vec = _transform_bias_for_eval(vec)
            targets_t = target_vec.to(ffn_device)
            k_corr, k_reward, k_len = _metric_keys(head, "ffn")
            best_correctness = float("-inf")

            def _on_interval_eval(epoch: int, total_loss: float, mse_loss: float, l2_loss: float):
                bias = materialize_bias_vector(ffn, reduced_t, center=False)
                bias = _transform_bias_for_eval(bias)
                return _eval_bias(bias, label=f"ffn/{head}/epoch_{epoch}")

            streaming_snaps: list[dict[str, float | int | dict]] = []

            def _stream_interval_row(epoch: int, total_loss: float, mse_loss: float, l2_loss: float):
                metrics = _on_interval_eval(epoch, total_loss, mse_loss, l2_loss)
                plot_step = int(checkpoint_step + int(epoch))
                interval_entry: dict[str, object] = {
                    "checkpoint": str(cp),
                    "step": plot_step,
                    "cumulative_reward_evals": plot_step,
                    "ffn_epoch": int(epoch),
                    "ffn_head": head,
                    f"encoder_loss_{head}_ffn": float(total_loss),
                    f"encoder_loss_mse_{head}_ffn": float(mse_loss),
                    f"encoder_loss_l2_{head}_ffn": float(l2_loss),
                    f"ffn_delta_l2_coef_{head}": delta_l2_coef,
                    f"ffn_config_{head}": ffn_cfg,
                }
                interval_entry[k_corr] = metrics["val_correctness"]
                interval_entry[k_reward] = metrics["val_mean_reward"]
                interval_entry[k_len] = metrics["val_mean_gen_length"]
                if head == "q":
                    interval_entry["val_num_correct_ffn"] = metrics["val_num_correct"]
                elif head == "logz":
                    interval_entry["val_num_correct_ffn_logz"] = metrics["val_num_correct"]
                interval_entry["val_correctness"] = interval_entry[k_corr]
                interval_entry["val_mean_reward"] = interval_entry[k_reward]
                interval_entry["val_mean_gen_length"] = interval_entry[k_len]
                interval_entry["val_num_correct"] = (
                    interval_entry.get("val_num_correct_ffn")
                    if head == "q"
                    else interval_entry.get("val_num_correct_ffn_logz")
                )

                metrics_writer.write(interval_entry)
                metrics_writer._fp.flush()
                _update_plot(step=plot_step)
                log.info("Wrote FFN interval metrics online: head=%s epoch=%d", head, int(epoch))

                nonlocal best_correctness
                current_correctness = float(metrics["val_correctness"])
                if save_best_ffn and current_correctness > best_correctness:
                    best_correctness = current_correctness
                    best_path = best_ffn_dir / f"best_ffn_{head}.pt"
                    best_payload = {
                        "checkpoint": str(cp),
                        "step": checkpoint_step,
                        "head": head,
                        "ffn_epoch": int(epoch),
                        "model_state": _state_dict_to_cpu(ffn.state_dict()),
                        "ffn_config": ffn_cfg,
                        "metrics": {
                            "val_correctness": current_correctness,
                            "val_mean_reward": float(metrics["val_mean_reward"]),
                            "val_mean_gen_length": float(metrics["val_mean_gen_length"]),
                            "val_num_correct": int(metrics["val_num_correct"]),
                            "val_total": int(metrics["val_total"]),
                        },
                        "losses": {
                            "total_loss": float(total_loss),
                            "mse_loss": float(mse_loss),
                            "l2_loss": float(l2_loss),
                            "delta_l2_coef": float(delta_l2_coef),
                        },
                    }
                    torch.save(best_payload, best_path)
                    best_ffn_paths[head] = str(best_path)
                    log.info(
                        "Saved new best FFN: head=%s epoch=%d val_correctness=%.4f",
                        head,
                        int(epoch),
                        current_correctness,
                    )

                streaming_snaps.append(
                    {
                        "epoch": int(epoch),
                        "total_loss": float(total_loss),
                        "mse_loss": float(mse_loss),
                        "l2_loss": float(l2_loss),
                        "metrics": metrics,
                    }
                )
                return metrics

            _fit_ffn_with_intervals(
                ffn=ffn,
                optimizer=opt,
                reduced_t=reduced_t,
                targets_t=targets_t,
                num_epochs=num_ffn_epochs,
                val_interval=val_interval,
                delta_l2_coef=delta_l2_coef,
                on_interval_eval=_stream_interval_row,
                batch_size=effective_ffn_batch_size,
                early_stop_enable=eval_cf_ffn_early_stop_enable,
                early_stop_patience=eval_cf_ffn_early_stop_patience,
            )

            if not streaming_snaps:
                raise RuntimeError(
                    f"Internal error: no FFN validation snapshots collected for head={head}"
                )
            final_snap = streaming_snaps[-1]
            final_metrics = final_snap["metrics"]
            entry[f"encoder_loss_{head}_ffn"] = float(final_snap["total_loss"])
            entry[f"encoder_loss_mse_{head}_ffn"] = float(final_snap["mse_loss"])
            entry[f"encoder_loss_l2_{head}_ffn"] = float(final_snap["l2_loss"])
            entry[f"ffn_delta_l2_coef_{head}"] = delta_l2_coef
            entry[k_corr] = final_metrics["val_correctness"]
            entry[k_reward] = final_metrics["val_mean_reward"]
            entry[k_len] = final_metrics["val_mean_gen_length"]
            if head == "q":
                entry["val_num_correct_ffn"] = final_metrics["val_num_correct"]
            elif head == "logz":
                entry["val_num_correct_ffn_logz"] = final_metrics["val_num_correct"]
            entry[f"ffn_config_{head}"] = ffn_cfg
            if save_best_ffn and head in best_ffn_paths:
                entry[f"best_ffn_path_{head}"] = best_ffn_paths[head]

        if save_best_ffn and best_ffn_paths:
            with open(best_ffn_dir / "best_ffn_index.json", "w") as f:
                json.dump(best_ffn_paths, f, indent=2, sort_keys=True)

    # canonical fields for summary sorting
    for key in sorted(entry.keys()):
        if key.startswith("val_correctness_"):
            suffix = key[len("val_correctness_") :]
            entry["val_correctness"] = entry[key]
            entry["val_mean_reward"] = entry.get(f"val_mean_reward_{suffix}")
            entry["val_mean_gen_length"] = entry.get(f"val_mean_gen_length_{suffix}")
            entry["val_num_correct"] = entry.get(f"val_num_correct_{suffix}")
            break

    metrics_writer.write(entry)
    metrics_writer.close()
    _update_plot(step=checkpoint_step)
    if plot_writer is not None:
        log.info("Wrote final metrics row and refreshed plots")
    else:
        log.info("Wrote final metrics row (plotting disabled)")

    df = pd.DataFrame([entry])
    df.to_csv(out_dir / "summary.csv", index=False)
    df.to_json(out_dir / "summary.json", orient="records", indent=2)

    with open(out_dir / "best_checkpoint.txt", "w") as f:
        f.write(str(cp))

    if pool is not None:
        log.info("Shutting down GPU worker pool")
        pool.shutdown()

    if model is not None:
        del model
        torch.cuda.empty_cache()

    print("\n=== eval-closed-form-cp summary ===")
    summary_cols = ["checkpoint", "val_correctness", "val_num_correct", "val_mean_gen_length"]
    available_summary_cols = [c for c in summary_cols if c in df.columns]
    print(df[available_summary_cols].to_string(index=False))
    print(f"Artifacts: {out_dir}")
    return {"out_dir": str(out_dir), "summary": entry}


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
