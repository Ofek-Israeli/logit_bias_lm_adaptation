"""Checkpoint save/load utilities using torch + safetensors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file as st_save_file


def save_checkpoint(
    path: str | Path,
    step: int,
    delta: torch.Tensor | np.ndarray,
    metadata: dict,
    optimizer_state: dict | None = None,
    delta_logz: torch.Tensor | np.ndarray | None = None,
    z_values: torch.Tensor | np.ndarray | None = None,
    logz_values: torch.Tensor | np.ndarray | None = None,
    correct_incorrect_counts: torch.Tensor | np.ndarray | None = None,
) -> Path:
    """Save a checkpoint: .pt for full state, .safetensors for delta only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(delta, np.ndarray):
        delta = torch.from_numpy(delta)

    payload = {
        "step": step,
        "delta": delta,
        "metadata": metadata,
    }
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state

    st_tensors = {"delta": delta.contiguous()}

    if delta_logz is not None:
        if isinstance(delta_logz, np.ndarray):
            delta_logz = torch.from_numpy(delta_logz)
        payload["delta_logz"] = delta_logz
        st_tensors["delta_logz"] = delta_logz.contiguous()

    if z_values is not None:
        if isinstance(z_values, np.ndarray):
            z_values = torch.from_numpy(z_values)
        payload["z"] = z_values
        st_tensors["z"] = z_values.contiguous()

    if logz_values is not None:
        if isinstance(logz_values, np.ndarray):
            logz_values = torch.from_numpy(logz_values)
        payload["logz"] = logz_values
        st_tensors["logz"] = logz_values.contiguous()

    if correct_incorrect_counts is not None:
        if isinstance(correct_incorrect_counts, np.ndarray):
            correct_incorrect_counts = torch.from_numpy(correct_incorrect_counts)
        payload["correct_incorrect_counts"] = correct_incorrect_counts
        st_tensors["correct_incorrect_counts"] = correct_incorrect_counts.contiguous()

    torch.save(payload, path)

    st_path = path.with_suffix(".safetensors")
    st_save_file(st_tensors, str(st_path))

    return path


def load_checkpoint(path: str | Path) -> dict:
    """Load a .pt checkpoint."""
    return torch.load(str(path), map_location="cpu", weights_only=False)


def compute_checkpoint_schedule(total_planned_evals: int, num_checkpoints: int) -> list[int]:
    """Return a list of evenly-spaced cumulative-eval thresholds.

    The last threshold always equals ``total_planned_evals`` so the final
    state is always checkpointed.  Returns an empty list when
    ``num_checkpoints <= 0``.
    """
    if num_checkpoints <= 0:
        return []
    if num_checkpoints == 1:
        return [total_planned_evals]
    interval = total_planned_evals / num_checkpoints
    thresholds = [round(interval * (i + 1)) for i in range(num_checkpoints)]
    thresholds[-1] = total_planned_evals
    return thresholds


def save_metadata(path: str | Path, metadata: dict) -> None:
    """Save metadata as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def enrich_bias_metadata(
    metadata: dict,
    *,
    value_domain: str,
    pipeline_mode: str,
    z_exp_formula: str = "exp_r_over_tau",
    paper_faithful_mode: bool = True,
    ffn_target_space: str | None = None,
    ffn_output_postprocess: dict | None = None,
    schema_version: str = "paper_logz_v1",
    compat_target_phaseout: str | None = None,
) -> dict:
    """Return metadata with domain-aware pipeline fields attached."""
    out = dict(metadata)
    out.update(
        {
            "value_domain": value_domain,
            "pipeline_mode": pipeline_mode,
            "z_exp_formula": z_exp_formula,
            "unseen_token_mode": "zero_delta",
            "centering_support": "observed_only",
            "log_stabilization_enabled": False,
            "log_stabilization_epsilon": None,
            "paper_faithful_mode": bool(paper_faithful_mode),
            "schema_version": schema_version,
        }
    )
    if ffn_target_space is not None:
        out["ffn_target_space"] = ffn_target_space
    if ffn_output_postprocess is not None:
        out["ffn_output_postprocess"] = dict(ffn_output_postprocess)
    if compat_target_phaseout:
        out["compat_target_phaseout"] = compat_target_phaseout
    return out
