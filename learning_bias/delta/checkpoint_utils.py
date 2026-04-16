"""Checkpoint save/load/discover utilities using torch + safetensors + jsonlines."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonlines
import numpy as np
import torch
from safetensors.torch import load_file as st_load_file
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


def load_delta_safetensors(path: str | Path) -> torch.Tensor:
    """Load only the delta vector from a .safetensors file."""
    tensors = st_load_file(str(path))
    return tensors["delta"]


def extract_checkpoint_number(filename: str) -> int | None:
    """Extract the numeric key from a checkpoint filename.

    Supports checkpoint_evals_NNNNNNNN.pt, checkpoint_step_NNNNNN.pt,
    and checkpoint_epoch_NNNN.pt.
    """
    m = re.search(r"checkpoint_(?:evals|step|epoch)_(\d+)", filename)
    return int(m.group(1)) if m else None


# Keep old name as alias for external callers
extract_step = extract_checkpoint_number


_VARIANT_SUFFIXES = ("_beta", "_raw", "_ffn", "_ffn_logz", "_cluster", "_state")


def discover_checkpoints(
    root: str | Path,
    glob_pattern: str = "checkpoint_evals_*",
) -> list[Path]:
    """Find and sort *main* checkpoints by their numeric key.

    Variant files (e.g. _beta.pt, _raw.pt, _ffn.pt, _cluster.pt, _state.pt)
    are filtered out so that only the primary checkpoint per step is returned.
    """
    root = Path(root)
    if not root.exists():
        return []
    found = []
    for p in root.rglob(glob_pattern):
        if p.suffix != ".pt":
            continue
        stem = p.stem
        if any(stem.endswith(s) for s in _VARIANT_SUFFIXES):
            continue
        found.append(p)
    found.sort(key=lambda p: extract_checkpoint_number(p.name) or 0)
    return found


def write_manifest(checkpoints: list[Path], manifest_path: str | Path) -> None:
    """Write a checkpoint manifest as JSONL."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(manifest_path), mode="w") as writer:
        for cp in checkpoints:
            num = extract_checkpoint_number(cp.name)
            writer.write(
                {
                    "path": str(cp),
                    "checkpoint_number": num,
                    "filename": cp.name,
                }
            )


def prune_checkpoints(ckpt_dir: str | Path, keep_last: int) -> None:
    """Delete old periodic checkpoint *groups*, keeping the most recent `keep_last`.

    A checkpoint group is all files sharing the same checkpoint number (e.g.
    checkpoint_evals_00000008.pt, _beta.pt, _raw.pt, _ffn.pt, .safetensors).
    Files named checkpoint_best* and checkpoint_final* are never pruned.
    """
    if keep_last <= 0:
        return
    ckpt_dir = Path(ckpt_dir)

    groups: dict[int, list[Path]] = {}
    for pattern in ("checkpoint_evals_*.pt", "checkpoint_step_*.pt", "checkpoint_epoch_*.pt"):
        for p in ckpt_dir.glob(pattern):
            if "best" in p.name or "final" in p.name:
                continue
            num = extract_checkpoint_number(p.name)
            if num is not None:
                groups.setdefault(num, []).append(p)
                st = p.with_suffix(".safetensors")
                if st.exists() and st not in groups[num]:
                    groups[num].append(st)

    sorted_nums = sorted(groups.keys())
    nums_to_delete = sorted_nums[:-keep_last] if len(sorted_nums) > keep_last else []
    for num in nums_to_delete:
        for p in groups[num]:
            p.unlink(missing_ok=True)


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


def discover_latest_state(ckpt_dir: str | Path) -> Path | None:
    """Find the latest ``*_state.pt`` in a checkpoint directory."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    candidates = sorted(
        ckpt_dir.glob("checkpoint_evals_*_state.pt"),
        key=lambda p: extract_checkpoint_number(p.name) or 0,
    )
    return candidates[-1] if candidates else None


def discover_latest_variant(ckpt_dir: str | Path, suffix: str) -> Path | None:
    """Find the latest periodic checkpoint variant by suffix.

    Example suffix values: ``"_ffn"``, ``"_ffn_logz"``, ``"_state"``.
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    if not suffix.startswith("_"):
        suffix = f"_{suffix}"
    pattern = f"checkpoint_evals_*{suffix}.pt"
    candidates = sorted(
        ckpt_dir.glob(pattern),
        key=lambda p: extract_checkpoint_number(p.name) or 0,
    )
    return candidates[-1] if candidates else None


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
