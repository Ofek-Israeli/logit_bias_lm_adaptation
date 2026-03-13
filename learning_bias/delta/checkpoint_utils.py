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

    torch.save(payload, path)

    st_path = path.with_suffix(".safetensors")
    st_save_file({"delta": delta.contiguous()}, str(st_path))

    return path


def load_checkpoint(path: str | Path) -> dict:
    """Load a .pt checkpoint."""
    return torch.load(str(path), map_location="cpu", weights_only=False)


def load_delta_safetensors(path: str | Path) -> torch.Tensor:
    """Load only the delta vector from a .safetensors file."""
    tensors = st_load_file(str(path))
    return tensors["delta"]


def extract_step(filename: str) -> int | None:
    """Extract step number from a checkpoint filename like checkpoint_step_000050.pt."""
    m = re.search(r"checkpoint_step_(\d+)", filename)
    return int(m.group(1)) if m else None


def discover_checkpoints(
    root: str | Path,
    glob_pattern: str = "checkpoint_step_*.pt",
) -> list[Path]:
    """Find and sort checkpoints by step number."""
    root = Path(root)
    if not root.exists():
        return []
    found = list(root.rglob(glob_pattern))
    found.sort(key=lambda p: extract_step(p.name) or 0)
    return found


def write_manifest(checkpoints: list[Path], manifest_path: str | Path) -> None:
    """Write a checkpoint manifest as JSONL."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(str(manifest_path), mode="w") as writer:
        for cp in checkpoints:
            step = extract_step(cp.name)
            writer.write(
                {
                    "path": str(cp),
                    "step": step,
                    "filename": cp.name,
                }
            )


def prune_checkpoints(ckpt_dir: str | Path, keep_last: int) -> None:
    """Delete old periodic checkpoints, keeping only the most recent `keep_last`.

    Files named checkpoint_best.pt and checkpoint_final.pt are never pruned.
    """
    if keep_last <= 0:
        return
    ckpt_dir = Path(ckpt_dir)
    periodic = sorted(
        [p for p in ckpt_dir.glob("checkpoint_step_*.pt")
         if "best" not in p.name and "final" not in p.name],
        key=lambda p: extract_step(p.name) or 0,
    )
    to_delete = periodic[:-keep_last] if len(periodic) > keep_last else []
    for p in to_delete:
        p.unlink(missing_ok=True)
        st = p.with_suffix(".safetensors")
        st.unlink(missing_ok=True)


def save_metadata(path: str | Path, metadata: dict) -> None:
    """Save metadata as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
