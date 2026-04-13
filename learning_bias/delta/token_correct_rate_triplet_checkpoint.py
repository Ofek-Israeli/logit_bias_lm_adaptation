#!/usr/bin/env python3
"""Convert token_correct_rate checkpoint into a triplet-series checkpoint.

For each token with base probability p (read from checkpoint["delta"]), this emits:
    [p, p(1-p), p(1-p)(1-2p)]

The output checkpoint stores this triplet tensor for delta/z/logz with shape:
    [vocab_size, 3]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import load_checkpoint, save_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

TRIPLET_FORMAT_TAG = "token_triplet_taylor3"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a token-correct-rate checkpoint into triplet form "
            "[p, p(1-p), p(1-p)(1-2p)] with shape [vocab, 3]."
        )
    )
    parser.add_argument(
        "--input-pt",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/token_correct_rate_checkpoint.pt",
        help="Input checkpoint path (.pt) containing a 1D delta vector of probabilities p.",
    )
    parser.add_argument(
        "--output-pt",
        default="/workspace/ofek-lm-evaluation-harness/learning_bias/token_correct_rate_triplet_checkpoint.pt",
        help="Output checkpoint path (.pt) with triplet tensors.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=-1,
        help="Override step in output checkpoint. Use -1 to preserve input step.",
    )
    return parser.parse_args()


def _to_1d_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D probability vector in 'delta', got shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input probability vector contains non-finite values")
    return arr


def _build_triplet(p: np.ndarray) -> np.ndarray:
    p1 = p
    p2 = p * (1.0 - p)
    p3 = p2 * (1.0 - 2.0 * p)
    triplet = np.stack([p1, p2, p3], axis=1).astype(np.float32, copy=False)
    if triplet.ndim != 2 or triplet.shape[1] != 3:
        raise ValueError(f"Triplet tensor must have shape [vocab, 3], got {triplet.shape}")
    if not np.isfinite(triplet).all():
        raise ValueError("Triplet tensor contains non-finite values")
    return triplet


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input_pt).expanduser().resolve()
    output_path = Path(args.output_pt).expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"--input-pt not found: {input_path}")

    ckpt = load_checkpoint(input_path)
    if not isinstance(ckpt, dict):
        raise ValueError("Input checkpoint must be a dict-style .pt checkpoint")
    if "delta" not in ckpt:
        raise ValueError("Input checkpoint missing required key: 'delta'")

    p = _to_1d_numpy(ckpt["delta"])
    triplet = _build_triplet(p)
    step = int(ckpt.get("step", 0) if args.step < 0 else args.step)

    src_meta = ckpt.get("metadata") if isinstance(ckpt.get("metadata"), dict) else {}
    metadata = dict(src_meta)
    metadata.update(
        {
            "schema_version": "token_correct_rate_triplet_v1",
            "value_domain": "delta",
            "bias_series_format": TRIPLET_FORMAT_TAG,
            "triplet_definition": "[p, p(1-p), p(1-p)(1-2p)]",
            "triplet_axis": 1,
            "source_checkpoint": str(input_path),
            "source_schema_version": src_meta.get("schema_version", ""),
            "source_vector_shape": list(p.shape),
            "output_vector_shape": list(triplet.shape),
        }
    )

    # Use separate arrays so safetensors does not reject shared backing storage.
    delta_vec = triplet.copy()
    z_vec = triplet.copy()
    logz_vec = triplet.copy()
    save_checkpoint(
        output_path,
        step=step,
        delta=delta_vec,
        metadata=metadata,
        z_values=z_vec,
        logz_values=logz_vec,
    )
    log.info("Saved triplet checkpoint: %s", output_path)
    log.info("Saved safetensors: %s", output_path.with_suffix(".safetensors"))
    log.info("Triplet shape=%s", tuple(triplet.shape))


if __name__ == "__main__":
    main()
