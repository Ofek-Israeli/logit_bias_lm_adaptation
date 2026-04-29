#!/usr/bin/env python3
"""Transform A/B tensor with tau: out(y) = ln(A(y) + exp(1/tau) * B(y)).

Input tensor shape must be [vocab_size, 2], with columns [A, B].
Output tensor shape is [vocab_size].
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch

def _load_tensor(path: Path) -> torch.Tensor:
    obj: Any = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        candidates = [v for v in obj.values() if isinstance(v, torch.Tensor)]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"Expected exactly one tensor in dict, found {len(candidates)}. Keys: {list(obj.keys())}"
        )
    raise TypeError(f"Unsupported .pt object type: {type(obj)}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform [A,B] tensor with out=log(A + exp(1/tau)*B)."
    )
    parser.add_argument("--input-pt", required=True, help="Path to input A/B .pt file.")
    parser.add_argument("--tau", type=float, required=True, help="Tau (must be > 0).")
    parser.add_argument("--output-pt", required=True, help="Path to output .pt file.")
    parser.add_argument(
        "--expected-size",
        type=int,
        default=0,
        help="Expected first dimension size (0 infers from input tensor).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input_pt)
    output_path = Path(args.output_pt)
    tau = float(args.tau)
    expected_size = int(args.expected_size)

    if tau <= 0:
        raise ValueError(f"--tau must be > 0, got {tau}.")

    tensor = _load_tensor(input_path).detach().to(torch.float64)
    if tensor.ndim != 2:
        raise ValueError(f"Expected rank-2 tensor [vocab,2], got shape {tuple(tensor.shape)}.")
    if tensor.shape[1] != 2:
        raise ValueError(f"Input tensor second dimension must be 2, got shape {tuple(tensor.shape)}.")
    if expected_size > 0 and tensor.shape[0] != expected_size:
        raise ValueError(
            f"Input tensor shape mismatch: expected ({expected_size}, 2), got {tuple(tensor.shape)} "
            f"(from {input_path})."
        )

    scale = math.exp(1.0 / tau)
    transformed_input = tensor[:, 0] + (scale * tensor[:, 1])

    # Unseen tokens from A/B estimation have both A and B exactly zero.
    unseen_mask = (tensor[:, 0] == 0.0) & (tensor[:, 1] == 0.0)
    seen_positive_mask = (~unseen_mask) & (transformed_input > 0.0)
    num_filled_unseen = int(unseen_mask.sum().item())
    if num_filled_unseen > 0 and bool(seen_positive_mask.any()):
        min_seen = torch.min(transformed_input[seen_positive_mask])
        transformed_input = torch.where(unseen_mask, min_seen, transformed_input)

    non_positive = transformed_input <= 0.0
    num_clamped = int(non_positive.sum().item())
    if num_clamped > 0:
        min_positive = torch.finfo(torch.float64).tiny
        transformed_input = torch.where(
            non_positive,
            torch.full_like(transformed_input, min_positive),
            transformed_input,
        )
    transformed = torch.log(transformed_input).to(torch.float32)
    if not bool(torch.isfinite(transformed).all()):
        raise ValueError("Transformed tensor contains non-finite values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(transformed, output_path)

    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"tau: {tau}")
    print(f"input_shape: {tuple(tensor.shape)}")
    print(f"output_shape: {tuple(transformed.shape)}")
    print(f"output_dtype: {transformed.dtype}")
    print(f"num_filled_unseen: {num_filled_unseen}")
    print(f"num_clamped_non_positive: {num_clamped}")
    print(f"output_min: {float(transformed.min().item()):.10f}")
    print(f"output_max: {float(transformed.max().item()):.10f}")


if __name__ == "__main__":
    main()
