#!/usr/bin/env python3
"""Transform C/D tensor with tau and epsilon.

For each token y:
  inside(y) = epsilon^(1/tau) * C(y) + D(y)

If token y is unseen (C(y)==0 and D(y)==0), replace inside(y) with
floor_for_unseen_tokens before log.

Output:
  out(y) = ln(inside(y))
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
        description="Transform [C,D] tensor: log((epsilon^(1/tau))*C + D) with unseen-flooring."
    )
    parser.add_argument("--input-pt", required=True, help="Path to input C/D .pt file.")
    parser.add_argument("--tau", type=float, required=True, help="Tau (must be > 0).")
    parser.add_argument("--epsilon", type=float, required=True, help="Epsilon (must be > 0).")
    parser.add_argument(
        "--floor-for-unseen-tokens",
        type=float,
        required=True,
        help="Value assigned to inside(y) for unseen tokens (must be > 0).",
    )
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
    epsilon = float(args.epsilon)
    floor_for_unseen_tokens = float(args.floor_for_unseen_tokens)
    expected_size = int(args.expected_size)

    if tau <= 0.0:
        raise ValueError(f"--tau must be > 0, got {tau}.")
    if epsilon <= 0.0:
        raise ValueError(f"--epsilon must be > 0, got {epsilon}.")
    if floor_for_unseen_tokens <= 0.0:
        raise ValueError(
            "--floor-for-unseen-tokens must be > 0, "
            f"got {floor_for_unseen_tokens}."
        )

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

    c = tensor[:, 0]
    d = tensor[:, 1]
    unseen_mask = (c == 0.0) & (d == 0.0)

    scale = math.exp(math.log(epsilon) / tau)
    inside = (scale * c) + d
    inside = torch.where(
        unseen_mask,
        torch.full_like(inside, floor_for_unseen_tokens),
        inside,
    )

    non_positive_mask = inside <= 0.0
    num_clamped_non_positive = int(non_positive_mask.sum().item())
    if num_clamped_non_positive > 0:
        min_positive = torch.finfo(torch.float64).tiny
        inside = torch.where(
            non_positive_mask,
            torch.full_like(inside, min_positive),
            inside,
        )

    transformed = torch.log(inside).to(torch.float32)
    if not bool(torch.isfinite(transformed).all()):
        raise ValueError("Transformed tensor contains non-finite values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(transformed, output_path)

    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"tau: {tau}")
    print(f"epsilon: {epsilon}")
    print(f"floor_for_unseen_tokens: {floor_for_unseen_tokens}")
    print(f"input_shape: {tuple(tensor.shape)}")
    print(f"output_shape: {tuple(transformed.shape)}")
    print(f"output_dtype: {transformed.dtype}")
    print(f"num_unseen_tokens_floored: {int(unseen_mask.sum().item())}")
    print(f"num_clamped_non_positive: {num_clamped_non_positive}")
    print(f"output_min: {float(transformed.min().item()):.10f}")
    print(f"output_max: {float(transformed.max().item()):.10f}")


if __name__ == "__main__":
    main()
