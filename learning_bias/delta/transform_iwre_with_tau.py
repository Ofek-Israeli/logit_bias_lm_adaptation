#!/usr/bin/env python3
"""Apply exact tau transform to an IWRE .pt vector.

For each component y in input vector:
    log(1 + (exp(1/tau) - 1) * y)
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
            f"Expected exactly one tensor in dict, found {len(candidates)}. "
            f"Keys: {list(obj.keys())}"
        )
    raise TypeError(f"Unsupported .pt object type: {type(obj)}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transform a .pt vector componentwise with "
            "log(1 + (exp(1/tau)-1) * input_y)."
        )
    )
    parser.add_argument("--input-pt", required=True, help="Path to input .pt file")
    parser.add_argument("--tau", type=float, required=True, help="Tau (must be > 0)")
    parser.add_argument("--output-pt", required=True, help="Path to output .pt file")
    parser.add_argument(
        "--expected-size",
        type=int,
        default=0,
        help="Expected flattened vector length (0 infers from input tensor).",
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

    tensor = _load_tensor(input_path).detach().to(torch.float64).flatten()
    if expected_size > 0 and tensor.numel() != expected_size:
        raise ValueError(
            f"Input vector size mismatch: expected {expected_size}, got {tensor.numel()} "
            f"(from {input_path})."
        )

    # Exact exponential evaluation per request (no approximation).
    scale = math.exp(1.0 / tau) - 1.0
    inside = 1.0 + (scale * tensor)
    invalid_mask = inside <= 0
    if bool(torch.any(invalid_mask)):
        invalid_count = int(invalid_mask.sum().item())
        min_inside = float(torch.min(inside).item())
        raise ValueError(
            "Invalid log1p/log domain encountered: "
            f"{invalid_count} entries have 1 + (exp(1/tau)-1)*x <= 0; "
            f"minimum value was {min_inside}."
        )

    transformed = torch.log(inside).to(torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(transformed, output_path)

    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"tau: {tau}")
    print(f"input_shape: {tuple(tensor.shape)}")
    print(f"output_shape: {tuple(transformed.shape)}")
    print(f"output_dtype: {transformed.dtype}")
    print(f"output_min: {float(transformed.min().item()):.10f}")
    print(f"output_max: {float(transformed.max().item()):.10f}")


if __name__ == "__main__":
    main()
