#!/usr/bin/env python3
"""Load every checkpoint .pt file and report keys, shapes, dtypes, and basic stats."""
import sys
import torch
from pathlib import Path

BASE = Path(__file__).resolve().parent

EXPERIMENTS = {
    "corr_deltas": "corr_deltas/outputs/learn_deltas_corr/checkpoints",
    "corr_len_deltas": "corr_len_deltas/outputs/learn_deltas_corr_len/checkpoints",
    "corr_reinforce": "corr_reinforce/outputs/reinforce_corr/checkpoints",
    "corr_len_reinforce": "corr_len_reinforce/outputs/reinforce_corr_len/checkpoints",
}


def describe_value(v, indent=4):
    prefix = " " * indent
    if isinstance(v, torch.Tensor):
        stats = f"min={v.min().item():.6g}, max={v.max().item():.6g}, mean={v.float().mean().item():.6g}"
        return f"{prefix}Tensor  shape={list(v.shape)}  dtype={v.dtype}  {stats}"
    elif isinstance(v, dict):
        lines = [f"{prefix}dict with {len(v)} keys:"]
        for k2, v2 in v.items():
            lines.append(f"{prefix}  '{k2}': {describe_value(v2, indent + 4).strip()}")
        return "\n".join(lines)
    elif isinstance(v, (list, tuple)):
        return f"{prefix}{type(v).__name__} len={len(v)}"
    else:
        s = str(v)
        if len(s) > 120:
            s = s[:120] + "..."
        return f"{prefix}{type(v).__name__}: {s}"


def check_file(pt_path):
    print(f"\n  {pt_path.name}")
    try:
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"    ERROR loading: {e}")
        return False

    if isinstance(data, dict):
        for key in sorted(data.keys()):
            print(f"    '{key}': {describe_value(data[key]).strip()}")
    elif isinstance(data, torch.Tensor):
        print(f"    (bare tensor) {describe_value(data).strip()}")
    else:
        print(f"    type={type(data).__name__}")
    return True


def main():
    ok_total, fail_total = 0, 0
    for exp_name, rel_dir in EXPERIMENTS.items():
        ckpt_dir = BASE / rel_dir
        print(f"\n{'='*70}")
        print(f"Experiment: {exp_name}")
        print(f"Directory:  {ckpt_dir}")
        if not ckpt_dir.exists():
            print("  DIRECTORY NOT FOUND")
            continue
        pts = sorted(p for p in ckpt_dir.glob("*.pt") if "_state" not in p.name)
        if not pts:
            print("  No checkpoint .pt files (excluding _state)")
            continue
        for pt in pts:
            ok = check_file(pt)
            if ok:
                ok_total += 1
            else:
                fail_total += 1

    print(f"\n{'='*70}")
    print(f"Total: {ok_total} OK, {fail_total} FAILED")
    if fail_total:
        sys.exit(1)


if __name__ == "__main__":
    main()
