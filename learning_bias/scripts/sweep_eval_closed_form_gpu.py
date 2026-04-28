#!/usr/bin/env python3
"""Run a small sweep for eval-closed-form-cp throughput tuning.

This helper executes `make eval-closed-form-cp` repeatedly with different
`BATCH_SIZE` and `WORKER_CHUNK_SIZE` overrides and summarizes throughput
metrics parsed from the run logs.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

DONE_RE = re.compile(
    r"distributed done: .* elapsed=(?P<elapsed>[0-9.]+)s ex/s=(?P<exps>[0-9.]+) tok/s=(?P<tokps>[0-9.]+)"
)


@dataclass
class SweepRow:
    batch_size: int
    worker_chunk_size: int
    elapsed_s: float
    examples_per_sec: float
    tokens_per_sec: float
    wall_s: float


def _parse_csv_ints(raw: str) -> list[int]:
    out: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    if not out:
        raise ValueError("at least one integer value is required")
    return out


def _run_one(learning_bias_dir: Path, cfg_file: str, batch_size: int, worker_chunk_size: int) -> SweepRow:
    cmd = [
        "make",
        f"LB_CONFIG_FILE={cfg_file}",
        "eval-closed-form-cp",
        f"BATCH_SIZE={batch_size}",
        f"WORKER_CHUNK_SIZE={worker_chunk_size}",
    ]
    print(f"\n=== Running: {' '.join(cmd)} ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(learning_bias_dir),
        text=True,
        capture_output=True,
        env=os.environ.copy(),
        check=False,
    )
    wall_s = time.perf_counter() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed (exit={proc.returncode}) for batch={batch_size} chunk={worker_chunk_size}\n"
            f"{combined[-4000:]}"
        )
    matches = list(DONE_RE.finditer(combined))
    if not matches:
        raise RuntimeError(
            f"could not parse throughput metrics for batch={batch_size} chunk={worker_chunk_size}\n"
            f"{combined[-4000:]}"
        )
    m = matches[-1]
    return SweepRow(
        batch_size=batch_size,
        worker_chunk_size=worker_chunk_size,
        elapsed_s=float(m.group("elapsed")),
        examples_per_sec=float(m.group("exps")),
        tokens_per_sec=float(m.group("tokps")),
        wall_s=wall_s,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep eval-closed-form-cp batch/chunk settings")
    parser.add_argument(
        "--learning-bias-dir",
        default=str(Path(__file__).resolve().parents[1]),
        help="Path to learning_bias directory",
    )
    parser.add_argument(
        "--config-file",
        default="configs/gsm8k_eval_closed_form_cp.cfg",
        help="Config file path relative to learning_bias directory",
    )
    parser.add_argument(
        "--batch-sizes",
        default="8,12,16,24",
        help="Comma-separated batch sizes to sweep",
    )
    parser.add_argument(
        "--chunk-sizes",
        default="0,1,2,4",
        help="Comma-separated chunk multipliers for best batch (0 means auto)",
    )
    parser.add_argument(
        "--output-csv",
        default="eval-closed-form-cp-output/sweep_results.csv",
        help="Output CSV path relative to learning_bias directory",
    )
    args = parser.parse_args()

    learning_bias_dir = Path(args.learning_bias_dir).resolve()
    batch_sizes = _parse_csv_ints(args.batch_sizes)
    chunk_multipliers = _parse_csv_ints(args.chunk_sizes)

    rows: list[SweepRow] = []
    for bsz in batch_sizes:
        rows.append(_run_one(learning_bias_dir, args.config_file, bsz, 0))

    best_batch_row = max(rows, key=lambda r: r.tokens_per_sec)
    best_batch = best_batch_row.batch_size
    print(
        f"\nBest batch from phase-1: {best_batch} (tok/s={best_batch_row.tokens_per_sec:.1f})",
        flush=True,
    )

    for mult in chunk_multipliers:
        chunk_size = 0 if mult == 0 else max(1, best_batch * mult)
        rows.append(_run_one(learning_bias_dir, args.config_file, best_batch, chunk_size))

    best_overall = max(rows, key=lambda r: r.tokens_per_sec)
    out_csv = (learning_bias_dir / args.output_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "batch_size",
                "worker_chunk_size",
                "elapsed_s",
                "examples_per_sec",
                "tokens_per_sec",
                "wall_s",
            ]
        )
        for row in rows:
            w.writerow(
                [
                    row.batch_size,
                    row.worker_chunk_size,
                    f"{row.elapsed_s:.3f}",
                    f"{row.examples_per_sec:.3f}",
                    f"{row.tokens_per_sec:.3f}",
                    f"{row.wall_s:.3f}",
                ]
            )

    print("\n=== Sweep summary ===", flush=True)
    for row in rows:
        print(
            f"batch={row.batch_size:>2} chunk={row.worker_chunk_size:>3} "
            f"ex/s={row.examples_per_sec:>7.2f} tok/s={row.tokens_per_sec:>8.1f}",
            flush=True,
        )
    print(
        f"BEST: batch={best_overall.batch_size} chunk={best_overall.worker_chunk_size} "
        f"ex/s={best_overall.examples_per_sec:.2f} tok/s={best_overall.tokens_per_sec:.1f}",
        flush=True,
    )
    print(f"CSV: {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
