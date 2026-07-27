#!/usr/bin/env python3
"""Re-score a confirmatory dataset with a different MATH scorer.

Rollout rows already carry ``generated_text_full`` and ``solution``, so changing the
answer-extraction rule does not require regenerating anything. The rewritten rows
set ``correct``/``correctness`` to the new labels (both, so the
``confirmatory_row_utils`` consistency guard passes) and keep the previous labels
under ``correct_lm_eval`` for comparison.

Usage:
    python rescore_confirmatory.py IN.jsonl OUT.jsonl [--scorer flex] [--workers N]
    python rescore_confirmatory.py IN.jsonl --dry-run   # stats only, no output file
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "delta"))

CHUNK_ROWS = 4000


def _score_chunk(args: tuple[str, int, int, int, str]) -> tuple[Counter, list[tuple[int, bool]]]:
    """Score ``num_rows`` rows starting at byte ``offset``; return stats and labels.

    Workers seek directly to their chunk: skipping by line count instead would make
    each worker re-read the whole (multi-GB) prefix.
    """
    path, offset, start_row, num_rows, scorer = args
    from reward import compute_correctness

    stats: Counter = Counter()
    labels: list[tuple[int, bool]] = []
    with open(path, "r", encoding="utf-8") as f:
        f.seek(offset)
        for local_index in range(num_rows):
            line = f.readline()
            if not line:
                break
            row_index = start_row + local_index
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            generated = obj.get("generated_text_full") or obj.get("generated_text") or ""
            problem = {"benchmark": obj.get("benchmark", "")}
            try:
                new_correct = bool(
                    compute_correctness(
                        generated,
                        obj.get("solution", ""),
                        problem=problem,
                        math_scorer=scorer,
                    )
                )
            except Exception:
                new_correct = False
                stats["score_errors"] += 1
            old_correct = bool(obj.get("correct", False))
            labels.append((row_index, new_correct))

            level = str(obj.get("level") or "?")
            stats["n"] += 1
            stats[f"old::{level}::n"] += 1
            stats[f"new::{level}::n"] += 1
            if old_correct:
                stats["old_correct"] += 1
                stats[f"old::{level}::c"] += 1
            if new_correct:
                stats["new_correct"] += 1
                stats[f"new::{level}::c"] += 1
            if new_correct and not old_correct:
                stats["recovered"] += 1
            if old_correct and not new_correct:
                stats["regressed"] += 1
    return stats, labels


def _chunk_offsets(path: Path, chunk_rows: int) -> tuple[int, list[tuple[int, int, int]]]:
    """One pass over *path* recording (byte_offset, start_row, num_rows) per chunk."""
    chunks: list[tuple[int, int, int]] = []
    total = 0
    with open(path, "rb") as f:
        while True:
            offset = f.tell()
            rows_here = 0
            while rows_here < chunk_rows and f.readline():
                rows_here += 1
            if rows_here == 0:
                break
            chunks.append((offset, total, rows_here))
            total += rows_here
    return total, chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output", nargs="?", default=None)
    ap.add_argument("--scorer", default="flex")
    ap.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not args.dry_run and args.output is None:
        ap.error("output path is required unless --dry-run is given")

    print(f"indexing {in_path} ...", flush=True)
    total_rows, offsets = _chunk_offsets(in_path, CHUNK_ROWS)
    chunks = [
        (str(in_path), offset, start_row, num_rows, args.scorer)
        for offset, start_row, num_rows in offsets
    ]
    print(f"rows={total_rows} chunks={len(chunks)} workers={args.workers}", flush=True)

    agg: Counter = Counter()
    new_labels: dict[int, bool] = {}
    with mp.get_context("fork").Pool(processes=args.workers) as pool:
        for done, (stats, labels) in enumerate(
            pool.imap_unordered(_score_chunk, chunks, chunksize=1), start=1
        ):
            agg.update(stats)
            new_labels.update(dict(labels))
            if done % 50 == 0 or done == len(chunks):
                print(
                    f"  scored {done}/{len(chunks)} chunks "
                    f"({agg['n']}/{total_rows} rows)",
                    flush=True,
                )

    n = max(agg["n"], 1)
    print()
    print(f"=== {in_path} ===")
    print(f"rows scored          : {agg['n']}")
    print(f"stored (lm_eval)     : {agg['old_correct']:7d}  {100 * agg['old_correct'] / n:6.3f}%")
    print(f"{args.scorer:<21}: {agg['new_correct']:7d}  {100 * agg['new_correct'] / n:6.3f}%")
    print(f"recovered (new only) : {agg['recovered']:7d}  {100 * agg['recovered'] / n:6.3f}%")
    print(f"regressed (old only) : {agg['regressed']:7d}  {100 * agg['regressed'] / n:6.3f}%")
    print(f"scoring errors       : {agg['score_errors']}")
    print()
    levels = sorted({k.split("::")[1] for k in agg if k.startswith("old::")})
    print(f"{'level':10s} {'n':>7s} {'lm_eval':>9s} {args.scorer:>9s} {'delta':>8s}")
    for level in levels:
        ln = max(agg[f"old::{level}::n"], 1)
        old_pct = 100 * agg[f"old::{level}::c"] / ln
        new_pct = 100 * agg[f"new::{level}::c"] / ln
        print(
            f"{level:10s} {agg[f'old::{level}::n']:7d} {old_pct:8.2f}% "
            f"{new_pct:8.2f}% {new_pct - old_pct:+7.2f}"
        )

    summary = {
        "input": str(in_path),
        "scorer": args.scorer,
        "rows": int(agg["n"]),
        "correct_lm_eval": int(agg["old_correct"]),
        "correct_rescored": int(agg["new_correct"]),
        "rate_lm_eval": agg["old_correct"] / n,
        "rate_rescored": agg["new_correct"] / n,
        "recovered": int(agg["recovered"]),
        "regressed": int(agg["regressed"]),
        "score_errors": int(agg["score_errors"]),
        "by_level": {
            level: {
                "n": int(agg[f"old::{level}::n"]),
                "correct_lm_eval": int(agg[f"old::{level}::c"]),
                "correct_rescored": int(agg[f"new::{level}::c"]),
            }
            for level in levels
        },
    }

    if args.dry_run:
        summary_path = in_path.parent / f"rescore_{args.scorer}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSummary: {summary_path}")
        return 0

    out_path = Path(args.output)
    print(f"\nwriting {out_path} ...", flush=True)
    written = 0
    with (
        open(in_path, "r", encoding="utf-8") as fin,
        open(out_path, "w", encoding="utf-8") as fout,
    ):
        for row_index, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            new_correct = bool(new_labels[row_index])
            obj["correct_lm_eval"] = bool(obj.get("correct", False))
            obj["correct"] = new_correct
            obj["correctness"] = new_correct
            obj["math_scorer"] = args.scorer
            fout.write(json.dumps(obj) + "\n")
            written += 1
            if written % 100000 == 0:
                print(f"  wrote {written}/{total_rows}", flush=True)
    print(f"wrote {written} rows -> {out_path}")

    summary["output"] = str(out_path)
    summary_path = out_path.parent / f"rescore_{args.scorer}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
