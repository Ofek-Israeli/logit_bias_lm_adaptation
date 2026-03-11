#!/usr/bin/env python3
"""Summarize lm-eval results from a run directory using pandas."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def find_latest_run(output_root: str = "eval/outputs") -> Path | None:
    """Find the most recently modified results JSON under output_root."""
    root = Path(output_root)
    if not root.exists():
        return None
    results_files = sorted(root.rglob("results*.json"), key=lambda p: p.stat().st_mtime)
    return results_files[-1] if results_files else None


def summarize(results_path: Path) -> None:
    with open(results_path) as f:
        data = json.load(f)

    results = data.get("results", {})
    if not results:
        print("No results found in", results_path)
        return

    rows = []
    for task_name, metrics in results.items():
        row = {"task": task_name}
        for k, v in metrics.items():
            if k.startswith("alias"):
                continue
            row[k] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\n=== Results from {results_path} ===\n")
    print(df.to_string(index=False))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize lm-eval results")
    parser.add_argument("--dir", default=None, help="Path to results JSON or run dir")
    args = parser.parse_args()

    if args.dir:
        p = Path(args.dir)
        if p.is_file():
            summarize(p)
        elif p.is_dir():
            for f in sorted(p.rglob("results*.json")):
                summarize(f)
        else:
            print(f"ERROR: {p} not found", file=sys.stderr)
            sys.exit(1)
    else:
        latest = find_latest_run()
        if latest is None:
            print("No results found. Run 'make lm-eval-run' first.", file=sys.stderr)
            sys.exit(1)
        summarize(latest)


if __name__ == "__main__":
    main()
