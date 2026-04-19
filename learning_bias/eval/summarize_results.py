#!/usr/bin/env python3
"""Summarize lm-eval results from a run directory using pandas."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd


def _parse_kconfig_value(config_path: Path, key: str) -> str:
    if not config_path.is_file():
        return ""
    prefix = f"{key}="
    for line in config_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw.startswith(prefix):
            continue
        val = raw[len(prefix) :].strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1]
        return val
    return ""


def _infer_output_root(default_root: str = "eval/outputs") -> Path:
    env_output = os.environ.get("OUTPUT_DIR", "").strip()
    if env_output:
        return Path(env_output)

    cfg_raw = os.environ.get("LB_CONFIG_FILE", "").strip()
    if cfg_raw:
        cfg_path = Path(cfg_raw)
        if not cfg_path.is_absolute():
            cfg_path = Path(__file__).resolve().parents[1] / cfg_path
        cfg_output = _parse_kconfig_value(cfg_path, "CONFIG_OUTPUT_DIR").strip()
        if cfg_output:
            return Path(cfg_output)

    return Path(default_root)


def find_latest_run(output_root: Path) -> Path | None:
    """Find the most recently modified results JSON under output_root."""
    root = output_root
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
        latest = find_latest_run(_infer_output_root())
        if latest is None:
            print("No results found. Run 'make lm-eval-run' first.", file=sys.stderr)
            sys.exit(1)
        summarize(latest)


if __name__ == "__main__":
    main()
