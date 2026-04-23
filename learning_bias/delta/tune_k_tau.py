#!/usr/bin/env python3
"""Tune over a grid of k and tau for A/B checkpoints.

For each k in K_LIST:
  1) run calculate_A_B_from_confirmatory_dataset with S=k
For each tau in TAU_LIST:
  2) run transform_A_B_with_tau on that A/B tensor
  3) run exactly:
       make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg eval-closed-form-cp
     while temporarily setting CONFIG_EVAL_CF_CHECKPOINT_PATH to the transformed path.

Outputs:
  - text matrix of val_correctness with rows=k, cols=tau
  - trials.json / matrix.json
  - best transformed .pt (max val_correctness)
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch

from config_loader import (
    get_int,
    get_str,
    load_config,
    require_designation,
    write_config_snapshot,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EVAL_CMD = "make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg eval-closed-form-cp"


@dataclass
class TuneKTauConfig:
    input_jsonl_path: str
    split_yaml_path: str
    k_list: list[int]
    tau_list: list[float]
    c: float
    devices: str
    batch_size: int
    dtype: str
    seed: int
    max_rows: int
    progress_log_every: int
    model_name: str
    ab_output_dir: Path
    transform_output_dir: Path
    matrix_txt_path: Path
    best_pt_path: Path
    eval_cf_split_override: str
    eval_cfg_path: Path
    project_root: Path
    run_dir: Path


def _parse_int_list(raw: str, *, key: str) -> list[int]:
    vals: list[int] = []
    for part in str(raw).split(","):
        text = part.strip()
        if not text:
            continue
        try:
            v = int(text)
        except ValueError as exc:
            raise ValueError(f"{key} must be a comma-separated integer list, got {raw!r}") from exc
        if v <= 0:
            raise ValueError(f"{key} values must be > 0, got {v}")
        vals.append(v)
    if not vals:
        raise ValueError(f"{key} must not be empty")
    return vals


def _parse_float_list(raw: str, *, key: str) -> list[float]:
    vals: list[float] = []
    for part in str(raw).split(","):
        text = part.strip()
        if not text:
            continue
        try:
            v = float(text)
        except ValueError as exc:
            raise ValueError(f"{key} must be a comma-separated float list, got {raw!r}") from exc
        if v <= 0:
            raise ValueError(f"{key} values must be > 0, got {v}")
        vals.append(v)
    if not vals:
        raise ValueError(f"{key} must not be empty")
    return vals


def _resolve_path(project_root: Path, raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = project_root / p
    return p.resolve()


def _run_shell(command: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    log.info("Running: %s", command)
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        check=False,
        shell=True,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed with code {proc.returncode}: {command}\n"
            f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )
    return proc


def _set_eval_checkpoint_path(eval_cfg_path: Path, checkpoint: str) -> None:
    target_line = f'CONFIG_EVAL_CF_CHECKPOINT_PATH="{checkpoint}"'
    _set_eval_config_key(eval_cfg_path, "CONFIG_EVAL_CF_CHECKPOINT_PATH", target_line)


def _set_eval_split_path(eval_cfg_path: Path, split: str) -> None:
    target_line = f'CONFIG_EVAL_CF_SPLIT="{split}"'
    _set_eval_config_key(eval_cfg_path, "CONFIG_EVAL_CF_SPLIT", target_line)


def _set_eval_config_key(eval_cfg_path: Path, key_prefix: str, target_line: str) -> None:
    lines = eval_cfg_path.read_text().splitlines()
    replaced = False
    new_lines: list[str] = []
    for line in lines:
        if line.startswith(f"{key_prefix}="):
            new_lines.append(target_line)
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append(target_line)
    eval_cfg_path.write_text("\n".join(new_lines) + "\n")


def _extract_artifacts_dir(eval_stdout: str) -> Path:
    match = re.search(r"^Artifacts:\s*(.+?)\s*$", eval_stdout, flags=re.MULTILINE)
    if not match:
        raise RuntimeError("Could not find 'Artifacts:' path in eval output.")
    return Path(match.group(1).strip()).resolve()


def _read_eval_metric(artifacts_dir: Path) -> float:
    summary_path = artifacts_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json missing under artifacts dir: {summary_path}")
    payload = json.loads(summary_path.read_text())
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"Unexpected summary.json shape in {summary_path}")
    metric = payload[0].get("val_correctness")
    if metric is None:
        raise ValueError(f"val_correctness missing from {summary_path}")
    return float(metric)


def _write_matrix_txt(path: Path, *, k_list: list[int], tau_list: list[float], matrix: dict[int, dict[float, float]]) -> None:
    lines: list[str] = []
    header = ["k\\tau"] + [format(tau, ".12g") for tau in tau_list]
    lines.append("\t".join(header))
    for k in k_list:
        row = [str(k)]
        for tau in tau_list:
            val = matrix[k][tau]
            row.append(f"{val:.6f}")
        lines.append("\t".join(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _read_cfg(project_root: Path, cfg: dict[str, str]) -> TuneKTauConfig:
    input_jsonl_path = get_str(cfg, "TUNE_K_TAU_INPUT_JSONL_PATH", "").strip()
    split_yaml_path = get_str(cfg, "TUNE_K_TAU_SPLIT_YAML_PATH", "").strip()
    if not input_jsonl_path:
        raise ValueError("TUNE_K_TAU_INPUT_JSONL_PATH is required")
    if not split_yaml_path:
        raise ValueError("TUNE_K_TAU_SPLIT_YAML_PATH is required")

    k_list = _parse_int_list(get_str(cfg, "TUNE_K_TAU_K_LIST", ""), key="TUNE_K_TAU_K_LIST")
    tau_list = _parse_float_list(get_str(cfg, "TUNE_K_TAU_TAU_LIST", ""), key="TUNE_K_TAU_TAU_LIST")

    c = float(get_str(cfg, "TUNE_K_TAU_C", "0.0") or "0.0")
    devices = get_str(cfg, "TUNE_K_TAU_DEVICES", "").strip()
    batch_size = get_int(cfg, "TUNE_K_TAU_BATCH_SIZE", 8)
    dtype = get_str(cfg, "TUNE_K_TAU_DTYPE", "float16").strip() or "float16"
    seed = get_int(cfg, "TUNE_K_TAU_SEED", 42)
    max_rows = get_int(cfg, "TUNE_K_TAU_MAX_ROWS", 0)
    progress_log_every = get_int(cfg, "TUNE_K_TAU_PROGRESS_LOG_EVERY", 200)
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH", "").strip()
    eval_cf_split_override = get_str(cfg, "TUNE_K_TAU_EVAL_CF_SPLIT_OVERRIDE", "").strip()

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = (project_root / "outputs" / "tune_k_tau" / timestamp).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    ab_output_dir = _resolve_path(project_root, get_str(cfg, "TUNE_K_TAU_AB_OUTPUT_DIR", "outputs/tune_k_tau/ab"))
    transform_output_dir = _resolve_path(
        project_root, get_str(cfg, "TUNE_K_TAU_TRANSFORM_OUTPUT_DIR", "outputs/tune_k_tau/transformed")
    )
    matrix_txt_path = _resolve_path(project_root, get_str(cfg, "TUNE_K_TAU_MATRIX_TXT_PATH", "outputs/tune_k_tau/matrix.txt"))
    best_pt_path = _resolve_path(
        project_root, get_str(cfg, "TUNE_K_TAU_BEST_PT_PATH", "outputs/tune_k_tau/best_transformed.pt")
    )

    eval_cfg_path = (project_root / "configs/targets/eval_closed_form_cp.cfg").resolve()
    if not eval_cfg_path.is_file():
        raise FileNotFoundError(f"Required eval config file not found: {eval_cfg_path}")

    return TuneKTauConfig(
        input_jsonl_path=str(_resolve_path(project_root, input_jsonl_path)),
        split_yaml_path=str(_resolve_path(project_root, split_yaml_path)),
        k_list=k_list,
        tau_list=tau_list,
        c=c,
        devices=devices,
        batch_size=batch_size,
        dtype=dtype,
        seed=seed,
        max_rows=max_rows,
        progress_log_every=progress_log_every,
        model_name=model_name,
        ab_output_dir=ab_output_dir,
        transform_output_dir=transform_output_dir,
        matrix_txt_path=matrix_txt_path,
        best_pt_path=best_pt_path,
        eval_cf_split_override=eval_cf_split_override,
        eval_cfg_path=eval_cfg_path,
        project_root=project_root,
        run_dir=run_dir,
    )


def _compute_ab_for_all_k(tune_cfg: TuneKTauConfig, ab_multi_path: Path) -> None:
    ab_multi_path.parent.mkdir(parents=True, exist_ok=True)
    k_list_arg = ",".join(str(int(k)) for k in tune_cfg.k_list)
    cmd = (
        'make LB_CONFIG_FILE=configs/targets/calculate_A_B_from_confirmatory_dataset.cfg '
        'calculate_A_B_from_confirmatory_dataset '
        f'INPUT="{tune_cfg.input_jsonl_path}" '
        f'K_LIST="{k_list_arg}" OUTPUT_PT="{ab_multi_path}" C={format(tune_cfg.c, ".12g")} '
        f'SEED={tune_cfg.seed} BATCH_SIZE={tune_cfg.batch_size} DTYPE={tune_cfg.dtype} '
        f'MAX_ROWS={tune_cfg.max_rows}'
    )
    if tune_cfg.devices:
        cmd += f' DEVICES="{tune_cfg.devices}"'
    if tune_cfg.model_name:
        cmd += f' MODEL_NAME="{tune_cfg.model_name}"'
    _run_shell(cmd, cwd=tune_cfg.project_root)


def _materialize_per_k_ab(ab_multi_path: Path, k_list: list[int], out_dir: Path) -> dict[int, Path]:
    obj = torch.load(ab_multi_path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError(
            f"Expected dict output for multi-k A/B compute at {ab_multi_path}, got {type(obj)}"
        )
    out: dict[int, Path] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in k_list:
        key = f"k_{int(k)}"
        tensor = obj.get(key)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Missing tensor for key {key!r} in {ab_multi_path}")
        ab_path = (out_dir / f"ab_k_{int(k)}.pt").resolve()
        torch.save(tensor, ab_path)
        out[int(k)] = ab_path
    return out


def _transform_ab_for_tau(tune_cfg: TuneKTauConfig, ab_path: Path, tau: float, transformed_path: Path) -> None:
    transformed_path.parent.mkdir(parents=True, exist_ok=True)
    tau_s = format(tau, ".12g")
    cmd = (
        "make transform_A_B_with_tau "
        f'INPUT="{ab_path}" OUTPUT_PT="{transformed_path}" TAU={tau_s}'
    )
    _run_shell(cmd, cwd=tune_cfg.project_root)


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "tune-k-tau")
    project_root = Path(__file__).resolve().parent.parent
    tune_cfg = _read_cfg(project_root=project_root, cfg=cfg)
    write_config_snapshot(tune_cfg.run_dir)

    tune_cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    tune_cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    tune_cfg.matrix_txt_path.parent.mkdir(parents=True, exist_ok=True)
    tune_cfg.best_pt_path.parent.mkdir(parents=True, exist_ok=True)

    eval_cfg_original = tune_cfg.eval_cfg_path.read_text()
    trials: list[dict[str, object]] = []
    matrix: dict[int, dict[float, float]] = {k: {} for k in tune_cfg.k_list}
    best_score = float("-inf")
    best_k: int | None = None
    best_tau: float | None = None
    best_source_path: Path | None = None
    started = time.perf_counter()

    try:
        if tune_cfg.eval_cf_split_override:
            _set_eval_split_path(tune_cfg.eval_cfg_path, tune_cfg.eval_cf_split_override)
            log.info("Temporarily overriding CONFIG_EVAL_CF_SPLIT=%s", tune_cfg.eval_cf_split_override)

        ab_multi_path = (tune_cfg.ab_output_dir / "ab_multi_k.pt").resolve()
        if ab_multi_path.is_file():
            log.info("Reusing existing multi-k A/B checkpoint: %s", ab_multi_path)
        else:
            log.info("Computing multi-k A/B checkpoint: %s", ab_multi_path)
            _compute_ab_for_all_k(tune_cfg, ab_multi_path)
        ab_paths = _materialize_per_k_ab(ab_multi_path, tune_cfg.k_list, tune_cfg.ab_output_dir)

        for k in tune_cfg.k_list:
            ab_path = ab_paths[int(k)]

            for tau in tune_cfg.tau_list:
                tau_s = format(tau, ".12g")
                transformed_path = (tune_cfg.transform_output_dir / f"ab_k_{k}_tau_{tau_s}.pt").resolve()
                if transformed_path.is_file():
                    log.info("Reusing existing transformed checkpoint for k=%d tau=%s: %s", k, tau_s, transformed_path)
                else:
                    log.info("Computing transformed checkpoint for k=%d tau=%s: %s", k, tau_s, transformed_path)
                    _transform_ab_for_tau(tune_cfg, ab_path, tau, transformed_path)

                _set_eval_checkpoint_path(tune_cfg.eval_cfg_path, str(transformed_path))
                eval_proc = _run_shell(EVAL_CMD, cwd=tune_cfg.project_root)
                artifacts_dir = _extract_artifacts_dir(eval_proc.stdout)
                val_correctness = _read_eval_metric(artifacts_dir)
                matrix[k][tau] = val_correctness

                trials.append(
                    {
                        "k": int(k),
                        "tau": float(tau_s),
                        "val_correctness": float(val_correctness),
                        "ab_path": str(ab_path),
                        "transformed_path": str(transformed_path),
                        "eval_artifacts_dir": str(artifacts_dir),
                    }
                )
                log.info("k=%d tau=%s -> val_correctness=%.6f", k, tau_s, val_correctness)

                if val_correctness > best_score:
                    best_score = val_correctness
                    best_k = int(k)
                    best_tau = float(tau_s)
                    best_source_path = transformed_path
    finally:
        tune_cfg.eval_cfg_path.write_text(eval_cfg_original)

    if best_source_path is None or best_k is None or best_tau is None:
        raise RuntimeError("No (k, tau) evaluations were completed.")

    shutil.copyfile(best_source_path, tune_cfg.best_pt_path)

    _write_matrix_txt(
        tune_cfg.matrix_txt_path,
        k_list=tune_cfg.k_list,
        tau_list=tune_cfg.tau_list,
        matrix=matrix,
    )
    matrix_json = {
        "k_list": tune_cfg.k_list,
        "tau_list": tune_cfg.tau_list,
        "matrix": {str(k): {format(t, ".12g"): matrix[k][t] for t in tune_cfg.tau_list} for k in tune_cfg.k_list},
    }
    (tune_cfg.run_dir / "matrix.json").write_text(json.dumps(matrix_json, indent=2, sort_keys=True) + "\n")
    (tune_cfg.run_dir / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    summary = {
        "designation": "tune-k-tau",
        "input_jsonl_path": tune_cfg.input_jsonl_path,
        "split_yaml_path": tune_cfg.split_yaml_path,
        "k_list": tune_cfg.k_list,
        "tau_list": tune_cfg.tau_list,
        "c": tune_cfg.c,
        "best_k": best_k,
        "best_tau": best_tau,
        "best_val_correctness": best_score,
        "best_source_transformed_pt": str(best_source_path),
        "best_pt_path": str(tune_cfg.best_pt_path),
        "matrix_txt_path": str(tune_cfg.matrix_txt_path),
        "elapsed_sec": time.perf_counter() - started,
    }
    (tune_cfg.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n=== tune-k-tau summary ===")
    print(f"best_k={best_k}")
    print(f"best_tau={best_tau:.12g}")
    print(f"best_val_correctness={best_score:.6f}")
    print(f"matrix_txt={tune_cfg.matrix_txt_path}")
    print(f"best_pt={tune_cfg.best_pt_path}")
    print(f"Artifacts: {tune_cfg.run_dir}")


if __name__ == "__main__":
    main()
