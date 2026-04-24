#!/usr/bin/env python3
"""Tune over a grid of c, k, and tau for A/B checkpoints.

1) run calculate_A_B_from_confirmatory_dataset once with K_LIST and C_LIST
For each c in C_LIST:
  For each k in K_LIST:
    2) materialize per-(c,k) A/B tensors from the shared multi-c output
  For each tau in TAU_LIST:
    3) run transform_A_B_with_tau on that A/B tensor
    4) run exactly:
         make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg eval-closed-form-cp
       while temporarily setting CONFIG_EVAL_CF_CHECKPOINT_PATH to the transformed path.

Outputs:
  - text report with one val_correctness matrix per c (rows=k, cols=tau)
  - trials.json / matrix.json
  - best transformed .pt (max val_correctness, exact-tie breaks by max c, min k, max tau)
"""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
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

@dataclass
class TuneKTauConfig:
    input_jsonl_path: str
    split_yaml_path: str
    k_list: list[int]
    tau_list: list[float]
    c_list: list[float]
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


def _parse_float_list(raw: str, *, key: str, allow_zero: bool = False) -> list[float]:
    vals: list[float] = []
    for part in str(raw).split(","):
        text = part.strip()
        if not text:
            continue
        try:
            v = float(text)
        except ValueError as exc:
            raise ValueError(f"{key} must be a comma-separated float list, got {raw!r}") from exc
        if not math.isfinite(v):
            raise ValueError(f"{key} values must be finite, got {v!r}")
        if allow_zero:
            if v < 0:
                raise ValueError(f"{key} values must be >= 0, got {v}")
        else:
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


def _write_matrix_txt_per_c(
    path: Path,
    *,
    c_list: list[float],
    k_list: list[int],
    tau_list: list[float],
    matrix_by_c: dict[float, dict[int, dict[float, float]]],
) -> None:
    lines: list[str] = []
    for c in c_list:
        c_s = format(c, ".12g")
        lines.append(f"c={c_s}")
        header = ["k\\tau"] + [format(tau, ".12g") for tau in tau_list]
        lines.append("\t".join(header))
        matrix = matrix_by_c[c]
        for k in k_list:
            row = [str(k)]
            for tau in tau_list:
                row.append(f"{matrix[k][tau]:.6f}")
            lines.append("\t".join(row))
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n")


def _c_slug(c_value: float) -> str:
    return format(c_value, ".12g").replace("-", "m").replace(".", "p")


def _c_key(c_value: float) -> str:
    return f"c_{format(c_value, '.12g')}"


def _is_better_trial(
    *,
    score: float,
    c_value: float,
    k_value: int,
    tau_value: float,
    best_score: float,
    best_c: float | None,
    best_k: int | None,
    best_tau: float | None,
) -> bool:
    if score > best_score:
        return True
    if score < best_score:
        return False
    if best_c is None or best_k is None or best_tau is None:
        return True
    if c_value != best_c:
        return c_value > best_c
    if k_value != best_k:
        return k_value < best_k
    if tau_value != best_tau:
        return tau_value > best_tau
    return False


def _progress_state_path(tune_cfg: TuneKTauConfig) -> Path:
    return (tune_cfg.ab_output_dir / "tune_c_k_tau.progress.json").resolve()


def _trial_key(c_value: float, k_value: int, tau_value: float) -> str:
    return f"{format(float(c_value), '.12g')}|{int(k_value)}|{format(float(tau_value), '.12g')}"


def _resume_signature(tune_cfg: TuneKTauConfig) -> dict[str, object]:
    return {
        "input_jsonl_path": str(Path(tune_cfg.input_jsonl_path).resolve()),
        "split_yaml_path": str(Path(tune_cfg.split_yaml_path).resolve()),
        "model_name": str(tune_cfg.model_name),
        "dtype": str(tune_cfg.dtype),
        "devices": str(tune_cfg.devices),
        "batch_size": int(tune_cfg.batch_size),
        "seed": int(tune_cfg.seed),
        "max_rows": int(tune_cfg.max_rows),
        "eval_cfg_path": str(Path(tune_cfg.eval_cfg_path).resolve()),
        "eval_cf_split_override": str(tune_cfg.eval_cf_split_override),
        "c_list": [format(float(c), ".12g") for c in tune_cfg.c_list],
        "k_list": [int(k) for k in tune_cfg.k_list],
        "tau_list": [format(float(t), ".12g") for t in tune_cfg.tau_list],
    }


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _load_resume_progress(progress_path: Path, *, tune_cfg: TuneKTauConfig) -> list[dict[str, object]]:
    if not progress_path.is_file():
        return []
    try:
        payload = json.loads(progress_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log.warning("Ignoring invalid progress file (JSON parse failed): %s", progress_path)
        return []
    if not isinstance(payload, dict):
        log.warning("Ignoring invalid progress file (expected dict): %s", progress_path)
        return []
    if payload.get("version") != 1:
        log.warning("Ignoring incompatible progress file version at %s", progress_path)
        return []
    signature = payload.get("signature")
    if signature != _resume_signature(tune_cfg):
        log.info("Progress signature mismatch, not reusing prior trial progress: %s", progress_path)
        return []
    trials = payload.get("completed_trials")
    if not isinstance(trials, list):
        log.warning("Ignoring invalid progress file (completed_trials missing): %s", progress_path)
        return []
    valid_trials: list[dict[str, object]] = []
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        required = {"c", "k", "tau", "val_correctness", "ab_path", "transformed_path", "eval_artifacts_dir"}
        if not required.issubset(trial.keys()):
            continue
        valid_trials.append(trial)
    return valid_trials


def _save_resume_progress(
    progress_path: Path,
    *,
    tune_cfg: TuneKTauConfig,
    completed_trials: list[dict[str, object]],
) -> None:
    payload: dict[str, object] = {
        "version": 1,
        "signature": _resume_signature(tune_cfg),
        "completed_trials": completed_trials,
        "updated_at_unix": time.time(),
    }
    _write_json_atomic(progress_path, payload)


def _read_cfg(project_root: Path, cfg: dict[str, str]) -> TuneKTauConfig:
    input_jsonl_path = get_str(cfg, "TUNE_K_TAU_INPUT_JSONL_PATH", "").strip()
    split_yaml_path = get_str(cfg, "TUNE_K_TAU_SPLIT_YAML_PATH", "").strip()
    if not input_jsonl_path:
        raise ValueError("TUNE_K_TAU_INPUT_JSONL_PATH is required")
    if not split_yaml_path:
        raise ValueError("TUNE_K_TAU_SPLIT_YAML_PATH is required")

    k_list = _parse_int_list(get_str(cfg, "TUNE_K_TAU_K_LIST", ""), key="TUNE_K_TAU_K_LIST")
    tau_list = _parse_float_list(get_str(cfg, "TUNE_K_TAU_TAU_LIST", ""), key="TUNE_K_TAU_TAU_LIST")
    c_list_raw = get_str(cfg, "TUNE_K_TAU_C_LIST", "").strip()
    if c_list_raw:
        c_list = _parse_float_list(c_list_raw, key="TUNE_K_TAU_C_LIST", allow_zero=True)
    else:
        # Backward compatibility for single-c configs.
        c_single = float(get_str(cfg, "TUNE_K_TAU_C", "0.0") or "0.0")
        if c_single < 0:
            raise ValueError("TUNE_K_TAU_C_LIST is required (or non-negative legacy TUNE_K_TAU_C).")
        c_list = [c_single]
    devices = get_str(cfg, "TUNE_K_TAU_DEVICES", "").strip()
    batch_size = get_int(cfg, "TUNE_K_TAU_BATCH_SIZE", 8)
    dtype = get_str(cfg, "TUNE_K_TAU_DTYPE", "float16").strip() or "float16"
    seed = get_int(cfg, "TUNE_K_TAU_SEED", 42)
    max_rows = get_int(cfg, "TUNE_K_TAU_MAX_ROWS", 0)
    progress_log_every = get_int(cfg, "TUNE_K_TAU_PROGRESS_LOG_EVERY", 200)
    model_name = get_str(cfg, "MODEL_NAME_OR_PATH", "").strip()
    eval_cfg_raw = get_str(cfg, "TUNE_K_TAU_EVAL_CFG_PATH", "").strip()
    eval_cf_split_override = get_str(cfg, "TUNE_K_TAU_EVAL_CF_SPLIT_OVERRIDE", "").strip()
    allowed_dtypes = {"float16", "bfloat16", "float32"}
    if dtype not in allowed_dtypes:
        raise ValueError(
            f"TUNE_K_TAU_DTYPE must be one of {sorted(allowed_dtypes)}, got {dtype!r}"
        )
    if batch_size <= 0:
        raise ValueError(f"TUNE_K_TAU_BATCH_SIZE must be > 0, got {batch_size}")
    if max_rows < 0:
        raise ValueError(f"TUNE_K_TAU_MAX_ROWS must be >= 0, got {max_rows}")
    if progress_log_every < 0:
        raise ValueError(
            f"TUNE_K_TAU_PROGRESS_LOG_EVERY must be >= 0, got {progress_log_every}"
        )
    if not model_name:
        raise ValueError("MODEL_NAME_OR_PATH is required")

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = (project_root / "outputs" / "tune_c_k_tau" / timestamp).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    ab_output_dir = _resolve_path(project_root, get_str(cfg, "TUNE_K_TAU_AB_OUTPUT_DIR", "outputs/tune_c_k_tau/ab"))
    transform_output_dir = _resolve_path(
        project_root, get_str(cfg, "TUNE_K_TAU_TRANSFORM_OUTPUT_DIR", "outputs/tune_c_k_tau/transformed")
    )
    matrix_txt_path = _resolve_path(project_root, get_str(cfg, "TUNE_K_TAU_MATRIX_TXT_PATH", "outputs/tune_c_k_tau/matrix.txt"))
    best_pt_path = _resolve_path(
        project_root, get_str(cfg, "TUNE_K_TAU_BEST_PT_PATH", "outputs/tune_c_k_tau/best_transformed.pt")
    )

    if eval_cfg_raw:
        eval_cfg_path = _resolve_path(project_root, eval_cfg_raw)
    else:
        eval_cfg_path = (project_root / "configs/targets/eval_closed_form_cp.cfg").resolve()
    if not eval_cfg_path.is_file():
        raise FileNotFoundError(f"Required eval config file not found: {eval_cfg_path}")

    input_jsonl_resolved = _resolve_path(project_root, input_jsonl_path)
    split_yaml_resolved = _resolve_path(project_root, split_yaml_path)
    if not input_jsonl_resolved.is_file():
        raise FileNotFoundError(
            f"TUNE_K_TAU_INPUT_JSONL_PATH not found: {input_jsonl_resolved}"
        )
    if not split_yaml_resolved.is_file():
        raise FileNotFoundError(
            f"TUNE_K_TAU_SPLIT_YAML_PATH not found: {split_yaml_resolved}"
        )

    return TuneKTauConfig(
        input_jsonl_path=str(input_jsonl_resolved),
        split_yaml_path=str(split_yaml_resolved),
        k_list=k_list,
        tau_list=tau_list,
        c_list=c_list,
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


def _compute_ab_for_all_k(tune_cfg: TuneKTauConfig, ab_multi_path: Path, c_list: list[float]) -> None:
    ab_multi_path.parent.mkdir(parents=True, exist_ok=True)
    k_list_arg = ",".join(str(int(k)) for k in tune_cfg.k_list)
    c_list_arg = ",".join(format(float(c), ".12g") for c in c_list)
    cmd = (
        'make LB_CONFIG_FILE=configs/targets/calculate_A_B_from_confirmatory_dataset.cfg '
        'calculate_A_B_from_confirmatory_dataset '
        f'INPUT="{tune_cfg.input_jsonl_path}" '
        f'K_LIST="{k_list_arg}" C_LIST="{c_list_arg}" OUTPUT_PT="{ab_multi_path}" '
        f'SEED={tune_cfg.seed} BATCH_SIZE={tune_cfg.batch_size} DTYPE={tune_cfg.dtype} '
        f'MAX_ROWS={tune_cfg.max_rows}'
    )
    if tune_cfg.devices:
        cmd += f' DEVICES="{tune_cfg.devices}"'
    if tune_cfg.model_name:
        cmd += f' MODEL_NAME="{tune_cfg.model_name}"'
    _run_shell(cmd, cwd=tune_cfg.project_root)


def _build_eval_cmd(project_root: Path, eval_cfg_path: Path) -> str:
    cfg_for_make = eval_cfg_path
    try:
        cfg_for_make = eval_cfg_path.relative_to(project_root)
    except ValueError:
        cfg_for_make = eval_cfg_path
    return (
        f"make LB_CONFIG_FILE={shlex.quote(str(cfg_for_make))} "
        "eval-closed-form-cp"
    )


def _materialize_per_c_k_ab(
    ab_multi_path: Path, c_list: list[float], k_list: list[int], out_root: Path
) -> dict[float, dict[int, Path]]:
    obj = torch.load(ab_multi_path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError(
            f"Expected dict output for multi-k A/B compute at {ab_multi_path}, got {type(obj)}"
        )
    out: dict[float, dict[int, Path]] = {}
    out_root.mkdir(parents=True, exist_ok=True)
    for c_value in c_list:
        c_key = _c_key(c_value)
        c_slug = _c_slug(c_value)
        if all(f"k_{int(k)}" in obj for k in k_list):
            # Backward-compatible singleton-c payload.
            if len(c_list) != 1:
                raise ValueError(
                    f"Single-c A/B payload found at {ab_multi_path}, but requested c_list={c_list}"
                )
            c_payload = obj
        else:
            c_payload = obj.get(c_key)
            if not isinstance(c_payload, dict):
                raise ValueError(f"Missing c payload for key {c_key!r} in {ab_multi_path}")
        c_out_dir = (out_root / f"c_{c_slug}").resolve()
        c_out_dir.mkdir(parents=True, exist_ok=True)
        per_k: dict[int, Path] = {}
        for k in k_list:
            key = f"k_{int(k)}"
            tensor = c_payload.get(key) if isinstance(c_payload, dict) else None
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Missing tensor for key {key!r} under {c_key!r} in {ab_multi_path}")
            ab_path = (c_out_dir / f"ab_k_{int(k)}.pt").resolve()
            torch.save(tensor, ab_path)
            per_k[int(k)] = ab_path
        out[float(c_value)] = per_k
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
    require_designation(cfg, "tune-c-k-tau")
    project_root = Path(__file__).resolve().parent.parent
    tune_cfg = _read_cfg(project_root=project_root, cfg=cfg)
    write_config_snapshot(tune_cfg.run_dir)

    tune_cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    tune_cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    tune_cfg.matrix_txt_path.parent.mkdir(parents=True, exist_ok=True)
    tune_cfg.best_pt_path.parent.mkdir(parents=True, exist_ok=True)

    eval_cfg_original = tune_cfg.eval_cfg_path.read_text()
    progress_path = _progress_state_path(tune_cfg)
    trials: list[dict[str, object]] = _load_resume_progress(progress_path, tune_cfg=tune_cfg)
    matrix_by_c: dict[float, dict[int, dict[float, float]]] = {
        c: {k: {} for k in tune_cfg.k_list} for c in tune_cfg.c_list
    }
    valid_keys = {
        _trial_key(c_value, k_value, tau_value)
        for c_value in tune_cfg.c_list
        for k_value in tune_cfg.k_list
        for tau_value in tune_cfg.tau_list
    }
    completed_keys: set[str] = set()
    restored_trials: list[dict[str, object]] = []
    for trial in trials:
        c = float(trial["c"])
        k = int(trial["k"])
        tau = float(trial["tau"])
        trial_key = _trial_key(c, k, tau)
        if c in matrix_by_c and k in matrix_by_c[c] and trial_key in valid_keys:
            matrix_by_c[c][k][tau] = float(trial["val_correctness"])
            completed_keys.add(trial_key)
            restored_trials.append(trial)
    trials = restored_trials
    if completed_keys:
        log.info("Loaded %d completed trial(s) from resume progress: %s", len(completed_keys), progress_path)

    best_score = float("-inf")
    best_c: float | None = None
    best_k: int | None = None
    best_tau: float | None = None
    best_source_path: Path | None = None
    for trial in trials:
        trial_score = float(trial["val_correctness"])
        trial_c = float(trial["c"])
        trial_k = int(trial["k"])
        trial_tau = float(trial["tau"])
        if _is_better_trial(
            score=trial_score,
            c_value=trial_c,
            k_value=trial_k,
            tau_value=trial_tau,
            best_score=best_score,
            best_c=best_c,
            best_k=best_k,
            best_tau=best_tau,
        ):
            best_score = trial_score
            best_c = trial_c
            best_k = trial_k
            best_tau = trial_tau
            best_source_path = Path(str(trial["transformed_path"])).resolve()
    started = time.perf_counter()

    try:
        if tune_cfg.eval_cf_split_override:
            _set_eval_split_path(tune_cfg.eval_cfg_path, tune_cfg.eval_cf_split_override)
            log.info("Temporarily overriding CONFIG_EVAL_CF_SPLIT=%s", tune_cfg.eval_cf_split_override)

        ab_multi_path = (tune_cfg.ab_output_dir / "ab_multi_k.pt").resolve()
        if ab_multi_path.is_file():
            log.info("Reusing existing shared multi-c multi-k A/B checkpoint: %s", ab_multi_path)
        else:
            log.info("Computing shared multi-c multi-k A/B checkpoint: %s", ab_multi_path)
            _compute_ab_for_all_k(tune_cfg, ab_multi_path, tune_cfg.c_list)
        ab_paths_by_c = _materialize_per_c_k_ab(ab_multi_path, tune_cfg.c_list, tune_cfg.k_list, tune_cfg.ab_output_dir)

        for c_value in tune_cfg.c_list:
            c_s = format(c_value, ".12g")
            c_slug = _c_slug(c_value)
            c_ab_dir = (tune_cfg.ab_output_dir / f"c_{c_slug}").resolve()
            c_tr_dir = (tune_cfg.transform_output_dir / f"c_{c_slug}").resolve()
            c_ab_dir.mkdir(parents=True, exist_ok=True)
            c_tr_dir.mkdir(parents=True, exist_ok=True)

            for k in tune_cfg.k_list:
                ab_path = ab_paths_by_c[float(c_value)][int(k)]

                for tau in tune_cfg.tau_list:
                    trial_key = _trial_key(c_value, k, tau)
                    if trial_key in completed_keys:
                        log.info(
                            "Reusing completed eval result from progress for c=%s k=%d tau=%s",
                            c_s,
                            k,
                            format(tau, ".12g"),
                        )
                        continue
                    tau_s = format(tau, ".12g")
                    transformed_path = (c_tr_dir / f"ab_k_{k}_tau_{tau_s}.pt").resolve()
                    if transformed_path.is_file():
                        log.info(
                            "Reusing transformed checkpoint for c=%s k=%d tau=%s: %s",
                            c_s,
                            k,
                            tau_s,
                            transformed_path,
                        )
                    else:
                        log.info(
                            "Computing transformed checkpoint for c=%s k=%d tau=%s: %s",
                            c_s,
                            k,
                            tau_s,
                            transformed_path,
                        )
                        _transform_ab_for_tau(tune_cfg, ab_path, tau, transformed_path)

                    _set_eval_checkpoint_path(tune_cfg.eval_cfg_path, str(transformed_path))
                    eval_proc = _run_shell(
                        _build_eval_cmd(tune_cfg.project_root, tune_cfg.eval_cfg_path),
                        cwd=tune_cfg.project_root,
                    )
                    artifacts_dir = _extract_artifacts_dir(eval_proc.stdout)
                    val_correctness = _read_eval_metric(artifacts_dir)
                    matrix_by_c[c_value][k][tau] = val_correctness

                    trials.append(
                        {
                            "c": float(c_s),
                            "k": int(k),
                            "tau": float(tau_s),
                            "val_correctness": float(val_correctness),
                            "ab_path": str(ab_path),
                            "transformed_path": str(transformed_path),
                            "eval_artifacts_dir": str(artifacts_dir),
                        }
                    )
                    completed_keys.add(trial_key)
                    _save_resume_progress(progress_path, tune_cfg=tune_cfg, completed_trials=trials)
                    log.info("c=%s k=%d tau=%s -> val_correctness=%.6f", c_s, k, tau_s, val_correctness)

                    if _is_better_trial(
                        score=val_correctness,
                        c_value=float(c_s),
                        k_value=int(k),
                        tau_value=float(tau_s),
                        best_score=best_score,
                        best_c=best_c,
                        best_k=best_k,
                        best_tau=best_tau,
                    ):
                        best_score = val_correctness
                        best_c = float(c_s)
                        best_k = int(k)
                        best_tau = float(tau_s)
                        best_source_path = transformed_path
    finally:
        tune_cfg.eval_cfg_path.write_text(eval_cfg_original)

    if best_source_path is None or best_c is None or best_k is None or best_tau is None:
        raise RuntimeError("No (c, k, tau) evaluations were completed.")

    shutil.copyfile(best_source_path, tune_cfg.best_pt_path)

    _write_matrix_txt_per_c(
        tune_cfg.matrix_txt_path,
        c_list=tune_cfg.c_list,
        k_list=tune_cfg.k_list,
        tau_list=tune_cfg.tau_list,
        matrix_by_c=matrix_by_c,
    )
    matrix_json = {
        "c_list": [float(format(c, ".12g")) for c in tune_cfg.c_list],
        "k_list": tune_cfg.k_list,
        "tau_list": tune_cfg.tau_list,
        "matrix": {
            format(c, ".12g"): {
                str(k): {format(t, ".12g"): matrix_by_c[c][k][t] for t in tune_cfg.tau_list}
                for k in tune_cfg.k_list
            }
            for c in tune_cfg.c_list
        },
    }
    (tune_cfg.run_dir / "matrix.json").write_text(json.dumps(matrix_json, indent=2, sort_keys=True) + "\n")
    (tune_cfg.run_dir / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    summary = {
        "designation": "tune-c-k-tau",
        "input_jsonl_path": tune_cfg.input_jsonl_path,
        "split_yaml_path": tune_cfg.split_yaml_path,
        "c_list": [float(format(c, ".12g")) for c in tune_cfg.c_list],
        "k_list": tune_cfg.k_list,
        "tau_list": tune_cfg.tau_list,
        "best_c": best_c,
        "best_k": best_k,
        "best_tau": best_tau,
        "best_val_correctness": best_score,
        "best_source_transformed_pt": str(best_source_path),
        "best_pt_path": str(tune_cfg.best_pt_path),
        "matrix_txt_path": str(tune_cfg.matrix_txt_path),
        "elapsed_sec": time.perf_counter() - started,
    }
    (tune_cfg.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n=== tune-c-k-tau summary ===")
    print(f"best_c={best_c:.12g}")
    print(f"best_k={best_k}")
    print(f"best_tau={best_tau:.12g}")
    print(f"best_val_correctness={best_score:.6f}")
    print(f"matrix_txt={tune_cfg.matrix_txt_path}")
    print(f"best_pt={tune_cfg.best_pt_path}")
    print(f"Artifacts: {tune_cfg.run_dir}")


if __name__ == "__main__":
    main()
