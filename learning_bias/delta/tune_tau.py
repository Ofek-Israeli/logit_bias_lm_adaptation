#!/usr/bin/env python3
"""Tune tau for IWRE transform using configurable BO/TPE backends."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config_loader import (
    get_bool,
    get_float,
    get_int,
    get_str,
    load_config,
    require_designation,
    write_config_snapshot,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


TRANSFORM_CMD_TEMPLATE = (
    'make transform_iwre_with_tau INPUT="{input_pt}" OUTPUT_PT=transformed.pt TAU={tau}'
)
EVAL_CMD = "make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg eval-closed-form-cp"


@dataclass
class TuneConfig:
    input_pt_path: str
    tau_min: float
    tau_max: float
    eval_budget: int
    random_seed: int
    algo_skopt_gp: bool
    algo_step_sweep: bool
    step_size: float
    skopt_n_initial_points: int
    skopt_acq_func: str
    optuna_n_startup_trials: int
    optuna_multivariate: bool
    eval_cfg_path: Path
    project_root: Path
    output_root: Path


def _resolve_output_root(project_root: Path, cfg: dict[str, str]) -> Path:
    raw_output = get_str(cfg, "OUTPUT_DIR", "outputs").strip() or "outputs"
    out_path = Path(raw_output)
    if not out_path.is_absolute():
        out_path = project_root / out_path
    return out_path.resolve()


def _read_tune_config(cfg: dict[str, str], project_root: Path) -> TuneConfig:
    tau_min = get_float(cfg, "TAU_TUNE_MIN", 0.1)
    tau_max = get_float(cfg, "TAU_TUNE_MAX", 2.0)
    if not math.isfinite(tau_min):
        raise ValueError(f"TAU_TUNE_MIN must be finite, got {tau_min!r}")
    if not math.isfinite(tau_max):
        raise ValueError(f"TAU_TUNE_MAX must be finite, got {tau_max!r}")
    if tau_min <= 0:
        raise ValueError(f"TAU_TUNE_MIN must be > 0, got {tau_min}")
    if tau_max <= tau_min:
        raise ValueError(f"TAU_TUNE_MAX must be > TAU_TUNE_MIN, got min={tau_min}, max={tau_max}")

    input_pt_path = get_str(cfg, "TAU_TUNE_INPUT_PT_PATH", "").strip()
    if not input_pt_path:
        raise ValueError("TAU_TUNE_INPUT_PT_PATH is required")
    input_pt = Path(input_pt_path)
    if not input_pt.is_absolute():
        input_pt = (project_root / input_pt).resolve()
    if not input_pt.is_file():
        raise FileNotFoundError(f"Input IWRE tensor not found: {input_pt}")

    eval_budget = get_int(cfg, "TAU_TUNE_EVAL_BUDGET", 20)
    if eval_budget <= 0:
        raise ValueError(f"TAU_TUNE_EVAL_BUDGET must be > 0, got {eval_budget}")
    step_size = get_float(cfg, "TAU_TUNE_STEP_SIZE", 0.05)
    if not math.isfinite(step_size):
        raise ValueError(f"TAU_TUNE_STEP_SIZE must be finite, got {step_size!r}")
    if step_size <= 0:
        raise ValueError(f"TAU_TUNE_STEP_SIZE must be > 0, got {step_size}")

    skopt_acq_func = get_str(cfg, "TAU_TUNE_SKOPT_ACQ_FUNC", "EI").strip() or "EI"
    if skopt_acq_func not in {"EI", "PI", "LCB"}:
        raise ValueError(
            f"TAU_TUNE_SKOPT_ACQ_FUNC must be one of EI/PI/LCB, got {skopt_acq_func!r}"
        )

    skopt_n_initial_points = get_int(cfg, "TAU_TUNE_SKOPT_N_INITIAL_POINTS", 5)
    if skopt_n_initial_points <= 0:
        raise ValueError(
            f"TAU_TUNE_SKOPT_N_INITIAL_POINTS must be > 0, got {skopt_n_initial_points}"
        )
    optuna_n_startup_trials = get_int(cfg, "TAU_TUNE_OPTUNA_N_STARTUP_TRIALS", 10)
    if optuna_n_startup_trials < 0:
        raise ValueError(
            f"TAU_TUNE_OPTUNA_N_STARTUP_TRIALS must be >= 0, got {optuna_n_startup_trials}"
        )
    algo_skopt_gp = get_bool(cfg, "TAU_TUNE_ALGO_SKOPT_GP", True)
    algo_step_sweep = get_bool(cfg, "TAU_TUNE_ALGO_STEP_SWEEP", False)
    algo_optuna_tpe = get_bool(cfg, "TAU_TUNE_ALGO_OPTUNA_TPE", False)
    algo_true_count = int(algo_skopt_gp) + int(algo_step_sweep) + int(algo_optuna_tpe)
    if algo_true_count != 1:
        raise ValueError(
            "Exactly one TAU_TUNE algorithm flag must be enabled "
            f"(SKOPT_GP/STEP_SWEEP/OPTUNA_TPE), got {algo_true_count} enabled."
        )

    eval_cfg_raw = get_str(cfg, "TAU_TUNE_EVAL_CFG_PATH", "").strip()
    if eval_cfg_raw:
        eval_cfg_path = Path(eval_cfg_raw)
        if not eval_cfg_path.is_absolute():
            eval_cfg_path = (project_root / eval_cfg_path).resolve()
    else:
        eval_cfg_path = project_root / "configs/targets/eval_closed_form_cp.cfg"
    if not eval_cfg_path.is_file():
        raise FileNotFoundError(f"Required eval config file not found: {eval_cfg_path}")

    return TuneConfig(
        input_pt_path=str(input_pt),
        tau_min=tau_min,
        tau_max=tau_max,
        eval_budget=eval_budget,
        random_seed=get_int(cfg, "TAU_TUNE_RANDOM_SEED", 42),
        algo_skopt_gp=algo_skopt_gp,
        algo_step_sweep=algo_step_sweep,
        step_size=step_size,
        skopt_n_initial_points=skopt_n_initial_points,
        skopt_acq_func=skopt_acq_func,
        optuna_n_startup_trials=optuna_n_startup_trials,
        optuna_multivariate=get_bool(cfg, "TAU_TUNE_OPTUNA_MULTIVARIATE", False),
        eval_cfg_path=eval_cfg_path,
        project_root=project_root,
        output_root=_resolve_output_root(project_root, cfg),
    )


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
    lines = eval_cfg_path.read_text().splitlines()
    replaced = False
    new_lines: list[str] = []
    for line in lines:
        if line.startswith("CONFIG_EVAL_CF_CHECKPOINT_PATH="):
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


def _write_trials_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_tau(
    tau: float,
    tune_cfg: TuneConfig,
    state: dict[str, int],
    trials: list[dict[str, object]],
    algo_name: str,
) -> float:
    if state["eval_calls"] >= state["effective_budget"]:
        raise RuntimeError(
            f"Evaluation budget exceeded ({state['effective_budget']}). "
            "Increase TAU_TUNE_EVAL_BUDGET to continue."
        )
    state["eval_calls"] += 1
    trial_index = state["eval_calls"]
    started = time.perf_counter()

    tau_str = format(tau, ".12g")
    transform_cmd = TRANSFORM_CMD_TEMPLATE.format(input_pt=tune_cfg.input_pt_path, tau=tau_str)
    _run_shell(transform_cmd, cwd=tune_cfg.project_root)

    _set_eval_checkpoint_path(tune_cfg.eval_cfg_path, "transformed.pt")
    eval_proc = _run_shell(EVAL_CMD, cwd=tune_cfg.project_root)

    artifacts_dir = _extract_artifacts_dir(eval_proc.stdout)
    val_correctness = _read_eval_metric(artifacts_dir)
    elapsed_sec = time.perf_counter() - started
    log.info(
        "Trial %d/%d (%s): tau=%s -> val_correctness=%.6f (%.1fs)",
        trial_index,
        state["effective_budget"],
        algo_name,
        tau_str,
        val_correctness,
        elapsed_sec,
    )

    trials.append(
        {
            "trial_index": trial_index,
            "algorithm": algo_name,
            "tau": float(tau_str),
            "val_correctness": val_correctness,
            "objective_minimize": -val_correctness,
            "artifacts_dir": str(artifacts_dir),
            "elapsed_sec": elapsed_sec,
        }
    )
    return val_correctness


def _run_skopt(
    tune_cfg: TuneConfig,
    state: dict[str, int],
    trials: list[dict[str, object]],
) -> tuple[float, float]:
    from skopt import gp_minimize
    from skopt.space import Real

    space = [Real(tune_cfg.tau_min, tune_cfg.tau_max, name="tau")]
    n_calls = state["effective_budget"]
    n_initial_points = min(tune_cfg.skopt_n_initial_points, n_calls)
    if n_initial_points <= 0:
        n_initial_points = 1

    def objective(params: list[float]) -> float:
        tau = float(params[0])
        val_correctness = _evaluate_tau(tau, tune_cfg, state, trials, "skopt_gp")
        return -val_correctness

    result = gp_minimize(
        objective,
        dimensions=space,
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        acq_func=tune_cfg.skopt_acq_func,
        random_state=tune_cfg.random_seed,
    )
    return float(result.x[0]), float(-result.fun)


def _run_optuna(
    tune_cfg: TuneConfig,
    state: dict[str, int],
    trials: list[dict[str, object]],
) -> tuple[float, float]:
    import optuna

    sampler = optuna.samplers.TPESampler(
        seed=tune_cfg.random_seed,
        n_startup_trials=tune_cfg.optuna_n_startup_trials,
        multivariate=tune_cfg.optuna_multivariate,
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.trial.Trial) -> float:
        tau = trial.suggest_float("tau", tune_cfg.tau_min, tune_cfg.tau_max)
        return _evaluate_tau(tau, tune_cfg, state, trials, "optuna_tpe")

    study.optimize(objective, n_trials=state["effective_budget"])
    return float(study.best_params["tau"]), float(study.best_value)


def _run_step_sweep(
    tune_cfg: TuneConfig,
    state: dict[str, int],
    trials: list[dict[str, object]],
) -> tuple[float, float]:
    """Deterministically evaluate tau values on a fixed ascending grid."""
    best_tau = tune_cfg.tau_min
    best_val = float("-inf")
    tau = tune_cfg.tau_min
    step_index = 0
    eps = 1e-12

    while tau <= tune_cfg.tau_max + eps and state["eval_calls"] < state["effective_budget"]:
        val_correctness = _evaluate_tau(tau, tune_cfg, state, trials, "step_sweep")
        if val_correctness > best_val:
            best_val = val_correctness
            best_tau = tau
        step_index += 1
        tau = tune_cfg.tau_min + (step_index * tune_cfg.step_size)

    if not trials:
        raise RuntimeError("Step sweep produced no trials; check TAU_TUNE_MIN/MAX/STEP_SIZE.")
    return float(best_tau), float(best_val)


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "tune-tau")
    project_root = Path(__file__).resolve().parent.parent
    tune_cfg = _read_tune_config(cfg, project_root=project_root)

    effective_budget = tune_cfg.eval_budget
    if effective_budget <= 0:
        raise ValueError(
            f"Effective evaluation budget must be > 0, got {effective_budget}. "
            "Check TAU_TUNE_EVAL_BUDGET."
        )

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = (tune_cfg.output_root / "tune_tau" / timestamp).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)

    state = {"eval_calls": 0, "effective_budget": effective_budget}
    trials: list[dict[str, object]] = []

    eval_cfg_original = tune_cfg.eval_cfg_path.read_text()
    started = time.perf_counter()

    try:
        if tune_cfg.algo_skopt_gp:
            algorithm = "skopt_gp"
            best_tau, best_val = _run_skopt(tune_cfg, state, trials)
        elif tune_cfg.algo_step_sweep:
            algorithm = "step_sweep"
            best_tau, best_val = _run_step_sweep(tune_cfg, state, trials)
        else:
            algorithm = "optuna_tpe"
            best_tau, best_val = _run_optuna(tune_cfg, state, trials)
    finally:
        tune_cfg.eval_cfg_path.write_text(eval_cfg_original)

    elapsed_sec = time.perf_counter() - started
    summary = {
        "designation": "tune-tau",
        "algorithm": algorithm,
        "input_pt_path": tune_cfg.input_pt_path,
        "tau_min": tune_cfg.tau_min,
        "tau_max": tune_cfg.tau_max,
        "eval_budget": tune_cfg.eval_budget,
        "effective_budget": effective_budget,
        "eval_calls_used": state["eval_calls"],
        "random_seed": tune_cfg.random_seed,
        "step_size": tune_cfg.step_size if algorithm == "step_sweep" else None,
        "best_tau": best_tau,
        "best_val_correctness": best_val,
        "elapsed_sec": elapsed_sec,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out_dir / "trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    _write_trials_csv(out_dir / "trials.csv", trials)

    print("\n=== tune-tau summary ===")
    print(f"algorithm={algorithm}")
    print(f"best_tau={best_tau:.12g}")
    print(f"best_val_correctness={best_val:.6f}")
    print(f"eval_calls_used={state['eval_calls']}/{effective_budget}")
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
