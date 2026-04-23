from __future__ import annotations

from pathlib import Path

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from tune_tau import _read_tune_config  # noqa: E402


def _mk_project_root(tmp_path: Path) -> Path:
    project_root = tmp_path / "proj"
    (project_root / "configs" / "targets").mkdir(parents=True, exist_ok=True)
    (project_root / "configs" / "targets" / "eval_closed_form_cp.cfg").write_text(
        'CONFIG_EVAL_CF_CHECKPOINT_PATH="seed.pt"\n',
        encoding="utf-8",
    )
    return project_root


def _mk_base_cfg(project_root: Path) -> dict[str, str]:
    input_pt = project_root / "iwre.pt"
    torch.save(torch.tensor([0.1, 0.2], dtype=torch.float32), input_pt)
    return {
        "TAU_TUNE_INPUT_PT_PATH": str(input_pt),
        "TAU_TUNE_MIN": "0.1",
        "TAU_TUNE_MAX": "0.5",
        "TAU_TUNE_EVAL_BUDGET": "10",
        "TAU_TUNE_RANDOM_SEED": "42",
        "TAU_TUNE_STEP_SIZE": "0.05",
        "TAU_TUNE_SKOPT_N_INITIAL_POINTS": "3",
        "TAU_TUNE_SKOPT_ACQ_FUNC": "EI",
        "TAU_TUNE_OPTUNA_N_STARTUP_TRIALS": "2",
        "TAU_TUNE_OPTUNA_MULTIVARIATE": "n",
        "TAU_TUNE_ALGO_SKOPT_GP": "y",
        "TAU_TUNE_ALGO_STEP_SWEEP": "n",
        "TAU_TUNE_ALGO_OPTUNA_TPE": "n",
        "OUTPUT_DIR": "outputs",
    }


def test_read_tune_config_valid_and_eval_cfg_override(tmp_path: Path) -> None:
    project_root = _mk_project_root(tmp_path)
    cfg = _mk_base_cfg(project_root)
    parsed = _read_tune_config(cfg, project_root=project_root)
    assert parsed.tau_min == pytest.approx(0.1)
    assert parsed.tau_max == pytest.approx(0.5)
    assert parsed.eval_budget == 10
    assert parsed.skopt_n_initial_points == 3
    assert parsed.optuna_n_startup_trials == 2
    assert parsed.eval_cfg_path == (project_root / "configs" / "targets" / "eval_closed_form_cp.cfg")

    alt_eval_cfg = project_root / "configs" / "targets" / "alt_eval.cfg"
    alt_eval_cfg.write_text("CONFIG_X=1\n", encoding="utf-8")
    cfg["TAU_TUNE_EVAL_CFG_PATH"] = str(alt_eval_cfg)
    parsed_override = _read_tune_config(cfg, project_root=project_root)
    assert parsed_override.eval_cfg_path == alt_eval_cfg


def test_read_tune_config_rejects_invalid_bounds_and_scalars(tmp_path: Path) -> None:
    project_root = _mk_project_root(tmp_path)
    cfg = _mk_base_cfg(project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_MIN"] = "0"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_MAX"] = "0.1"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_EVAL_BUDGET"] = "0"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_STEP_SIZE"] = "0"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_SKOPT_ACQ_FUNC"] = "BAD"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_SKOPT_N_INITIAL_POINTS"] = "0"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_OPTUNA_N_STARTUP_TRIALS"] = "-1"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)


def test_read_tune_config_rejects_non_finite_and_missing_paths(tmp_path: Path) -> None:
    project_root = _mk_project_root(tmp_path)
    cfg = _mk_base_cfg(project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_MIN"] = "nan"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_MAX"] = "inf"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_STEP_SIZE"] = "nan"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_INPUT_PT_PATH"] = str(project_root / "missing.pt")
    with pytest.raises(FileNotFoundError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_EVAL_CFG_PATH"] = str(project_root / "missing_eval.cfg")
    with pytest.raises(FileNotFoundError):
        _read_tune_config(bad, project_root=project_root)


def test_read_tune_config_requires_exactly_one_algorithm(tmp_path: Path) -> None:
    project_root = _mk_project_root(tmp_path)
    cfg = _mk_base_cfg(project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_ALGO_SKOPT_GP"] = "n"
    bad["TAU_TUNE_ALGO_STEP_SWEEP"] = "n"
    bad["TAU_TUNE_ALGO_OPTUNA_TPE"] = "n"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)

    bad = dict(cfg)
    bad["TAU_TUNE_ALGO_SKOPT_GP"] = "y"
    bad["TAU_TUNE_ALGO_STEP_SWEEP"] = "y"
    bad["TAU_TUNE_ALGO_OPTUNA_TPE"] = "n"
    with pytest.raises(ValueError):
        _read_tune_config(bad, project_root=project_root)
