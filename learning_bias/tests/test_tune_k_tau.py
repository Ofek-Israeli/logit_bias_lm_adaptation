from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
import tune_k_tau as tune_mod  # noqa: E402
from tune_k_tau import (  # noqa: E402
    TuneKTauConfig,
    _build_eval_cmd,
    _read_cfg,
    _is_better_trial,
    _materialize_per_c_k_ab,
    _parse_float_list,
    _parse_int_list,
    _set_eval_checkpoint_path,
    _set_eval_split_path,
    _write_matrix_txt,
    _write_matrix_txt_per_c,
)


def test_parse_int_list_validates_positive_values() -> None:
    assert _parse_int_list("1, 2,10", key="K") == [1, 2, 10]
    with pytest.raises(ValueError):
        _parse_int_list("0,2", key="K")
    with pytest.raises(ValueError):
        _parse_int_list("", key="K")


def test_parse_float_list_validates_positive_values() -> None:
    assert _parse_float_list("0.1, 1,2.5", key="T") == [0.1, 1.0, 2.5]
    with pytest.raises(ValueError):
        _parse_float_list("-0.1,1.0", key="T")
    with pytest.raises(ValueError):
        _parse_float_list("0,1.0", key="T")
    with pytest.raises(ValueError):
        _parse_float_list("", key="T")
    with pytest.raises(ValueError):
        _parse_float_list("nan,1.0", key="T")
    with pytest.raises(ValueError):
        _parse_float_list("inf,1.0", key="T")


def test_parse_float_list_allows_zero_when_requested() -> None:
    assert _parse_float_list("0,0.1,2", key="C", allow_zero=True) == [0.0, 0.1, 2.0]
    with pytest.raises(ValueError):
        _parse_float_list("-0.1,0", key="C", allow_zero=True)


def test_write_matrix_txt_layout(tmp_path: Path) -> None:
    out = tmp_path / "matrix.txt"
    matrix = {
        1: {0.1: 0.2, 0.5: 0.4},
        2: {0.1: 0.3, 0.5: 0.6},
    }
    _write_matrix_txt(out, k_list=[1, 2], tau_list=[0.1, 0.5], matrix=matrix)
    text = out.read_text(encoding="utf-8")
    assert "k\\tau\t0.1\t0.5" in text
    assert "1\t0.200000\t0.400000" in text
    assert "2\t0.300000\t0.600000" in text


def test_write_matrix_txt_per_c_layout(tmp_path: Path) -> None:
    out = tmp_path / "matrix_per_c.txt"
    matrix_by_c = {
        0.1: {1: {0.1: 0.2}, 2: {0.1: 0.3}},
        0.2: {1: {0.1: 0.4}, 2: {0.1: 0.5}},
    }
    _write_matrix_txt_per_c(out, c_list=[0.1, 0.2], k_list=[1, 2], tau_list=[0.1], matrix_by_c=matrix_by_c)
    text = out.read_text(encoding="utf-8")
    assert "c=0.1" in text
    assert "c=0.2" in text
    assert "1\t0.200000" in text
    assert "2\t0.500000" in text


def test_is_better_trial_tie_break_order() -> None:
    # Higher score wins.
    assert _is_better_trial(
        score=0.6, c_value=0.1, k_value=64, tau_value=0.5,
        best_score=0.5, best_c=0.2, best_k=32, best_tau=0.7,
    )
    # Exact-equal score: larger c wins.
    assert _is_better_trial(
        score=0.5, c_value=0.2, k_value=64, tau_value=0.5,
        best_score=0.5, best_c=0.1, best_k=32, best_tau=0.7,
    )
    # Exact-equal score and c: smaller k wins.
    assert _is_better_trial(
        score=0.5, c_value=0.2, k_value=32, tau_value=0.5,
        best_score=0.5, best_c=0.2, best_k=64, best_tau=0.7,
    )
    # Exact-equal score/c/k: larger tau wins.
    assert _is_better_trial(
        score=0.5, c_value=0.2, k_value=32, tau_value=0.8,
        best_score=0.5, best_c=0.2, best_k=32, best_tau=0.7,
    )
    # Worse tie-break candidate should lose.
    assert not _is_better_trial(
        score=0.5, c_value=0.1, k_value=64, tau_value=0.6,
        best_score=0.5, best_c=0.2, best_k=32, best_tau=0.7,
    )


def test_set_eval_checkpoint_path_replaces_or_appends(tmp_path: Path) -> None:
    p = tmp_path / "eval.cfg"
    p.write_text('CONFIG_EVAL_CF_CHECKPOINT_PATH="old.pt"\nCONFIG_X=1\n', encoding="utf-8")
    _set_eval_checkpoint_path(p, "/tmp/new.pt")
    out = p.read_text(encoding="utf-8")
    assert 'CONFIG_EVAL_CF_CHECKPOINT_PATH="/tmp/new.pt"' in out
    assert 'CONFIG_EVAL_CF_CHECKPOINT_PATH="old.pt"' not in out

    p2 = tmp_path / "eval2.cfg"
    p2.write_text("CONFIG_X=1\n", encoding="utf-8")
    _set_eval_checkpoint_path(p2, "/tmp/new2.pt")
    out2 = p2.read_text(encoding="utf-8")
    assert 'CONFIG_EVAL_CF_CHECKPOINT_PATH="/tmp/new2.pt"' in out2


def test_set_eval_split_path_replaces_or_appends(tmp_path: Path) -> None:
    p = tmp_path / "eval.cfg"
    p.write_text('CONFIG_EVAL_CF_SPLIT="valid"\nCONFIG_X=1\n', encoding="utf-8")
    _set_eval_split_path(p, "test")
    out = p.read_text(encoding="utf-8")
    assert 'CONFIG_EVAL_CF_SPLIT="test"' in out
    assert 'CONFIG_EVAL_CF_SPLIT="valid"' not in out

    p2 = tmp_path / "eval2.cfg"
    p2.write_text("CONFIG_X=1\n", encoding="utf-8")
    _set_eval_split_path(p2, "train")
    out2 = p2.read_text(encoding="utf-8")
    assert 'CONFIG_EVAL_CF_SPLIT="train"' in out2


def test_materialize_per_c_k_ab_extracts_each_tensor(tmp_path: Path) -> None:
    src = tmp_path / "ab_multi.pt"
    out_dir = tmp_path / "ab"
    payload = {
        "c_0": {
            "k_1": torch.zeros((3, 2), dtype=torch.float32),
            "k_4": torch.ones((3, 2), dtype=torch.float32),
        }
    }
    torch.save(payload, src)
    out = _materialize_per_c_k_ab(src, [0.0], [1, 4], out_dir)
    assert set(out.keys()) == {0.0}
    assert out[0.0][1].is_file()
    assert out[0.0][4].is_file()
    t1 = torch.load(out[0.0][1], map_location="cpu")
    t4 = torch.load(out[0.0][4], map_location="cpu")
    assert tuple(t1.shape) == (3, 2)
    assert tuple(t4.shape) == (3, 2)


def _mk_cfg(tmp_path: Path) -> TuneKTauConfig:
    eval_cfg_path = tmp_path / "eval_closed_form_cp.cfg"
    eval_cfg_path.write_text('CONFIG_EVAL_CF_CHECKPOINT_PATH="seed.pt"\n', encoding="utf-8")
    return TuneKTauConfig(
        input_jsonl_path=str(tmp_path / "input.jsonl"),
        split_yaml_path=str(tmp_path / "split.yaml"),
        k_list=[64],
        tau_list=[0.1],
        c_list=[0.1],
        devices="",
        batch_size=1,
        dtype="float16",
        seed=42,
        max_rows=0,
        progress_log_every=1,
        model_name="model",
        ab_output_dir=tmp_path / "ab",
        transform_output_dir=tmp_path / "transformed",
        matrix_txt_path=tmp_path / "matrix.txt",
        best_pt_path=tmp_path / "best.pt",
        eval_cf_split_override="",
        eval_cfg_path=eval_cfg_path,
        project_root=tmp_path,
        run_dir=tmp_path / "run",
    )


def test_read_cfg_validates_required_scalar_and_path_inputs(tmp_path: Path) -> None:
    project_root = tmp_path
    (project_root / "configs" / "targets").mkdir(parents=True, exist_ok=True)
    (project_root / "configs" / "targets" / "eval_closed_form_cp.cfg").write_text(
        "CONFIG_EVAL_CF_CHECKPOINT_PATH=\"seed.pt\"\n",
        encoding="utf-8",
    )
    input_jsonl = project_root / "input.jsonl"
    split_yaml = project_root / "split.yaml"
    input_jsonl.write_text("{}\n", encoding="utf-8")
    split_yaml.write_text("valid:\n  - train:0\n", encoding="utf-8")

    cfg = {
        "TUNE_K_TAU_INPUT_JSONL_PATH": str(input_jsonl),
        "TUNE_K_TAU_SPLIT_YAML_PATH": str(split_yaml),
        "TUNE_K_TAU_K_LIST": "64,128",
        "TUNE_K_TAU_TAU_LIST": "0.5,0.7",
        "TUNE_K_TAU_C_LIST": "0.1,0.2",
        "TUNE_K_TAU_BATCH_SIZE": "2",
        "TUNE_K_TAU_DTYPE": "float16",
        "TUNE_K_TAU_SEED": "42",
        "TUNE_K_TAU_MAX_ROWS": "0",
        "TUNE_K_TAU_PROGRESS_LOG_EVERY": "10",
        "MODEL_NAME_OR_PATH": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    }
    parsed = _read_cfg(project_root=project_root, cfg=cfg)
    assert parsed.batch_size == 2
    assert parsed.c_list == [0.1, 0.2]

    bad_dtype = dict(cfg)
    bad_dtype["TUNE_K_TAU_DTYPE"] = "float64"
    with pytest.raises(ValueError):
        _read_cfg(project_root=project_root, cfg=bad_dtype)

    bad_batch = dict(cfg)
    bad_batch["TUNE_K_TAU_BATCH_SIZE"] = "0"
    with pytest.raises(ValueError):
        _read_cfg(project_root=project_root, cfg=bad_batch)

    bad_max_rows = dict(cfg)
    bad_max_rows["TUNE_K_TAU_MAX_ROWS"] = "-1"
    with pytest.raises(ValueError):
        _read_cfg(project_root=project_root, cfg=bad_max_rows)

    bad_progress = dict(cfg)
    bad_progress["TUNE_K_TAU_PROGRESS_LOG_EVERY"] = "-1"
    with pytest.raises(ValueError):
        _read_cfg(project_root=project_root, cfg=bad_progress)

    bad_model = dict(cfg)
    bad_model["MODEL_NAME_OR_PATH"] = ""
    with pytest.raises(ValueError):
        _read_cfg(project_root=project_root, cfg=bad_model)

    bad_input = dict(cfg)
    bad_input["TUNE_K_TAU_INPUT_JSONL_PATH"] = str(project_root / "missing.jsonl")
    with pytest.raises(FileNotFoundError):
        _read_cfg(project_root=project_root, cfg=bad_input)

    bad_split = dict(cfg)
    bad_split["TUNE_K_TAU_SPLIT_YAML_PATH"] = str(project_root / "missing.yaml")
    with pytest.raises(FileNotFoundError):
        _read_cfg(project_root=project_root, cfg=bad_split)

    alt_eval = project_root / "configs" / "targets" / "alt_eval.cfg"
    alt_eval.write_text("CONFIG_X=1\n", encoding="utf-8")
    cfg_eval_override = dict(cfg)
    cfg_eval_override["TUNE_K_TAU_EVAL_CFG_PATH"] = str(alt_eval)
    parsed_eval_override = _read_cfg(project_root=project_root, cfg=cfg_eval_override)
    assert parsed_eval_override.eval_cfg_path == alt_eval


def test_build_eval_cmd_uses_relative_path_when_possible(tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    eval_cfg = project_root / "configs" / "targets" / "eval_closed_form_cp.cfg"
    eval_cfg.parent.mkdir(parents=True, exist_ok=True)
    eval_cfg.write_text("CONFIG_X=1\n", encoding="utf-8")
    cmd = _build_eval_cmd(project_root, eval_cfg)
    assert "LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg" in cmd
    assert cmd.endswith("eval-closed-form-cp")


def _patch_main_dependencies(monkeypatch: pytest.MonkeyPatch, cfg: TuneKTauConfig, metric: float = 0.5) -> None:
    monkeypatch.setattr(tune_mod, "load_config", lambda: {})
    monkeypatch.setattr(tune_mod, "require_designation", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tune_mod, "_read_cfg", lambda **_kwargs: cfg)
    monkeypatch.setattr(tune_mod, "write_config_snapshot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tune_mod, "_extract_artifacts_dir", lambda _stdout: cfg.run_dir / "artifacts")
    monkeypatch.setattr(tune_mod, "_read_eval_metric", lambda _artifacts: metric)
    monkeypatch.setattr(
        tune_mod,
        "_run_shell",
        lambda _cmd, cwd: SimpleNamespace(stdout=f"Artifacts: {(cfg.run_dir / 'artifacts').resolve()}\n", returncode=0, cwd=cwd),
    )
    monkeypatch.setattr(
        tune_mod,
        "_materialize_per_c_k_ab",
        lambda _ab_multi, _c_list, _k_list, out_dir: {0.1: {64: out_dir / "c_0p1" / "ab_k_64.pt"}},
    )


def test_main_auto_resumes_existing_ab_and_transform(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    ab_multi_path = cfg.ab_output_dir / "ab_multi_k.pt"
    transformed_path = cfg.transform_output_dir / "c_0p1" / "ab_k_64_tau_0.1.pt"
    ab_multi_path.parent.mkdir(parents=True, exist_ok=True)
    transformed_path.parent.mkdir(parents=True, exist_ok=True)
    ab_multi_path.write_bytes(b"ready")
    transformed_path.write_bytes(b"transformed")
    (cfg.ab_output_dir / "c_0p1").mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "c_0p1" / "ab_k_64.pt").write_bytes(b"ab")

    calls = {"compute": 0, "transform": 0}

    def _compute(*_args, **_kwargs) -> None:
        calls["compute"] += 1

    def _transform(*_args, **_kwargs) -> None:
        calls["transform"] += 1

    _patch_main_dependencies(monkeypatch, cfg)
    monkeypatch.setattr(tune_mod, "_compute_ab_for_all_k", _compute)
    monkeypatch.setattr(tune_mod, "_transform_ab_for_tau", _transform)

    tune_mod.main()

    assert calls["compute"] == 0
    assert calls["transform"] == 0
    assert cfg.best_pt_path.is_file()


def test_main_recomputes_missing_ab_and_transform(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "c_0p1" / "ab_k_64.pt").parent.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "c_0p1" / "ab_k_64.pt").write_bytes(b"ab")

    calls = {"compute": 0, "transform": 0}

    def _compute(_cfg: TuneKTauConfig, ab_multi_path: Path, _c_list: list[float]) -> None:
        calls["compute"] += 1
        ab_multi_path.parent.mkdir(parents=True, exist_ok=True)
        ab_multi_path.write_bytes(b"computed")

    def _transform(_cfg: TuneKTauConfig, _ab_path: Path, _tau: float, transformed_path: Path) -> None:
        calls["transform"] += 1
        transformed_path.parent.mkdir(parents=True, exist_ok=True)
        transformed_path.write_bytes(b"transformed")

    _patch_main_dependencies(monkeypatch, cfg)
    monkeypatch.setattr(tune_mod, "_compute_ab_for_all_k", _compute)
    monkeypatch.setattr(tune_mod, "_transform_ab_for_tau", _transform)

    tune_mod.main()

    assert calls["compute"] == 1
    assert calls["transform"] == 1
    assert (cfg.ab_output_dir / "ab_multi_k.pt").is_file()
    assert (cfg.transform_output_dir / "c_0p1" / "ab_k_64_tau_0.1.pt").is_file()


def test_main_applies_eval_split_override_and_restores_eval_cfg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.eval_cf_split_override = "test"
    cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "c_0p1").mkdir(parents=True, exist_ok=True)
    (cfg.transform_output_dir / "c_0p1").mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "ab_multi_k.pt").write_bytes(b"ready")
    (cfg.transform_output_dir / "c_0p1" / "ab_k_64_tau_0.1.pt").write_bytes(b"transformed")
    (cfg.ab_output_dir / "c_0p1" / "ab_k_64.pt").write_bytes(b"ab")
    original_eval_cfg = cfg.eval_cfg_path.read_text(encoding="utf-8")

    seen_split_override = {"value": False}

    def _run_shell(cmd: str, cwd: Path) -> SimpleNamespace:
        if "eval-closed-form-cp" in cmd:
            current_cfg = cfg.eval_cfg_path.read_text(encoding="utf-8")
            if 'CONFIG_EVAL_CF_SPLIT="test"' in current_cfg:
                seen_split_override["value"] = True
        return SimpleNamespace(
            stdout=f"Artifacts: {(cfg.run_dir / 'artifacts').resolve()}\n",
            returncode=0,
            cwd=cwd,
        )

    _patch_main_dependencies(monkeypatch, cfg)
    monkeypatch.setattr(tune_mod, "_run_shell", _run_shell)

    tune_mod.main()

    assert seen_split_override["value"] is True
    assert cfg.eval_cfg_path.read_text(encoding="utf-8") == original_eval_cfg


def test_main_does_not_apply_eval_split_override_when_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.eval_cf_split_override = ""
    cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "c_0p1").mkdir(parents=True, exist_ok=True)
    (cfg.transform_output_dir / "c_0p1").mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "ab_multi_k.pt").write_bytes(b"ready")
    (cfg.transform_output_dir / "c_0p1" / "ab_k_64_tau_0.1.pt").write_bytes(b"transformed")
    (cfg.ab_output_dir / "c_0p1" / "ab_k_64.pt").write_bytes(b"ab")

    seen_split_override = {"value": False}

    def _run_shell(cmd: str, cwd: Path) -> SimpleNamespace:
        if "eval-closed-form-cp" in cmd:
            current_cfg = cfg.eval_cfg_path.read_text(encoding="utf-8")
            if "CONFIG_EVAL_CF_SPLIT=" in current_cfg:
                seen_split_override["value"] = True
        return SimpleNamespace(
            stdout=f"Artifacts: {(cfg.run_dir / 'artifacts').resolve()}\n",
            returncode=0,
            cwd=cwd,
        )

    _patch_main_dependencies(monkeypatch, cfg)
    monkeypatch.setattr(tune_mod, "_run_shell", _run_shell)

    tune_mod.main()

    assert seen_split_override["value"] is False


def test_main_resumes_partial_progress_and_skips_completed_evals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.tau_list = [0.1, 0.2]
    cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "ab_multi_k.pt").write_bytes(b"ready")
    c_ab_dir = cfg.ab_output_dir / "c_0p1"
    c_tr_dir = cfg.transform_output_dir / "c_0p1"
    c_ab_dir.mkdir(parents=True, exist_ok=True)
    c_tr_dir.mkdir(parents=True, exist_ok=True)
    ab_path = c_ab_dir / "ab_k_64.pt"
    transformed_done = c_tr_dir / "ab_k_64_tau_0.1.pt"
    ab_path.write_bytes(b"ab")
    transformed_done.write_bytes(b"done")

    progress_path = tune_mod._progress_state_path(cfg)
    progress_payload = {
        "version": 1,
        "signature": tune_mod._resume_signature(cfg),
        "completed_trials": [
            {
                "c": 0.1,
                "k": 64,
                "tau": 0.1,
                "val_correctness": 0.4,
                "ab_path": str(ab_path),
                "transformed_path": str(transformed_done),
                "eval_artifacts_dir": str(cfg.run_dir / "artifacts_prev"),
            }
        ],
        "updated_at_unix": 0.0,
    }
    progress_path.write_text(json.dumps(progress_payload, indent=2) + "\n", encoding="utf-8")

    calls = {"transform": 0, "eval": 0}

    _patch_main_dependencies(monkeypatch, cfg, metric=0.5)
    monkeypatch.setattr(tune_mod, "_compute_ab_for_all_k", lambda *_args, **_kwargs: None)

    def _transform(_cfg: TuneKTauConfig, _ab_path: Path, _tau: float, transformed_path: Path) -> None:
        calls["transform"] += 1
        transformed_path.parent.mkdir(parents=True, exist_ok=True)
        transformed_path.write_bytes(b"new")

    def _run_shell(cmd: str, cwd: Path) -> SimpleNamespace:
        if "eval-closed-form-cp" in cmd:
            calls["eval"] += 1
        return SimpleNamespace(
            stdout=f"Artifacts: {(cfg.run_dir / 'artifacts').resolve()}\n",
            returncode=0,
            cwd=cwd,
        )

    monkeypatch.setattr(tune_mod, "_transform_ab_for_tau", _transform)
    monkeypatch.setattr(tune_mod, "_run_shell", _run_shell)

    tune_mod.main()

    assert calls["transform"] == 1
    assert calls["eval"] == 1
    trials = json.loads((cfg.run_dir / "trials.json").read_text(encoding="utf-8"))
    assert len(trials) == 2
    assert any(float(t["tau"]) == pytest.approx(0.1) for t in trials)
    assert any(float(t["tau"]) == pytest.approx(0.2) for t in trials)
