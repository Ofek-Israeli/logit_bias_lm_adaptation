from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
import tune_k_tau as tune_mod  # noqa: E402
from tune_k_tau import (  # noqa: E402
    TuneKTauConfig,
    _materialize_per_k_ab,
    _parse_float_list,
    _parse_int_list,
    _set_eval_checkpoint_path,
    _set_eval_split_path,
    _write_matrix_txt,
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
        _parse_float_list("", key="T")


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


def test_materialize_per_k_ab_extracts_each_tensor(tmp_path: Path) -> None:
    src = tmp_path / "ab_multi.pt"
    out_dir = tmp_path / "ab"
    payload = {
        "k_1": torch.zeros((3, 2), dtype=torch.float32),
        "k_4": torch.ones((3, 2), dtype=torch.float32),
    }
    torch.save(payload, src)
    out = _materialize_per_k_ab(src, [1, 4], out_dir)
    assert set(out.keys()) == {1, 4}
    assert out[1].is_file()
    assert out[4].is_file()
    t1 = torch.load(out[1], map_location="cpu")
    t4 = torch.load(out[4], map_location="cpu")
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
        c=0.1,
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
        "_materialize_per_k_ab",
        lambda _ab_multi, _k_list, out_dir: {64: out_dir / "ab_k_64.pt"},
    )


def test_main_auto_resumes_existing_ab_and_transform(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    ab_multi_path = cfg.ab_output_dir / "ab_multi_k.pt"
    transformed_path = cfg.transform_output_dir / "ab_k_64_tau_0.1.pt"
    ab_multi_path.write_bytes(b"ready")
    transformed_path.write_bytes(b"transformed")
    (cfg.ab_output_dir / "ab_k_64.pt").write_bytes(b"ab")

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
    (cfg.ab_output_dir / "ab_k_64.pt").parent.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "ab_k_64.pt").write_bytes(b"ab")

    calls = {"compute": 0, "transform": 0}

    def _compute(_cfg: TuneKTauConfig, ab_multi_path: Path) -> None:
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
    assert (cfg.transform_output_dir / "ab_k_64_tau_0.1.pt").is_file()


def test_main_applies_eval_split_override_and_restores_eval_cfg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _mk_cfg(tmp_path)
    cfg.eval_cf_split_override = "test"
    cfg.ab_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.transform_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (cfg.ab_output_dir / "ab_multi_k.pt").write_bytes(b"ready")
    (cfg.transform_output_dir / "ab_k_64_tau_0.1.pt").write_bytes(b"transformed")
    (cfg.ab_output_dir / "ab_k_64.pt").write_bytes(b"ab")
    original_eval_cfg = cfg.eval_cfg_path.read_text(encoding="utf-8")

    seen_split_override = {"value": False}

    def _run_shell(cmd: str, cwd: Path) -> SimpleNamespace:
        if cmd == tune_mod.EVAL_CMD:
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
    (cfg.ab_output_dir / "ab_multi_k.pt").write_bytes(b"ready")
    (cfg.transform_output_dir / "ab_k_64_tau_0.1.pt").write_bytes(b"transformed")
    (cfg.ab_output_dir / "ab_k_64.pt").write_bytes(b"ab")

    seen_split_override = {"value": False}

    def _run_shell(cmd: str, cwd: Path) -> SimpleNamespace:
        if cmd == tune_mod.EVAL_CMD:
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
