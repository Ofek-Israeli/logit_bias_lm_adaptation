from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from config_loader import (
    get_delta_logz_pipeline_mode,
    get_encoder_target_space,
)


def test_pipeline_mode_choice_mapping():
    cfg = {"DELTA_LOGZ_PIPELINE_MODE_PAPER_Z_FIRST": "y"}
    assert get_delta_logz_pipeline_mode(cfg) == "paper_z_first"


def test_encoder_target_space_default():
    cfg = {}
    assert get_encoder_target_space(cfg) == "z"


def test_kconfig_has_no_z_formula_toggle_symbol():
    kconfig = Path(__file__).resolve().parent.parent / "Kconfig"
    text = kconfig.read_text()
    assert "DELTA_Z_EXP_FORMULA_EXP_R_OVER_TAU" not in text


def test_kconfig_has_no_dataset_format_toggles():
    kconfig = Path(__file__).resolve().parent.parent / "Kconfig"
    text = kconfig.read_text()
    assert "DELTA_DATASET_SAVE_TOKEN_IDS" not in text
    assert "DELTA_DATASET_SAVE_TEXT" not in text


def test_kconfig_has_paper_mode_temperature_knobs_gated_to_build_dataset():
    kconfig = Path(__file__).resolve().parent.parent / "Kconfig"
    text = kconfig.read_text()
    assert "config DELTA_PAPER_TRAJECTORY_TEMPERATURE" in text
    assert "config DELTA_PAPER_CONTINUATION_TEMPERATURE" in text
    assert "config DELTA_PAPER_FIXED_TOKEN_TEMPERATURE" in text
    gate = "depends on DESIGNATION_BUILD_LOGZ_DATASET && DELTA_LOGZ_ENABLE && DELTA_LOGZ_PIPELINE_MODE_PAPER_Z_FIRST"
    assert text.count(gate) >= 3


def test_kconfig_mentions_auto_build_logz_worker_parallelism():
    kconfig = Path(__file__).resolve().parent.parent / "Kconfig"
    text = kconfig.read_text()
    assert "auto-enables" in text
    assert "build_counterfactual_dataset uses this list directly" in text

