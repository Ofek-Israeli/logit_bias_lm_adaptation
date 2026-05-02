"""Single-source Python config reader using kconfiglib."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def resolve_config_path(config_path: str | None = None) -> Path:
    """Resolve the config file path used by training/eval scripts."""
    base = Path(__file__).resolve().parent.parent
    if config_path is None:
        config_path = os.environ.get("LB_CONFIG_FILE", "")
        if not config_path:
            config_path = str(base / ".config")
        elif not os.path.isabs(config_path):
            config_path = str(base / config_path)
    return Path(config_path).resolve()


def write_config_snapshot(
    destination_dir: str | Path,
    filename: str = "config_used.cfg",
    config_path: str | None = None,
) -> Path:
    """Copy the config used for this run into the run artifact directory."""
    src = resolve_config_path(config_path)
    if not src.is_file():
        raise FileNotFoundError(
            f".config not found at {src}. "
            "Run 'make defconfig' or 'make menuconfig' first."
        )
    dest_dir = Path(destination_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    shutil.copy2(src, dest)
    return dest


def resolve_split_yaml_path(split_yaml_path: str) -> Path:
    """Resolve SPLIT_YAML_PATH against the learning_bias root directory."""
    if not split_yaml_path or not str(split_yaml_path).strip():
        raise ValueError("SPLIT_YAML_PATH is empty; cannot snapshot split YAML.")
    base = Path(__file__).resolve().parent.parent
    path = Path(split_yaml_path)
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def require_split_yaml_path(split_yaml_path: str) -> str:
    """Validate SPLIT_YAML_PATH exists and return the resolved absolute path."""
    if not split_yaml_path or not str(split_yaml_path).strip():
        raise FileNotFoundError("SPLIT_YAML_PATH is required and must point to an existing YAML file.")
    resolved = resolve_split_yaml_path(split_yaml_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"SPLIT_YAML_PATH not found: {split_yaml_path!r} (resolved: {resolved})"
        )
    return str(resolved)


def write_split_yaml_snapshot(
    destination_dir: str | Path,
    split_yaml_path: str,
    filename: str = "split_used.yaml",
) -> Path:
    """Copy the split YAML used for this run into the run artifact directory."""
    src = resolve_split_yaml_path(split_yaml_path)
    if not src.is_file():
        raise FileNotFoundError(
            f"Split YAML not found at {src}. "
            "Set SPLIT_YAML_PATH to a valid YAML file."
        )
    dest_dir = Path(destination_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    shutil.copy2(src, dest)
    return dest


def verify_resume_split_yaml_matches(
    resume_dir: str | Path,
    split_yaml_path: str,
    filename: str = "split_used.yaml",
) -> Path:
    """Ensure resumed run uses the exact same split YAML contents.

    Returns the path to the existing snapshot in *resume_dir* when the
    contents match exactly. Raises ValueError on mismatch.
    """
    existing = Path(resume_dir) / filename
    if not existing.is_file():
        raise FileNotFoundError(
            f"Resume run directory is missing {filename}: {existing}. "
            "Cannot verify split compatibility for resume."
        )
    current = resolve_split_yaml_path(split_yaml_path)
    if not current.is_file():
        raise FileNotFoundError(
            f"Current split YAML not found at {current}. "
            "Set SPLIT_YAML_PATH to a valid YAML file."
        )
    existing_bytes = existing.read_bytes()
    current_bytes = current.read_bytes()
    if existing_bytes != current_bytes:
        raise ValueError(
            "SPLIT_YAML_PATH does not match the YAML used by RESUME_RUN_DIR. "
            f"Current: {current} | Existing snapshot: {existing}. "
            "Use the same split YAML as the original run."
        )
    return existing


def verify_resume_split_yaml_matches_from_checkpoint(
    checkpoint_path: str | Path,
    split_yaml_path: str,
    filename: str = "split_used.yaml",
) -> Path:
    """Ensure checkpoint-based resume uses the exact same split YAML.

    Expects checkpoints to live under ``<run_dir>/checkpoints/``.
    """
    cp = Path(checkpoint_path).resolve()
    if cp.parent.name != "checkpoints":
        raise ValueError(
            f"Checkpoint path must be under a 'checkpoints' directory to verify split compatibility: {cp}"
        )
    run_dir = cp.parent.parent
    return verify_resume_split_yaml_matches(run_dir, split_yaml_path, filename=filename)


def load_config(
    kconfig_path: str | None = None,
    config_path: str | None = None,
) -> dict[str, str]:
    """Load .config via kconfiglib against the Kconfig schema.

    Returns a dict mapping symbol names (without CONFIG_ prefix) to their
    string values.  Booleans are "y" or "n".
    """
    import kconfiglib

    base = Path(__file__).resolve().parent.parent
    if kconfig_path is None:
        kconfig_path = str(base / "Kconfig")
    config_path_resolved = resolve_config_path(config_path)

    if not config_path_resolved.is_file():
        raise FileNotFoundError(
            f".config not found at {config_path_resolved}. "
            "Run 'make defconfig' or 'make menuconfig' first."
        )

    kconf = kconfiglib.Kconfig(kconfig_path, warn=False)
    kconf.load_config(str(config_path_resolved))

    cfg: dict[str, str] = {}
    for sym in kconf.unique_defined_syms:
        cfg[sym.name] = sym.str_value

    gpu = os.environ.get("LB_GPU", "")
    if gpu:
        cfg["DEVICE"] = f"cuda:{gpu}"

    return cfg


def get_designation(cfg: dict[str, str]) -> str:
    """Return active target designation string."""
    return cfg.get("DESIGNATION", "").strip()


def require_designation(cfg: dict[str, str], expected: str) -> None:
    """Raise when configuration designation does not match the target."""
    actual = get_designation(cfg)
    if actual != expected:
        raise ValueError(
            f"This target requires designation={expected!r}, but config has {actual!r}. "
            "Select the matching designation in menuconfig or use the correct config file."
        )


def get_bool(cfg: dict[str, str], key: str, default: bool = False) -> bool:
    return cfg.get(key, "y" if default else "n") == "y"


def get_int(cfg: dict[str, str], key: str, default: int = 0) -> int:
    val = cfg.get(key, str(default))
    return int(val) if val else default


def get_float(cfg: dict[str, str], key: str, default: float = 0.0) -> float:
    val = cfg.get(key, str(default))
    return float(val) if val else default


def get_str(cfg: dict[str, str], key: str, default: str = "") -> str:
    return cfg.get(key, default)


def get_model_backend(cfg: dict[str, str]) -> str:
    backend = get_str(cfg, "MODEL_BACKEND", "transformers").strip().lower()
    alias_map = {
        "transformers": "transformers",
        "hf": "transformers",
        "huggingface": "transformers",
        "vllm": "vllm",
        "vllm_server": "vllm",
        "openai_api": "openai_api",
        "openai": "openai_api",
        "api": "openai_api",
        "remote_api": "openai_api",
    }
    if backend in alias_map:
        return alias_map[backend]
    return "transformers"


def validate_runtime_config(cfg: dict[str, str]) -> None:
    backend = get_model_backend(cfg)
    if backend in {"vllm", "openai_api"}:
        base_url = get_str(cfg, "VLLM_BASE_URL", "").strip()
        if not base_url:
            raise ValueError(
                f"MODEL_BACKEND='{backend}' requires VLLM_BASE_URL in config "
                "(or LB_VLLM_BASE_URL env var)."
            )


def get_int_list(cfg: dict[str, str], key: str) -> list[int]:
    """Parse comma-separated integer list from config.

    Returns [] when key is missing or empty.
    """
    raw = cfg.get(key, "").strip()
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def get_devices(cfg: dict[str, str]) -> list[str]:
    """Parse DEVICE config into a list of device strings.

    Supports comma-separated multi-GPU specs like ``"cuda:0,cuda:2,cuda:3"``.
    """
    raw = cfg.get("DEVICE", "cuda:0")
    return [d.strip() for d in raw.split(",") if d.strip()]


def get_mc_force_explanation_then_answer(cfg: dict[str, str]) -> bool:
    """Whether MC prompts should force explanation-first then final answer."""
    return get_bool(cfg, "MC_FORCE_EXPLANATION_THEN_ANSWER", True)


def get_confirmatory_store_explanation_only(cfg: dict[str, str]) -> bool:
    """Whether confirmatory dataset rows should persist explanation-only text."""
    return get_bool(cfg, "CONFIRMATORY_STORE_EXPLANATION_ONLY", True)


def get_mc_strict_final_answer_parsing(cfg: dict[str, str]) -> bool:
    """Whether MC correctness should use strict final-answer parsing."""
    return get_bool(cfg, "MC_STRICT_FINAL_ANSWER_PARSING", True)


def get_hendrycks_prompt_mode(cfg: dict[str, str]) -> str:
    """Return Hendrycks prompt mode string."""
    mode = get_str(cfg, "HENDRYCKS_PROMPT_MODE", "simple_problem_answer").strip().lower()
    if mode in {"simple_problem_answer", "final_answer_contract"}:
        return mode
    return "simple_problem_answer"


def get_hendrycks_extraction_mode(cfg: dict[str, str]) -> str:
    """Return Hendrycks extraction mode string."""
    mode = get_str(cfg, "HENDRYCKS_EXTRACTION_MODE", "last_dollar_or_last_boxed").strip().lower()
    if mode in {"last_dollar_or_last_boxed", "final_line_then_last_dollar"}:
        return mode
    return "last_dollar_or_last_boxed"


def get_build_logz_use_worker_pool(cfg: dict[str, str]) -> bool:
    """Whether build-logz dataset materialization should use worker parallelism.

    Activation is automatic from the effective device list.
    """
    return len(get_devices(cfg)) > 1


def get_reward_mode(cfg: dict[str, str]) -> str:
    """Derive reward mode string from Kconfig choice symbols."""
    if get_bool(cfg, "REWARD_MODE_CORRECTNESS_LENGTH", False):
        return "correctness - length/max_length"
    return "correctness"


def get_delta_logz_estimator_mode(cfg: dict[str, str]) -> str:
    """Return logZ inner estimator mode for learn-deltas ("original" vs delta-bias-corrected).

    Controlled by ``DELTA_LOGZ_BIAS_CORRECTION``. Legacy configs may still set
    ``DELTA_LOGZ_ESTIMATOR_DELTA_BIAS_CORRECTED`` (removed from Kconfig).
    """
    if get_bool(cfg, "DELTA_LOGZ_BIAS_CORRECTION", False):
        return "delta_bias_corrected"
    if get_bool(cfg, "DELTA_LOGZ_ESTIMATOR_DELTA_BIAS_CORRECTED", False):
        return "delta_bias_corrected"
    return "original"


def get_delta_logz_pipeline_mode(cfg: dict[str, str]) -> str:
    if get_bool(cfg, "DELTA_LOGZ_PIPELINE_MODE_PAPER_Z_FIRST", False):
        return "paper_z_first"
    return "legacy_logmeanexp"


def get_encoder_target_space(cfg: dict[str, str]) -> str:
    if get_bool(cfg, "ENCODER_TARGET_SPACE_LOGZ", False):
        return "logz"
    if get_bool(cfg, "ENCODER_TARGET_SPACE_DELTA", False):
        return "delta"
    return "z"


def get_encoder_c_min(cfg: dict[str, str]) -> int:
    return get_int(cfg, "ENCODER_C_MIN", 1)
