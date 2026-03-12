"""Single-source Python config reader using kconfiglib."""

from __future__ import annotations

import os
from pathlib import Path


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
    if config_path is None:
        config_path = os.environ.get("LB_CONFIG_FILE", "")
        if not config_path:
            config_path = str(base / ".config")
        elif not os.path.isabs(config_path):
            config_path = str(base / config_path)

    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f".config not found at {config_path}. "
            "Run 'make defconfig' or 'make menuconfig' first."
        )

    kconf = kconfiglib.Kconfig(kconfig_path, warn=False)
    kconf.load_config(config_path)

    cfg: dict[str, str] = {}
    for sym in kconf.unique_defined_syms:
        cfg[sym.name] = sym.str_value

    return cfg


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
