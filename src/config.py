"""Configuration loader and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg["project_root"] = str(PROJECT_ROOT)
    for section in ("classification", "detection", "outputs"):
        resolved: Dict[str, Path] = {}
        for key, rel_path in cfg["paths"][section].items():
            resolved[key] = (PROJECT_ROOT / rel_path).resolve()
        cfg["paths"][section] = resolved

    return cfg


def ensure_output_dirs(cfg: Dict[str, Any]) -> None:
    """Create required output directories if they do not exist."""
    for path in cfg["paths"]["outputs"].values():
        Path(path).mkdir(parents=True, exist_ok=True)
