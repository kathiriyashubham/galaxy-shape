"""Configuration loading for the Galaxy Shape AI project."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("configs/classify.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the YAML config and make every ``paths`` entry absolute (relative to the root)."""
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "paths" not in cfg:
        raise ValueError(f"Config {config_path} must be a mapping with a 'paths' section.")

    root = config_path.parent.parent
    cfg["paths"] = {k: str((root / v).resolve()) for k, v in cfg["paths"].items()}
    cfg["config_path"] = str(config_path)
    return cfg
