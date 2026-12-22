"""Load the YAML config. All settings live there, not in the code."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read a config file and make its paths absolute.

    Relative paths are taken from the project root, so the scripts and
    notebooks work from any folder.
    """
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {name: PROJECT_ROOT / p for name, p in config["paths"].items()}
    return config
