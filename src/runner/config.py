"""Load and validate YAML config."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str = "configs/default.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg
