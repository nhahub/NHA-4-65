from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_project_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML project config with predictable defaults."""
    path = Path(config_path) if config_path else Path("config/config.yaml")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def get_global_seed(cfg: dict[str, Any]) -> int:
    """Read one canonical seed from config."""
    return int(cfg.get("reproducibility", {}).get("random_seed", 42))


def set_global_seed(seed: int) -> None:
    """Set baseline deterministic seeds for Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)
