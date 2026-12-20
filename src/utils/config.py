"""Configuration management for smoke and full GPU experiment profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(config_path: str | Path | None = None, mode: str = "full") -> Dict[str, Any]:
    """Load YAML config and attach active profile ('full' or 'smoke') as `cfg['run']`."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if mode not in ("full", "smoke", "a100"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'full', 'smoke', or 'a100'.")

    cfg["mode"] = mode
    cfg["run"] = cfg[mode]
    cfg["project_root"] = str(PROJECT_ROOT)

    # Resolve all paths relative to project root
    resolved = {}
    for key, rel in cfg["paths"].items():
        resolved[key] = str((PROJECT_ROOT / rel).resolve())
    cfg["resolved_paths"] = resolved
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create output, checkpoint, figure, and data directories if missing."""
    for key in ("data_dir", "self_annotated_dir", "checkpoints_dir", "outputs_dir", "figures_dir", "docs_dir"):
        Path(cfg["resolved_paths"][key]).mkdir(parents=True, exist_ok=True)
    Path(cfg["resolved_paths"]["metrics_file"]).parent.mkdir(parents=True, exist_ok=True)
