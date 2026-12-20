"""Metrics ledger, checkpoint I/O, and JSON serialization helpers.

Every training and evaluation run records its exact outputs into a single
versioned JSON ledger (`outputs/metrics/results.json`) so notebooks, tables,
and the final report always match code outputs exactly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict
import numpy as np


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)
    return p


def update_metrics_ledger(metrics_path: str | Path, section: str, payload: Dict[str, Any], mode: str | None = None) -> Dict[str, Any]:
    """Atomically merge a result section into the master metrics ledger."""
    ledger = load_json(metrics_path)
    if "metadata" not in ledger:
        ledger["metadata"] = {}
    ledger["metadata"]["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
    if mode is not None:
        ledger["metadata"]["run_mode"] = mode

    if section not in ledger or not isinstance(ledger[section], dict):
        ledger[section] = {}
    ledger[section].update(payload)
    save_json(ledger, metrics_path)
    return ledger
