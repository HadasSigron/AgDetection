# reporter.py
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any
from enum import Enum

def _json_default(o):
    # pathlib
    if isinstance(o, Path):
        return str(o)
    # enums
    if isinstance(o, Enum):
        return getattr(o, "value", str(o))
    # numpy (if installed)
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
    except Exception:
        pass
    # set/tuple
    if isinstance(o, (set, tuple)):
        return list(o)
    # fallback
    return str(o)

def save_predictions(run_dir: Path | str, preds: list) -> str:
    out = Path(run_dir) / "predictions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preds, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return str(out)

def save_summary(run_dir: Path | str, metrics: Dict[str, Any], config: Dict[str, Any]) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    (run_dir / "config.used.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
