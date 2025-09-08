"""Reporter for saving artifacts (placeholder)."""
from __future__ import annotations
import json, time
from pathlib import Path
from typing import Dict, Any

def make_run_dir(task: str, domain: str, benchmark: str) -> Path:
    ts = time.strftime("%Y%m%d_%H%M%S")
    p = Path("runs") / task / domain / benchmark / ts
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_predictions(run_dir: Path, preds: list) -> str:
    out = run_dir / "predictions.json"
    out.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
    return str(out)

def save_summary(run_dir: Path, metrics: Dict[str, Any], config: Dict[str, Any]) -> None:
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "config.used.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
