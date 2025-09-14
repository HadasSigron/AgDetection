# ui/workers/eval_worker_merge.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import yaml

from core.config.schema import AppConfig
from core.config.defaults import apply_task_defaults


def _shallow_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    """
    Tiny shallow merge helper.
    Only merges top-level keys (e.g., 'eval', 'model', 'dataset', 'paths').
    """
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            dst[k].update(v)
        else:
            dst[k] = v


def build_appconfig(
    benchmark_yaml: str,
    model_name: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> AppConfig:
    """
    Build a strongly-typed AppConfig from:
      - A benchmark YAML (required)
      - The selected model name (required)
      - Optional UI overrides (optional, shallow)

    Rules:
      * Forces model.format='script' and model.name=<model_name>
      * Leaves all other knobs to the YAML (and task defaults)
      * Applies task-aware defaults at the end

    Raises:
      FileNotFoundError / ValueError on invalid inputs.
    """
    ypath = Path(benchmark_yaml)
    if not ypath.exists() or not ypath.is_file():
        raise FileNotFoundError(f"Benchmark YAML not found: {ypath}")

    data = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Benchmark YAML must define a mapping (dict-like), got: {type(data)}")

    # Ensure model section and force script plugin by design
    data.setdefault("model", {})
    data["model"]["format"] = "script"
    data["model"]["name"] = str(model_name)

    # Apply optional overrides (kept minimal and shallow)
    if overrides:
        _shallow_merge(data, overrides)

    # Build typed config and apply defaults
    cfg = AppConfig(**data)
    cfg = apply_task_defaults(cfg)
    return cfg
