"""
Combined score computation (config-driven).

This module computes a single "combined_score" out of multiple metrics by:
- Normalizing each metric to [0..1] using min/max from a config file
- Inverting metrics where "low is good"
- Weighted averaging using per-metric weights

Config shape (YAML/JSON):
metrics:
  accuracy: { weight: 0.4, direction: "high", min: 0.0, max: 1.0 }
  f1:       { weight: 0.4, direction: "high", min: 0.0, max: 1.0 }
  latency:  { weight: 0.2, direction: "low",  min: 10.0, max: 300.0 }

Notes:
- Missing metrics or invalid ranges contribute zero weight (skipped).
- If all weights end up zero → returns 0.0 (safe default).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional

import json

try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # optional if using JSON only


@dataclass
class MetricRule:
    weight: float
    direction: str  # "high" or "low"
    min: float
    max: float

    def normalize(self, value: float) -> Optional[float]:
        """Normalize a raw value into [0..1]. Returns None if invalid range or value."""
        try:
            v = float(value)
            r = float(self.max) - float(self.min)
            if r <= 0:
                return None
            x = (v - float(self.min)) / r
            x = 0.0 if x < 0 else (1.0 if x > 1 else x)
            if str(self.direction).lower() in ("low", "low_is_good", "lower", "min"):
                x = 1.0 - x
            return x
        except Exception:
            return None


from importlib import resources

class CombinedScorer:
    """
    Loads a metrics config (YAML/JSON) and computes a weighted combined score.
    """
    def __init__(self, config_path: Optional[str | Path] = None, config_obj: Optional[Dict[str, Any]] = None):
        # Prefer explicit config_obj / config_path; fallback to package resource
        self._rules: Dict[str, MetricRule] = {}
        self._config_path = Path(config_path) if config_path else None
        self._config_obj = config_obj
        self._load()

    def _load(self) -> None:
        data: Dict[str, Any] = {}
        if self._config_obj is not None:
            data = dict(self._config_obj)
        elif self._config_path is not None:
            p = Path(self._config_path).expanduser()
            text = p.read_text(encoding="utf-8")
            data = (yaml.safe_load(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)) or {}
        else:
            # Load from package resource to avoid CWD issues
            with resources.files("agvision.configs").joinpath("metrics.defaults.yaml").open("rb") as f:
                text = f.read().decode("utf-8")
            data = yaml.safe_load(text) or {}
        rules: Dict[str, MetricRule] = {}
        for name, cfg in (data.get("metrics") or {}).items():
            try:
                rules[str(name).lower()] = MetricRule(
                    weight=float(cfg.get("weight", 0.0)),
                    direction=str(cfg.get("direction", "high")).lower(),
                    min=float(cfg.get("min", 0.0)),
                    max=float(cfg.get("max", 1.0)),
                )
            except Exception:
                # Skip invalid entries silently — keeps system resilient
                continue
        self._rules = rules

    def combined_score(self, metrics: Dict[str, Any]) -> float:
        if not metrics:
            # Optional: warn once
            return 0.0
        ml = {str(k).lower(): v for k, v in metrics.items()}
        num = den = 0.0
        skipped = []  # collect reasons

        for key, rule in self._rules.items():
            w = max(0.0, float(rule.weight))
            if w == 0.0:
                skipped.append((key, "zero_weight"))
                continue
            if key not in ml:
                skipped.append((key, "missing_metric"))
                continue
            norm = rule.normalize(ml[key])
            if norm is None:
                skipped.append((key, f"invalid_range_or_value(min={rule.min},max={rule.max},val={ml.get(key)!r})"))
                continue
            num += w * float(norm)
            den += w

        if den == 0.0:
            # Replace with your logger
            print(f"[CombinedScorer] All rules skipped → returning 0. "
                f"reasons={skipped}  metrics_keys={list(ml.keys())}")
            return 0.0
        return float(num / den)

