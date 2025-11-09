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


class CombinedScorer:
    """
    Loads a metrics config (YAML/JSON) and computes a weighted combined score.
    """

    def __init__(self, config_path: Optional[str | Path] = None, config_obj: Optional[Dict[str, Any]] = None):
        # Default search path inside repo if not provided
        default_path = Path("configs/metrics.defaults.yaml")
        self._config_path = Path(config_path) if config_path else default_path
        self._rules: Dict[str, MetricRule] = {}
        self._load(config_obj=config_obj)

    def _load(self, *, config_obj: Optional[Dict[str, Any]] = None) -> None:
        data: Dict[str, Any] = {}
        if config_obj is not None:
            data = dict(config_obj)
        else:
            p = self._config_path.expanduser()
            if p.exists():
                text = p.read_text(encoding="utf-8")
                if p.suffix.lower() in (".yaml", ".yml"):
                    if yaml is None:
                        raise RuntimeError("PyYAML is not installed but a YAML config was provided.")
                    data = yaml.safe_load(text) or {}
                else:
                    data = json.loads(text)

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
        """
        Compute combined score from a metrics dict (keys are case-insensitive).
        Unknown/missing metrics are skipped.
        """
        if not metrics:
            return 0.0
        ml = {str(k).lower(): v for k, v in metrics.items()}

        num = 0.0
        den = 0.0
        for key, rule in self._rules.items():
            w = max(0.0, float(rule.weight))
            if w == 0.0:
                continue
            if key not in ml:
                continue
            norm = rule.normalize(ml[key])
            if norm is None:
                continue
            num += w * float(norm)
            den += w
        if den == 0.0:
            return 0.0
        return float(num / den)
