# core/datasets/factory.py
from __future__ import annotations
from typing import Callable, Dict, Any

# סוג builder: מקבל cfg ומחזיר adapter
DatasetBuilder = Callable[[Any], Any]

# רישום אדפטרים גלובלי
_DATASET_REGISTRY: Dict[str, DatasetBuilder] = {}

def register_dataset(kind: str, builder: DatasetBuilder) -> None:
    """Register a dataset builder under a canonical lowercase kind."""
    _DATASET_REGISTRY[kind.strip().lower()] = builder

def normalize_kind(kind_obj: Any) -> str:
    """Accept Enum/string; normalize to lowercase canonical string."""
    if hasattr(kind_obj, "value"):
        return str(kind_obj.value).lower()
    s = str(kind_obj).lower()
    return s.split(".", 1)[1] if s.startswith("datasetkind.") else s

def build_dataset_adapter(cfg) -> Any:
    """Build adapter by kind via registry (no if/else)."""
    kind = normalize_kind(getattr(cfg.dataset, "kind", ""))
    try:
        builder = _DATASET_REGISTRY[kind]
    except KeyError:
        raise ValueError(f"Unknown dataset kind: {kind}. Registered: {sorted(_DATASET_REGISTRY.keys())}")
    return builder(cfg)

# חשוב: לייבא את מודול הרישום כדי לבצע register בזמן import
import core.datasets as _datasets  # noqa: F401
