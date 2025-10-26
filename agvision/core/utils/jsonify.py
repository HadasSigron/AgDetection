from __future__ import annotations
from pathlib import Path
from enum import Enum
import datetime as _dt

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

def to_jsonable(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (_dt.date, _dt.datetime)):
        return obj.isoformat()
    if _np is not None and isinstance(obj, (_np.integer, _np.floating, _np.bool_)):
        return obj.item()
    return str(obj)
