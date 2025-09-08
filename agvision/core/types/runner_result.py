# core/types/runner_result.py
from typing import Dict, TypedDict, Any


class RunnerResult(TypedDict):
    """
    התוצאה התקנית שכל Runner חייב להחזיר.
    - metrics: מדדי ביצוע (float)
    - artifacts: נתיבי קבצים/URI של תוצרים (str)
    """
    metrics: Dict[str, float]
    artifacts: Dict[str, str]


def ensure_runner_result(obj: Any) -> RunnerResult:
    """
    מוודאת שמבנה התוצאה תקין, וממירה טיפוסים 'שובבים' (כמו numpy.float32) ל-float/str.
    זורקת ValueError אם המבנה לא תקין.
    """
    if not isinstance(obj, dict) or "metrics" not in obj or "artifacts" not in obj:
        raise ValueError("Runner must return {'metrics': {...}, 'artifacts': {...}}")

    metrics = obj["metrics"]
    artifacts = obj["artifacts"]

    if not isinstance(metrics, dict) or not isinstance(artifacts, dict):
        raise ValueError("metrics/artifacts must be dicts")

    # המרות בטוחות
    safe_metrics = {str(k): float(v) for k, v in metrics.items()}
    safe_artifacts = {str(k): str(v) for k, v in artifacts.items()}

    return {"metrics": safe_metrics, "artifacts": safe_artifacts}
