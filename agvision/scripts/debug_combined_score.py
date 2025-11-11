# scripts/debug_combined_score.py
# Purpose: quickly debug why CombinedScorer returns 0.0
# Notes: comments are in English only (as requested)

from pathlib import Path
from typing import Any, Dict

# >>> Adjust this import to your actual module path <<<
# If your class lives at e.g. agvision.core.metrics.combined_score, import from there:
try:
    from agvision.core.metrics.combined import CombinedScorer  # <-- change path if needed
except Exception:
    # Fallback if you pasted the class into this same file for a quick test:
    raise RuntimeError("Fix the import for CombinedScorer to match your project structure.")

def debug_score(scorer: "CombinedScorer", metrics: Dict[str, Any]) -> None:
    """Prints per-metric decisions so you can see exactly why den==0."""
    ml = {str(k).lower(): v for k, v in metrics.items()}
    print("\n--- RULES ---")
    for k in scorer._rules.keys():
        print("rule:", k)
    print("\n--- METRICS (lowercased keys) ---")
    for k, v in ml.items():
        print(f"{k} = {v!r}")

    num = den = 0.0
    print("\n--- WALK ---")
    for k, rule in scorer._rules.items():
        w = max(0.0, float(rule.weight))
        if k not in ml:
            print(f"[SKIP] missing metric: {k}")
            continue
        if w == 0.0:
            print(f"[SKIP] zero weight: {k}")
            continue
        norm = rule.normalize(ml[k])
        if norm is None:
            print(f"[SKIP] invalid range/value: {k}  (min={rule.min}, max={rule.max}, val={ml.get(k)!r})")
            continue
        num += w * float(norm)
        den += w
        print(f"[OK] {k}: weight={w}  norm={norm:.4f}")

    print("\n--- RESULT ---")
    if den == 0.0:
        print("den == 0  → Combined score will be 0.0")
    else:
        print(f"num={num:.6f}  den={den:.6f}  combined={num/den:.6f}")

if __name__ == "__main__":
    # 1) Point to your metrics defaults file explicitly to avoid CWD issues:
    cfg_path = Path("agvision/configs/metrics.defaults.yaml")  # <-- adjust if needed

    # 2) Build the scorer. Prefer explicit path so the file definitely loads.
    s = CombinedScorer(config_path=cfg_path)

    # 3) Paste the *exact* metrics dict that your runner/UI produces:
    sample_metrics = {
        # EXAMPLES — replace with your real keys & values:
        "accuracy": 0.82,
        "f1": 0.79,
        "latency": 45.0,
        # If your real keys are different (e.g. "map50", "miou"), put them here.
    }

    debug_score(s, sample_metrics)
