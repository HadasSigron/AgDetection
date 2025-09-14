# ui/workers/eval_worker.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from core.datasets.factory import build_dataset_adapter
from core.runners.registry import get_runner
from ui.workers.eval_worker_merge import build_appconfig


def run_once(
    benchmark_yaml: str,
    model_name: str,
    overrides: Optional[Dict[str, Any]] = None,
    cancel_token: Any | None = None,
) -> Dict[str, Any]:
    """
    Minimal end-to-end execution:
      YAML -> AppConfig -> Dataset Adapter -> Runner.run()

    Inputs:
      benchmark_yaml: Path to the benchmark YAML (required).
      model_name:     Name of the script plugin under models/<name>.py (required).
      overrides:      Optional shallow dict to tweak 'eval', 'model', 'dataset', or 'paths'.
      cancel_token:   Optional cooperative cancel object exposing .is_set().

    Returns:
      A dict with:
        - 'metrics':  numeric metrics computed by the runner
        - 'artifacts': paths to produced artifacts (e.g., predictions.json, run_dir, etc.)

    Notes:
      * This is a synchronous helper; call it from a background thread if needed.
      * The runner and adapters are AppConfig-native and require no UI-specific knowledge.
    """
    # 1) Build a strongly-typed AppConfig (forces model.format='script')
    cfg = build_appconfig(benchmark_yaml=benchmark_yaml, model_name=model_name, overrides=overrides)

    # 2) Construct the dataset adapter from cfg.dataset.kind
    dataset = build_dataset_adapter(cfg)

    # 3) Pick the runner by cfg.task (enum- or string-friendly)
    runner = get_runner(cfg.task)

    # 4) Run and collect result
    result = runner.run(dataset, cfg, cancel_token)

    # 5) Persist the exact config used next to the artifacts (nice to have)
    out_dir = result.get("artifacts", {}).get("run_dir") or result.get("artifacts", {}).get("out_dir")
    if out_dir:
        out_path = Path(out_dir) / "run_config.json"
        try:
            # AppConfig is a pydantic/dataclass-like model; prefer its JSON dump if available
            cfg_json = cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg)
            out_path.write_text(cfg_json, encoding="utf-8")
        except Exception:
            # Never fail the run just because of config persistence
            pass

    return result
