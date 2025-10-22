# core/runners/classifier_runner.py
from __future__ import annotations

import os
import json
import time
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from core.runners.base import BaseRunner
from core.config.schema import AppConfig, ModelFormat
from core.models.registry import load_classifier
from core.types.runner_result import RunnerResult, ensure_runner_result
from core.metrics.classification import compute_metrics_from_config

# === NEW: infra for incremental runs ===
from core.eval.hashing import dict_sig, model_sig, sample_key
from core.eval.store import CacheStore
from core.eval.db_utils import open_runsdb
from core.eval.runs import make_run_dir
from core.eval.reporter import save_summary

# ------------------------------- helpers --------------------------------------

def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check. Supports tokens with .is_set() or truthy flags."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """
    Normalized access over dataset adapters.

    Expected per-sample keys (classification):
      { "id": int, "path": str, "label": int }
    """
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    return iter(dataset)


def _safe_str(x: object) -> str:
    """
    Convert enums / objects to a clean string for path segments.
    - If x has `.value`, use it; else use str(x).
    - Strip/replace path-unfriendly characters.
    """
    try:
        val = getattr(x, "value", x)
    except Exception:
        val = x
    s = str(val)
    return s.replace(os.sep, "_").replace(":", "_").strip()


def _task_name(_: AppConfig) -> str:
    return "Classification"


def _resolve_domain(cfg: AppConfig) -> str:
    if hasattr(cfg, "domain") and cfg.domain is not None:
        return _safe_str(cfg.domain)
    if hasattr(cfg, "benchmark") and getattr(cfg.benchmark, "domain", None) is not None:
        return _safe_str(cfg.benchmark.domain)
    return "default"


def _resolve_benchmark(cfg: AppConfig) -> str:
    for key in ("benchmark_id", "benchmark_name"):
        if hasattr(cfg, key) and getattr(cfg, key):
            return _safe_str(getattr(cfg, key))
    if hasattr(cfg, "benchmark"):
        for key in ("id", "name"):
            if hasattr(cfg.benchmark, key) and getattr(cfg.benchmark, key):
                return _safe_str(getattr(cfg.benchmark, key))
    return "benchmark"


def _runs_root(cfg: AppConfig) -> Path:
    try:
        root = getattr(getattr(cfg, "outputs", None), "root_dir", None)
        if root:
            return Path(str(root))
    except Exception:
        pass
    try:
        root = getattr(getattr(cfg, "paths", None), "runs_root", None)
        if root:
            return Path(str(root))
    except Exception:
        pass
    return Path("runs")


def _out_dir(cfg: AppConfig) -> Path:
    """
    Create: runs/<Task>/<Domain>/<Benchmark>/<YYYYmmdd_HHMMSS>/
    If cfg.eval.params['out_dir'] is provided, use it as-is.
    NOTE: kept for backward compatibility; we now prefer make_run_dir(cfg).
    """
    params = getattr(cfg.eval, "params", {}) if hasattr(cfg, "eval") else {}
    user_out = params.get("out_dir")
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p

    root = _runs_root(cfg)
    out = root / _task_name(cfg) / _resolve_domain(cfg) / _resolve_benchmark(cfg) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _dynamic_import(script_path: Path) -> Any:
    """
    Import a Python module from a filesystem path (no package install required).

    The module is expected to expose a callable entrypoint (default: 'build')
    that returns a classifier object implementing either:
      - predict_batch(paths: List[str]) -> tuple[List[int], Optional[List[List[float]]]]
      - predict(path: str) -> int
    """
    sp = script_path.resolve()
    if not sp.exists():
        raise FileNotFoundError(f"Script plugin not found: {sp}")
    spec = importlib.util.spec_from_file_location(sp.stem, sp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for: {sp}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[assignment]
    return module


def _build_classifier_from_script(cfg: AppConfig) -> Any:
    """
    Build a classifier from a user script.

    Lookup order:
      - cfg.model.extra['script_path']
      - models/<cfg.model.name>.py

    Entrypoint name:
      - cfg.model.extra['entrypoint'] or 'build'
    """
    extra = dict(cfg.model.extra or {})
    entry_name = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra["script_path"])) if extra.get("script_path") else (Path("models") / f"{cfg.model.name}.py")

    module = _dynamic_import(script_path)
    if not hasattr(module, entry_name):
        raise AttributeError(
            f"Entrypoint '{entry_name}' not found in {script_path}. "
            f"Expected a callable that returns a model."
        )
    return getattr(module, entry_name)(cfg)


def _load_classifier(cfg: AppConfig) -> Any:
    """
    Build/Load a classifier according to cfg.model.format:

      - script      → dynamic plugin file (models/<name>.py)
      - onnx/timm/… → via core.models.registry.load_classifier(opts)
    """
    fmt = cfg.model.format

    if fmt == ModelFormat.script:
        return _build_classifier_from_script(cfg)

    # Registry-backed loaders (e.g., '.onnx' -> core.models.onnx_classifier.OnnxClassifier)
    weights = (getattr(cfg.model, "weights", None) or cfg.model.path)
    weights = Path(str(weights)).as_posix()

    device = (getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu")
    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 224)) or 224)

    # Optional normalization and behavior (model.* overrides eval.params.*)
    params = dict(getattr(cfg.eval, "params", {}) or {})
    extra  = dict(getattr(cfg.model, "extra", {}) or {})
    mean = tuple(extra.get("mean", params.get("mean", (0.485, 0.456, 0.406))))
    std  = tuple(extra.get("std",  params.get("std",  (0.229, 0.224, 0.225))))
    return_probs = bool(extra.get("return_probs", params.get("return_probs", True)))

    return load_classifier({
        "model_path": weights,
        "device": device,
        "imgsz": imgsz,
        "mean": mean,
        "std":  std,
        "return_probs": return_probs,
    })


# --------------------------------- runner --------------------------------------

class ClassifierRunner(BaseRunner):
    """
    AppConfig-native classification runner with incremental cache + stop/resume.

    Modes:
      (A) Eval-only:
          If cfg.eval.params['predictions_json'] is provided, load predictions and
          compute metrics without running inference.

      (B) Inference (new-run):
          Build a model and run batched inference with cache+DB status.

      (C) Resume:
          Use .resume(dataset, cfg, run_id, cancel_token) to continue a paused run.

    Outputs:
      - metrics: accuracy / precision / recall / f1 (see compute_metrics_from_config)
      - artifacts:
          * predictions.jsonl (streaming) + predictions.json (optional)
          * progress.json
          * runtime_sec (only on new-run path)
          * run_dir
    """

    # ---------------------------- public API ---------------------------------

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        """
        Start a NEW run (or eval-only if predictions_json provided).
        """
        t0 = time.time()

        # --------- (A) Eval-only: use precomputed predictions ----------
        pred_json_path = getattr(cfg.eval, "params", {}).get("predictions_json")
        if pred_json_path:
            out_dir = make_run_dir(cfg)  # keep parity and artifacts even in eval-only
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]

            probs_list = [p.get("probs") for p in preds]
            probs = None
            if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list):
                probs = probs_list  # type: ignore[assignment]

            avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
            strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))

            metrics = compute_metrics_from_config(
                y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict
            )

            save_summary(out_dir, metrics, {
                "task": getattr(cfg.task, "value", str(cfg.task)),
                "domain": getattr(cfg.domain, "value", str(cfg.domain)),
                "benchmark": str(getattr(cfg, "benchmark_name", "")),
            })

            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(pred_json_path),
                    "runtime_sec": f"{time.time() - t0:.3f}",
                    "run_dir": str(out_dir),
                },
            })

        # --------- (B) Inference: NEW run with cache+DB ----------
        model = _load_classifier(cfg)
        boot = self._bootstrap_new_run(dataset, cfg, model)
        processed_delta, all_preds = self._process_batches(
            model=model, cfg=cfg, run_id=boot["run_id"], batches=boot["batches"], total=boot["total"],
            cfg_sig=boot["cfg_sig"], mdl_sig=boot["mdl_sig"], cache=boot["cache"], rdb=boot["rdb"],
            preds_jsonl=boot["preds_jsonl"], progress_json=boot["progress_json"], cancel_token=cancel_token
        )

        # If paused mid-run, return partial status without metrics rollup
        if _is_cancelled(cancel_token):
            return ensure_runner_result({
                "metrics": {"status": "paused"},
                "artifacts": {"run_dir": str(boot["out_dir"])},
            })

        # --- Final metrics rollup (same as before) ---
        avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
        requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])

        probs_list = [p.get("probs") for p in all_preds]
        probs = probs_list if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list) else None

        strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))
        metrics = compute_metrics_from_config(
            [int(p["label"]) for p in all_preds],
            [int(p["pred"])  for p in all_preds],
            probs=probs, requested=requested, average=avg, strict=strict
        )

        # Optional: write a compact predictions.json (besides the streaming .jsonl)
        preds_json = Path(boot["out_dir"]) / "predictions.json"
        preds_json.write_text(json.dumps(all_preds, ensure_ascii=False), encoding="utf-8")

        save_summary(boot["out_dir"], metrics, {
            "task": getattr(cfg.task, "value", str(cfg.task)),
            "domain": getattr(cfg.domain, "value", str(cfg.domain)),
            "benchmark": str(getattr(cfg, "benchmark_name", "")),
        })

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_json),
                "runtime_sec": f"{time.time() - t0:.3f}",
                "run_dir": str(boot["out_dir"]),
            },
        })

    def resume(self, dataset: Any, cfg: AppConfig, run_id: int, cancel_token: Any | None = None) -> RunnerResult:
        """
        Resume a paused run_id: processes only samples with status='pending',
        respects cache hits, and updates artifacts incrementally.
        """
        model = _load_classifier(cfg)

        # Re-open stores and validate run
        runs_root = _runs_root(cfg).expanduser().resolve()
        cache = CacheStore(runs_root / ".cache.sqlite")
        rdb, _ = open_runsdb(cfg, runs_root)

        row = rdb.get_run(run_id)
        if not row:
            raise RuntimeError(f"Run id {run_id} not found")

        # Rebuild signatures and validate against stored hashes
        try:
            cfg_dict = cfg.model_dump()
        except Exception:
            try:
                cfg_dict = cfg.dict()
            except Exception:
                cfg_dict = json.loads(json.dumps(cfg, default=str))
        cfg_sig = dict_sig(cfg_dict)
        weights = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
        mdl_sig = model_sig(weights)

        if row["config_hash"] != cfg_sig or row["model_hash"] != mdl_sig:
            raise RuntimeError("Config/model changed since run start; refusing to resume.")

        out_dir = Path(row["run_dir"])
        preds_jsonl = out_dir / "predictions.jsonl"
        progress_json = out_dir / "progress.json"
        total = int(row["total_samples"])

        # Build batches list containing only pending samples (by batch index)
        # We need labels for classification, so build a quick lookup from dataset
        label_lookup: Dict[str, int] = {}
        for s in _iter_samples(dataset):
            label_lookup[str(s["path"])] = int(s["label"])

        bidx = 0
        batches: List[List[Dict[str, Any]]] = []
        while True:
            pending_ids = list(rdb.iter_pending_samples(run_id, bidx))
            if pending_ids:
                batch = [{"path": sid, "label": label_lookup.get(sid, 0)} for sid in pending_ids]
                batches.append(batch)
                bidx += 1
                continue
            # lookahead: if no pending ahead, exit
            look1 = list(rdb.iter_pending_samples(run_id, bidx + 1))
            look2 = list(rdb.iter_pending_samples(run_id, bidx + 2))
            if not look1 and not look2:
                break
            bidx += 1

        # Process only those pending batches
        _, all_preds = self._process_batches(
            model=model, cfg=cfg, run_id=run_id, batches=batches, total=total,
            cfg_sig=cfg_sig, mdl_sig=mdl_sig, cache=cache, rdb=rdb,
            preds_jsonl=preds_jsonl, progress_json=progress_json, cancel_token=cancel_token
        )

        if _is_cancelled(cancel_token):
            return ensure_runner_result({
                "metrics": {"status": "paused"},
                "artifacts": {"run_dir": str(out_dir)},
            })

        # Final rollup
        avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
        requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
        probs_list = [p.get("probs") for p in all_preds]
        probs = probs_list if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list) else None
        strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))

        metrics = compute_metrics_from_config(
            [int(p["label"]) for p in all_preds],
            [int(p["pred"])  for p in all_preds],
            probs=probs, requested=requested, average=avg, strict=strict
        )
        save_summary(out_dir, metrics, {
            "task": getattr(cfg.task, "value", str(cfg.task)),
            "domain": getattr(cfg.domain, "value", str(cfg.domain)),
            "benchmark": str(getattr(cfg, "benchmark_name", "")),
        })
        return ensure_runner_result({"metrics": metrics, "artifacts": {"run_dir": str(out_dir)}})

    # ---------------------------- internal ---------------------------------

    def _bootstrap_new_run(self, dataset: Any, cfg: AppConfig, model: Any) -> Dict[str, Any]:
        """
        Create run/batches/samples in DB, honor cache for initial skipped samples,
        and set up partial artifacts.
        """
        runs_root = _runs_root(cfg).expanduser().resolve()

        # Stable cfg dict for hashing
        try:
            cfg_dict = cfg.model_dump()
        except Exception:
            try:
                cfg_dict = cfg.dict()
            except Exception:
                cfg_dict = json.loads(json.dumps(cfg, default=str))

        cfg_sig = dict_sig(cfg_dict)
        weights = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
        mdl_sig = model_sig(weights)

        cache = CacheStore(runs_root / ".cache.sqlite")
        rdb, _backend = open_runsdb(cfg, runs_root)

        # Prefer make_run_dir for a canonical layout
        out_dir = make_run_dir(cfg)
        preds_jsonl = Path(out_dir) / "predictions.jsonl"
        progress_json = Path(out_dir) / "progress.json"

        manifest = list(_iter_samples(dataset))
        total = len(manifest)

        task   = getattr(cfg.task, "value", str(cfg.task)).lower()
        domain = getattr(cfg.domain, "value", str(cfg.domain)).lower()
        bench  = str(getattr(cfg, "benchmark_name", _resolve_benchmark(cfg)))

        run_id = rdb.create_run(task=task, domain=domain, benchmark=bench,
                                config_hash=cfg_sig, model_hash=mdl_sig,
                                total_samples=total, run_dir=str(out_dir))

        bs = int(getattr(getattr(cfg, "eval", None), "batch_size", 16) or 16)
        batches = [manifest[i:i+bs] for i in range(0, total, bs)]
        rdb.create_batches(run_id, len(batches))

        # Register samples as pending; pre-mark skipped if cached
        for bidx, batch in enumerate(batches):
            for s in batch:
                key = sample_key(s["path"], mdl_sig, cfg_sig)
                rdb.upsert_sample_pending(run_id, dataset_sample_id=str(s["path"]),
                                          sample_hash=key, batch_index=bidx)
                cached = cache.get(key)
                if cached is not None:
                    rdb.mark_sample_skipped(run_id, str(s["path"]), cached)

        return {
            "runs_root": runs_root, "cfg_sig": cfg_sig, "mdl_sig": mdl_sig,
            "cache": cache, "rdb": rdb, "out_dir": out_dir,
            "preds_jsonl": preds_jsonl, "progress_json": progress_json,
            "batches": batches, "total": total, "run_id": run_id
        }

    def _process_batches(self, *, model: Any, cfg: AppConfig, run_id: int,
                         batches: List[List[Dict[str, Any]]], total: int,
                         cfg_sig: str, mdl_sig: str, cache: CacheStore, rdb: Any,
                         preds_jsonl: Path, progress_json: Path,
                         cancel_token: Any | None) -> Tuple[int, List[Dict[str, Any]]]:
        """
        Process batches with cache-skip and DB status updates.
        Writes predictions.jsonl and progress.json incrementally.
        Returns: (processed_delta, all_preds_collected)
        """
        preds_jsonl.parent.mkdir(parents=True, exist_ok=True)
        processed_delta = 0
        all_preds: List[Dict[str, Any]] = []

        for bidx, batch in enumerate(batches):
            if _is_cancelled(cancel_token):
                rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
                return processed_delta, all_preds

            rdb.mark_batch(run_id, bidx, "running")

            # Split batch -> cached vs to_run
            to_run: List[Dict[str, Any]] = []
            cached_rows: List[Dict[str, Any]] = []
            for s in batch:
                key = sample_key(s["path"], mdl_sig, cfg_sig)
                item = cache.get(key)
                if item is not None:
                    cached_rows.append(item)
                else:
                    to_run.append(s)

            chunk_out: List[Dict[str, Any]] = []

            # emit cached
            if cached_rows:
                with preds_jsonl.open("a", encoding="utf-8") as f:
                    for row in cached_rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                chunk_out.extend(cached_rows)
                all_preds.extend(cached_rows)

            # run only what’s missing
            if to_run and not _is_cancelled(cancel_token):
                y_true: List[int] = []
                y_pred: List[int] = []
                out_json: List[Dict[str, Any]] = []

                # reuse existing API to run a batch
                self._flush_batch(model, to_run, y_true, y_pred, out_json)

                # cache + DB + stream
                for s, row in zip(to_run, out_json):
                    key = sample_key(s["path"], mdl_sig, cfg_sig)
                    cache.put(key, row)
                    rdb.mark_sample_done(run_id, str(s["path"]), row)

                with preds_jsonl.open("a", encoding="utf-8") as f:
                    for row in out_json:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

                chunk_out.extend(out_json)
                all_preds.extend(out_json)
                processed_delta += len(out_json)

            # progress
            progress_json.write_text(
                json.dumps({"processed": rdb.get_run(run_id)["processed_samples"] + processed_delta,
                            "total": total}, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            rdb.mark_batch(run_id, bidx, "done")

        rdb.mark_run(run_id, status="completed", processed_delta=processed_delta)
        return processed_delta, all_preds

    # ---------------------------- existing internal ----------------------------

    @staticmethod
    def _flush_batch(model: Any, batch: List[Dict[str, Any]],
                     y_true: List[int], y_pred: List[int],
                     out_json: List[Dict[str, Any]]) -> None:
        """
        Run a batch through the model and append results to collectors.

        Model contract:
          - Preferred: predict_batch(paths) -> (preds, probs?)  # probs is optional
          - Fallback:  predict(path) -> int                     # single-file API
        """
        paths = [str(s["path"]) for s in batch]
        labels = [int(s["label"]) for s in batch]

        preds: List[int]
        probs: Optional[List[List[float]]] = None

        if hasattr(model, "predict_batch"):
            out = model.predict_batch(paths)
            if isinstance(out, tuple) and len(out) == 2:
                preds, probs = out  # type: ignore[assignment]
            else:
                preds = list(out)  # type: ignore[assignment]
        else:
            preds = [int(model.predict(p)) for p in paths]  # type: ignore[attr-defined]

        y_true.extend(labels)
        y_pred.extend([int(p) for p in preds])

        if probs is None:
            probs = [None] * len(batch)  # type: ignore[assignment]
        for s, pred, prob in zip(batch, preds, probs):
            out_json.append({
                "id": int(s.get("id", 0)),
                "path": str(s["path"]),
                "label": int(s["label"]),
                "pred": int(pred),
                "probs": (prob if prob is not None and len(prob) > 0 else None),
            })
