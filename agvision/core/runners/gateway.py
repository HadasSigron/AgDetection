# agvision/core/runners/gateway.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import time
import traceback

from agvision.ui.workers.eval_worker_merge import build_appconfig
from agvision.core.datasets.factory import build_dataset_adapter
from agvision.core.runners.registry import get_runner
from agvision.core.utils.jsonify import to_jsonable

from agvision.core.db.client import DBClient


class RunnerGateway:
    """
    Business layer (application service). Owns all DB access and orchestration.
    UI -> RunnerAPI -> RunnerGateway. Runners remain pure (compute-only).
    """

    def __init__(self, db: Optional[DBClient] = None) -> None:
        self.db = db or DBClient()

    # ---------------- High-level evaluation (one-shot) ----------------

    def evaluate_yaml(
        self,
        *,
        benchmark_yaml: str,
        auto_model: Dict[str, Any],
        model_name: Optional[str],
        overrides: Dict[str, Any],
        cancel_token: Any = None,
    ) -> Dict[str, Any]:
        job_id: Optional[str] = None
        try:
            # 1) Build config from YAML (+auto-model/+overrides)
            cfg = build_appconfig(
                benchmark_yaml=str(benchmark_yaml),
                auto_model=(auto_model or None),
                model_name=(model_name or None),
                overrides=(overrides or None),
            )

            # 2) Resolve IDs (prefer ones on cfg/overrides)
            model_uuid = getattr(getattr(cfg, "model", None), "id", None) \
                         or (overrides.get("model", {}) or {}).get("id")
            benchmark_uuid = getattr(cfg, "benchmark_id", None) \
                             or (overrides.get("benchmark", {}) or {}).get("id")

            # Best-effort model ID resolution (by weights path or by name)
            if not model_uuid:
                mpath = getattr(getattr(cfg, "model", None), "weights", None) or (auto_model or {}).get("path")
                if mpath:
                    model_uuid = self.get_model_id_by_path(str(mpath))
                if not model_uuid:
                    mname = getattr(getattr(cfg, "model", None), "name", None)
                    if mname:
                        model_uuid = self.get_model_id_by_name(str(mname))

            # 3) Dataset
            dataset = build_dataset_adapter(cfg)
            try:
                n = len(dataset)
            except Exception:
                n = -1
            if n <= 0:
                raise RuntimeError("Dataset is empty. Check dataset paths / instances file.")

            # 4) Create JOB (optional)
            if model_uuid and benchmark_uuid:
                cfg_dict = cfg.model_dump() if hasattr(cfg, "model_dump") else {}
                run_id_hint = f"{getattr(cfg,'task','?')}-{getattr(cfg,'benchmark_name','?')}-{int(time.time())}"
                job_id = self.create_job(
                    model_id=str(model_uuid),
                    benchmark_id=str(benchmark_uuid),
                    config=to_jsonable(cfg_dict),
                    run_id_hint=run_id_hint,
                )

            # 5) Run (runners are compute-only)
            runner = get_runner(cfg.task)
            raw = runner.run(dataset, cfg, cancel_token)
            metrics, artifacts = self._normalize_result(raw)

            # 6) Ensure 'duration' in metrics (for UI/DB)
            if "duration" not in metrics and isinstance(artifacts, dict) and artifacts.get("runtime_sec") is not None:
                try:
                    dur = float(artifacts["runtime_sec"])
                except Exception:
                    dur = artifacts["runtime_sec"]
                metrics = dict(metrics)
                metrics["duration"] = dur

            # 7) Persist results (optional)
            if job_id:
                try:
                    out_dir = Path("runs") / str(cfg.task) / str(cfg.benchmark_name) / str(int(time.time()))
                    out_dir.mkdir(parents=True, exist_ok=True)
                    self.create_artifact(
                        job_id,
                        name="run_dir",
                        type="folder",
                        path=str(out_dir),
                        metadata={
                            "runner_out_dir": (artifacts or {}).get("run_dir")
                                              or (artifacts or {}).get("out_dir")
                        },
                    )
                except Exception:
                    # Not fatal: artifact creation failure should not break the job
                    pass

                self.save_job_results(job_id=job_id, metrics=to_jsonable(metrics), status="completed")

            # 8) Build UI payload
            requested_metrics = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
            payload = {
                "task": str(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "Unknown"))),
                "benchmark": str(getattr(cfg, "benchmark_name", "")),
                "requested_metrics": requested_metrics,
                "metrics": metrics,
                "artifacts": artifacts or {},
                "meta": {
                    "model": self._model_label(cfg),
                    "format": str(getattr(getattr(cfg, "model", None), "format", "?")).lower(),
                    "arch": str(getattr(getattr(cfg, "model", None), "name", "") or getattr(getattr(cfg, "model", None), "arch", "?")),
                    "duration": metrics.get("duration") or (artifacts or {}).get("runtime_sec"),
                },
            }
            return payload

        except Exception:
            tb = traceback.format_exc()
            if job_id:
                try:
                    self.update_job_status(job_id, "failed", error_message=tb)
                except Exception:
                    pass
            return {"cancelled": True, "error": tb}

    # ---------------- Benchmarks ----------------

    def list_benchmarks(self, *, domain: Any = None, task: Any = None) -> List[Dict[str, Any]]:
        return self.db.list_benchmarks(domain=domain, task=task)

    def get_benchmark(self, benchmark_id: Union[str, int]) -> Optional[Dict[str, Any]]:
        return self.db.get_benchmark(benchmark_id)

    def migrate_benchmarks_dir(self, path: Union[str, Path]) -> Dict[str, Any]:
        """
        Import/Upsert all benchmark YAMLs under a directory.
        1) Try DBClient bulk/legacy methods (back-compat).
        2) Fallback: internal YAML-walk using DBClient.create_benchmark(...) with keyword args.
        """
        root = Path(path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")

        # 1) Back-compat: try several bulk import names that may exist in DBClient.
        bulk_names = [
            "migrate_benchmarks_dir",
            "migrate_benchmarks",
            "import_benchmarks_dir",
            "import_benchmarks_from_dir",
            "load_benchmarks_dir",
        ]
        for name in bulk_names:
            fn = getattr(self.db, name, None)
            if callable(fn):
                return fn(str(root))

        # 2) Fallback: internal importer (DB-agnostic but keyword-calls DBClient.create_benchmark)
        try:
            import yaml  # local import
        except Exception as e:
            raise RuntimeError(f"PyYAML is required to import benchmarks from a directory: {e}")

        events: List[Dict[str, Any]] = []
        created = updated = skipped = 0

        yaml_files = [p for p in root.rglob("*") if p.suffix.lower() in (".yml", ".yaml")]
        for yp in sorted(yaml_files):
            try:
                data = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            except Exception as e:
                events.append({"action": "skipped", "path": str(yp), "reason": f"yaml_error: {e}"})
                skipped += 1
                continue

            # Normalize core fields from YAML
            name = data.get("benchmark_name") or data.get("name") or yp.stem
            task = data.get("task") or data.get("Task") or "detection"
            domain = data.get("domain") or data.get("Domain") or "plant_disease"

            # Prepare keyword arguments exactly as DBClient.create_benchmark expects
            kwargs = {
                "name": str(name),
                "task": task,
                "domain": domain,
                "path": str(yp),
                "dataset_config": data.get("dataset"),
                "eval_config": data.get("eval"),
                "metadata": data,                   # keep full YAML for back-compat/inspection
                "dataset_kind": str(data.get("dataset", {}).get("kind", "unknown") if isinstance(data.get("dataset"), dict) else "unknown"),
                "created_by": None,                 # optional
            }

            action, bench_id = self._create_benchmark_kw(**kwargs)
            if action == "created":
                created += 1
            elif action == "updated":
                updated += 1
            else:
                skipped += 1

            events.append({"action": action, "path": str(yp), "id": bench_id})

        return {
            "created": created,
            "updated": updated,
            "skipped": skipped,
            "events": events,
            "changed": (created + updated) > 0,
        }

    # ---------------- Models ----------------

    def ensure_model_registered(
        self,
        *,
        name: str,
        format: str,
        task: str,
        domain: str,
        weights_path: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Idempotent register against your DBClient:
        - Check existence via get_model_by_path/name.
        - If exists -> return id, else create via register_model(...).
        """
        rec = None
        fn_by_path = getattr(self.db, "get_model_by_path", None)
        if callable(fn_by_path):
            try:
                rec = fn_by_path(weights_path)
            except Exception:
                rec = None

        if not rec:
            fn_by_name = getattr(self.db, "get_model_by_name", None)
            if callable(fn_by_name):
                try:
                    rec = fn_by_name(name)
                except Exception:
                    rec = None

        if rec and isinstance(rec, dict) and rec.get("id"):
            return str(rec["id"])

        creator = getattr(self.db, "register_model", None)
        if not callable(creator):
            raise AttributeError("DBClient.register_model is missing (required for model registration).")

        new_id = creator(
            name=name,
            format=format,
            task=task,
            domain=domain,
            path=weights_path,
            metadata=extra_metadata or {},
        )
        return str(new_id)

    def get_model_id_by_path(self, weights_path: str) -> Optional[str]:
        fn = getattr(self.db, "get_model_id_by_path", None)
        if callable(fn):
            try:
                return fn(weights_path)
            except Exception:
                pass

        fn2 = getattr(self.db, "get_model_by_path", None)
        if callable(fn2):
            try:
                rec = fn2(weights_path)
            except Exception:
                rec = None
            if isinstance(rec, dict):
                return rec.get("id") or rec.get("model_id")
            return str(rec) if rec else None

        return None

    def get_model_id_by_name(self, model_name: str) -> Optional[str]:
        fn = getattr(self.db, "get_model_id_by_name", None)
        if callable(fn):
            try:
                return fn(model_name)
            except Exception:
                pass

        fn2 = getattr(self.db, "get_model_by_name", None)
        if callable(fn2):
            try:
                rec = fn2(model_name)
            except Exception:
                rec = None
            if isinstance(rec, dict):
                return rec.get("id") or rec.get("model_id")
            return str(rec) if rec else None

        return None

    # ---------------- Jobs / Artifacts / Results ----------------

    def create_job(
        self,
        *,
        model_id: str,
        benchmark_id: str,
        config: Dict[str, Any],
        run_id_hint: Optional[str] = None,
    ) -> str:
        return self.db.create_job(
            model_id=model_id,
            benchmark_id=benchmark_id,
            config=config,
            run_id_hint=run_id_hint,
        )

    def save_job_results(self, *, job_id: str, metrics: Dict[str, Any], status: str) -> None:
        self.db.save_job_results(job_id=job_id, metrics=metrics, status=status)

    def update_job_status(self, job_id: str, status: str, error_message: Optional[str] = None) -> None:
        self.db.update_job_status(job_id, status, error_message=error_message)

    def create_artifact(
        self, job_id: str, *, name: str, type: str, path: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        self.db.create_artifact(job_id, name=name, type=type, path=path, metadata=metadata or {})

    def list_jobs(self, *, model_id: Optional[str] = None, benchmark_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.db.list_jobs(model_id=model_id, benchmark_id=benchmark_id)

    def list_latest_job_per_model_for_benchmark(self, benchmark_id: str) -> List[Dict[str, Any]]:
        return self.db.list_latest_job_per_model_for_benchmark(benchmark_id)

    # ---------------- Helpers ----------------

    def _create_benchmark_kw(
        self,
        *,
        name: str,
        task: Any,
        domain: Any,
        path: str,
        dataset_config: Optional[Dict[str, Any]],
        eval_config: Optional[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]],
        dataset_kind: str,
        created_by: Optional[str],
    ) -> Tuple[str, Optional[str]]:
        """
        Call DBClient.create_benchmark using keyword arguments and normalize its return.
        Returns (action, id).
        """
        creator = getattr(self.db, "create_benchmark", None)
        if not callable(creator):
            raise AttributeError("DBClient.create_benchmark is missing.")

        bench_id, action = creator(
            name=name,
            task=task,
            domain=domain,
            path=path,
            dataset_config=dataset_config,
            eval_config=eval_config,
            metadata=metadata,
            dataset_kind=dataset_kind,
            created_by=created_by,
        )
        # Normalize return order to (action, id)
        return str(action or "updated"), (str(bench_id) if bench_id else None)

    @staticmethod
    def _normalize_result(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if isinstance(result, tuple) and len(result) == 2:
            return result[0] or {}, result[1] or {}
        if isinstance(result, dict):
            return result.get("metrics", {}) or {}, result.get("artifacts", {}) or {}
        metrics = getattr(result, "metrics", {}) or {}
        artifacts = getattr(result, "artifacts", {}) or {}
        return metrics, artifacts

    @staticmethod
    def _model_label(cfg: Any) -> str:
        name = getattr(getattr(cfg, "model", None), "name", None)
        if name:
            return str(name)
        w = getattr(getattr(cfg, "model", None), "weights", None)
        try:
            return Path(str(w)).stem if w else "?"
        except Exception:
            return "?"
