from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import time
import traceback

# Business-layer helpers
from agvision.ui.workers.eval_worker_merge import build_appconfig
from agvision.core.datasets.factory import build_dataset_adapter
from agvision.core.runners.registry import get_runner
from agvision.core.utils.jsonify import to_jsonable
from agvision.core.metrics.combined import CombinedScorer


# DB client
from agvision.core.db.client import DBClient


def _enum_to_str(x: Any, default: str = "") -> str:
    """Return a plain string for Enums or values. Never returns 'ModelFormat.onnx' style."""
    if x is None:
        return default
    # Pydantic/Enum with .value (preferred)
    if hasattr(x, "value"):
        return str(getattr(x, "value")).lower()
    # Fallback: standard Enum with .name
    if hasattr(x, "name"):
        return str(getattr(x, "name")).lower()
    # Already a plain string or other primitive
    return str(x).lower()


class RunnerGateway:
    """Business layer that owns all DB access and orchestration."""

    def __init__(self, db: Optional[DBClient] = None) -> None:
        self.db = db or DBClient()
        self._combined = CombinedScorer()  # looks for configs/metrics.defaults.yaml by default

    # ---------- path utils (Windows-safe) ----------
    @staticmethod
    def _norm_path(p: str) -> str:
        """Normalize model weight path for DB lookups (stable across OS/casing)."""
        try:
            pp = Path(str(p)).expanduser().resolve()
            s = pp.as_posix()
        except Exception:
            s = str(p).replace("\\", "/")
        return s.lower()

    # ---------------- Public orchestration ----------------
    def evaluate_yaml(
        self,
        *,
        benchmark_yaml: str,
        auto_model: Dict[str, Any],
        model_name: Optional[str],
        overrides: Dict[str, Any],
        cancel_token: Any = None,
        log_callback: Optional[Any] = None,
        signals: Any | None = None,
    ) -> Dict[str, Any]:
        def _log(msg: str) -> None:
            if log_callback:
                log_callback(msg)
        
        job_id: Optional[str] = None
        try:
            _log("[RunnerGateway] Building config from YAML...")
            # 1) Build config
            cfg = build_appconfig(
                benchmark_yaml=str(benchmark_yaml),
                auto_model=(auto_model or None),
                model_name=(model_name or None),
                overrides=(overrides or None),
            )

            # 2) Resolve/ensure IDs
            model_id = getattr(getattr(cfg, "model", None), "id", None) or (overrides.get("model", {}) or {}).get("id")
            bench_id = getattr(cfg, "benchmark_id", None) or (overrides.get("benchmark", {}) or {}).get("id")

            # model id
            if not model_id:
                # try by path/name
                mpath = getattr(getattr(cfg, "model", None), "weights", None) or (auto_model or {}).get("path")
                if mpath:
                    model_id = self.get_model_id_by_path(str(mpath))
                if not model_id:
                    mname = getattr(getattr(cfg, "model", None), "name", None) or model_name
                    if mname:
                        model_id = self.get_model_id_by_name(str(mname))

            # auto-register if still missing (no silent swallow)
            if not model_id:
                fmt  = _enum_to_str(getattr(getattr(cfg, "model",  None), "format", "onnx"), "onnx")
                task = _enum_to_str(getattr(cfg, "task",   None), "detection")
                dom  = _enum_to_str(getattr(cfg, "domain", None), "fruit")
                _log(f"[RunnerGateway] Auto-registering model: name={getattr(getattr(cfg, 'model', None), 'name', '?')}, format={fmt}, task={task}")

                model_id = self.ensure_model_registered(
                    name=str(
                        getattr(getattr(cfg, "model", None), "name", "")
                        or Path(str(getattr(getattr(cfg, "model", None), "weights", ""))).stem
                        or "model"
                    ),
                    format=fmt,  # e.g., "onnx" / "registry" / "torchscript"
                    task=task,   # e.g., "detection" / "segmentation"
                    domain=dom,  # e.g., "fruit"
                    weights_path=str(
                        getattr(getattr(cfg, "model", None), "weights", "") or (auto_model or {}).get("path") or ""
                    ),
                    extra_metadata=getattr(getattr(cfg, "model", None), "extra", {}) or {},
                    arch=getattr(getattr(cfg, "model", None), "arch", None),
                )
                _log(f"[RunnerGateway] Model registered with ID: {model_id}")

            # benchmark id
            if not bench_id and benchmark_yaml:
                bench_id = self._ensure_benchmark_id(cfg=cfg, benchmark_yaml=str(benchmark_yaml))

            if model_id:
                _log(f"[RunnerGateway] Model ID: {model_id}")
            if bench_id:
                _log(f"[RunnerGateway] Benchmark ID: {bench_id}")

            # 3) Build dataset
            _log("[RunnerGateway] Building dataset adapter...")
            dataset = build_dataset_adapter(cfg)
            
            # Adapter info
            desc = getattr(dataset, "describe", lambda: {})()
            if desc:
                _log("[RunnerGateway] Resolved paths:")
                for k, v in desc.items():
                    _log(f"  {k}={v}")
            
            try:
                n = len(dataset)
            except Exception:
                n = -1
            _log(f"[RunnerGateway] Dataset size: {n} samples.")
            if n <= 0:
                raise RuntimeError("Dataset is empty. Check dataset paths / instances file.")
            
            # 3.5) Wire UI progress signals and total_samples into cfg.eval.params
            try:
                # Get eval config from AppConfig
                eval_cfg = getattr(cfg, "eval", None)

                if eval_cfg is not None:
                    # Get existing params dict (or create an empty one)
                    params = getattr(eval_cfg, "params", None)
                    if not isinstance(params, dict):
                        # Assign an empty dict once – this should pass Pydantic validation
                        params = {}
                        try:
                            eval_cfg.params = params  # type: ignore[attr-defined]
                        except Exception:
                            pass

                    # From this point we mutate the dict IN-PLACE to avoid Pydantic re-validation
                    if isinstance(params, dict):
                        # Attach UI signals so runners can emit progress events
                        if signals is not None:
                            params["signals"] = signals

                        # Expose dataset size so runners can compute progress percentage
                        # ClassifierRunner uses this as "total_samples"
                        if isinstance(n, int) and n > 0:
                            params.setdefault("total_samples", n)
            except Exception:
                # Never fail the whole run because of progress wiring
                pass


            # 4) Create job (optional)
            if model_id and bench_id:
                _log(f"[RunnerGateway] Creating job record (model_id={model_id}, benchmark_id={bench_id})...")
                cfg_dict = cfg.model_dump() if hasattr(cfg, "model_dump") else {}
                run_id_hint = f"{getattr(cfg,'task','?')}-{getattr(cfg,'benchmark_name','?')}-{int(time.time())}"
                job_id = self.create_job(
                    model_id=str(model_id),
                    benchmark_id=str(bench_id),
                    config=to_jsonable(cfg_dict),
                    run_id_hint=run_id_hint,
                )
                _log(f"[RunnerGateway] Created job record (id: {job_id})")

            # 5) Run
            task_str = _enum_to_str(getattr(cfg, "task", None), "?")
            _log(f"[RunnerGateway] Config → task={task_str}, benchmark={getattr(cfg, 'benchmark_name', '?')}")
            runner = get_runner(cfg.task)
            _log(f"[RunnerGateway] Using runner: {runner.__class__.__name__}")
            _log("[RunnerGateway] Running evaluation...")
            raw = runner.run(dataset, cfg, cancel_token)
            metrics, artifacts = self._normalize_result(raw)
            _log("[RunnerGateway] Evaluation completed.")

            # NEW: bubble up run_id / run_dir from artifacts for UI / API
            run_id: Optional[str] = None
            run_dir: Optional[str] = None
            if isinstance(artifacts, dict):
                # Prefer explicit run_id/run_dir if the runner provides them
                rid = artifacts.get("run_id") or artifacts.get("runid")
                rdir = artifacts.get("run_dir") or artifacts.get("out_dir")
                if rid is not None:
                    run_id = str(rid)
                if rdir is not None:
                    run_dir = str(rdir)

            # 6) Ensure duration
            if "duration" not in metrics and isinstance(artifacts, dict) and artifacts.get("runtime_sec") is not None:
                try:
                    dur = float(artifacts["runtime_sec"])
                except Exception:
                    dur = artifacts["runtime_sec"]
                metrics = dict(metrics)
                metrics["duration"] = dur

            # Inject combined_score (server-side semantics), computed locally as a fallback
            if "combined_score" not in metrics:
                try:
                    cs = self._combined.combined_score(metrics)
                    metrics = dict(metrics); metrics["combined_score"] = float(cs)
                except Exception:
                    pass

            # 7) Persist (optional)
            if job_id:
                _log(f"[RunnerGateway] Saving results to database (job_id: {job_id})...")
                try:
                    out_dir = Path("runs") / str(cfg.task) / str(cfg.benchmark_name) / str(int(time.time()))
                    out_dir.mkdir(parents=True, exist_ok=True)
                    # If runner didn't supply run_dir – use our out_dir as fallback
                    if run_dir is None:
                        run_dir = str(out_dir)
                    self._create_artifact_robust(
                        job_id,
                        name="run_dir",
                        type="folder",
                        path=str(out_dir),
                        metadata={
                            "runner_out_dir": (artifacts or {}).get("run_dir") or (artifacts or {}).get("out_dir")
                        },
                    )
                except Exception:
                    pass
                self._save_job_results_robust(job_id=job_id, metrics=to_jsonable(metrics), status="completed")
                _log(f"[RunnerGateway] Results saved to database (job_id: {job_id})")
            # 8) UI payload
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
            return {
                "task": str(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "Unknown"))),
                "benchmark": str(getattr(cfg, "benchmark_name", "")),
                "requested_metrics": requested,
                "metrics": metrics,
                "artifacts": artifacts or {},
                # NEW: expose run_id / run_dir for UI (RunnerScreen) and API clients
                "run_id": run_id,
                "run_dir": run_dir,
                "meta": {
                    "model": self._model_label(cfg),
                    "format": _enum_to_str(getattr(getattr(cfg, "model", None), "format", "?")),
                    "arch": (
                        getattr(getattr(cfg, "model", None), "arch", None)
                        or (getattr(getattr(cfg, "model", None), "extra", {}) or {}).get("arch")
                        or getattr(getattr(cfg, "model", None), "name", "?")
                    ),
                    "duration": metrics.get("duration") or (artifacts or {}).get("runtime_sec"),
                },
            }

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
        root = Path(path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")

        # try bulk names
        for name in [
            "migrate_benchmarks_dir",
            "migrate_benchmarks",
            "import_benchmarks_dir",
            "import_benchmarks_from_dir",
            "load_benchmarks_dir",
        ]:
            fn = getattr(self.db, name, None)
            if callable(fn):
                return fn(str(root))

        # fallback: create_benchmark per file (keyword-only)
        try:
            import yaml
        except Exception as e:
            raise RuntimeError(f"PyYAML is required: {e}")

        events: List[Dict[str, Any]] = []
        created = updated = skipped = 0
        for yp in sorted([p for p in root.rglob("*") if p.suffix.lower() in (".yml", ".yaml")]):
            try:
                data = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            except Exception as e:
                events.append({"action": "skipped", "path": str(yp), "reason": f"yaml_error: {e}"})
                skipped += 1
                continue

            name = data.get("benchmark_name") or data.get("name") or yp.stem
            task = data.get("task") or data.get("Task") or "detection"
            domain = data.get("domain") or data.get("Domain") or "plant_disease"

            action, bid = self._create_benchmark_kw(
                name=str(name),
                task=task,
                domain=domain,
                path=str(yp),
                dataset_config=data.get("dataset"),
                eval_config=data.get("eval"),
                metadata=data,
                dataset_kind=str(
                    data.get("dataset", {}).get("kind", "unknown") if isinstance(data.get("dataset"), dict) else "unknown"
                ),
                created_by=None,
            )
            if action == "created":
                created += 1
            elif action == "updated":
                updated += 1
            else:
                skipped += 1
            events.append({"action": action, "path": str(yp), "id": bid})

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
        arch: Optional[str] = None,
    ) -> str:
        """Return existing model id or register a new one. Tries multiple DBClient APIs."""
        meta = extra_metadata or {}

        # Extra safety: normalize potential Enums coming from callers
        format = _enum_to_str(format, "onnx")
        task = _enum_to_str(task, "detection")
        domain = _enum_to_str(domain, "fruit")

        pnorm = self._norm_path(weights_path) if weights_path else ""

        # 1) lookup by path (normalized + raw)
        mid = self.get_model_id_by_path(pnorm) if pnorm else None
        if not mid and weights_path:
            mid = self.get_model_id_by_path(weights_path)
        if mid:
            return str(mid)

        # 2) lookup by name
        fn = getattr(self.db, "get_model_id_by_name", None)
        if callable(fn):
            try:
                mid = fn(name)
                if mid:
                    return str(mid)
            except Exception:
                pass
        fn2 = getattr(self.db, "get_model_by_name", None)
        if callable(fn2):
            try:
                rec = fn2(name)
                if isinstance(rec, dict) and rec.get("id"):
                    return str(rec["id"])
                if rec:
                    rid = str(rec)
                    if rid:
                        return rid
            except Exception:
                pass

        arch_value = (
            arch
            or meta.get("arch")
            or meta.get("architecture")  # support old naming if exists
        )

        # 3) register via multiple possible method names & signatures
        payload = dict(
            name=name,
            format=format,
            task=task,
            domain=domain,
            path=pnorm or weights_path,
            weights_path=pnorm or weights_path,
            metadata=meta,
            arch=arch_value,
        )
        creators = [
            "ensure_model_registered",
            "ensure_model",
            "upsert_model",
            "create_model",
            "register_model",
            "add_model",
        ]
        last_err = None
        for cname in creators:
            fnc = getattr(self.db, cname, None)
            if not callable(fnc):
                continue
            try:
                # kwargs subset that the function accepts
                varnames = getattr(getattr(fnc, "__code__", None), "co_varnames", ())
                kwargs = {k: v for k, v in payload.items() if k in varnames}
                res = fnc(**kwargs) if kwargs else fnc(**payload)
                rid = self._as_id(res)
                if rid:
                    return rid
            except TypeError as e:
                last_err = e
                # try common positional orders
                for args in [
                    (name, format, task, domain, pnorm or weights_path, meta),
                    (name, pnorm or weights_path, format, task, domain, meta),
                    (name, pnorm or weights_path),
                ]:
                    try:
                        res = fnc(*args)
                        rid = self._as_id(res)
                        if rid:
                            return rid
                    except Exception as e2:
                        last_err = e2
                        continue
            except Exception as e:
                last_err = e
                continue

        raise AttributeError(
            f"Failed to register model: no compatible DBClient creator found. Last error: {last_err}"
        )

    def get_model_id_by_path(self, weights_path: str) -> Optional[str]:
        """Robust path→id resolution with normalization and fallbacks."""
        p = self._norm_path(weights_path)

        # Try id-by-path
        fn = getattr(self.db, "get_model_id_by_path", None)
        if callable(fn):
            try:
                mid = fn(p)
                if mid:
                    return str(mid)
            except Exception:
                pass

        # Try record-by-path
        fn2 = getattr(self.db, "get_model_by_path", None)
        if callable(fn2):
            try:
                rec = fn2(p)
                rid = self._as_id(rec)
                if rid:
                    return rid
            except Exception:
                pass

        # Fallback: try raw forms (DB stored original case)
        for raw in (weights_path, str(Path(weights_path))):
            fn3 = getattr(self.db, "get_model_id_by_path", None)
            if callable(fn3):
                try:
                    mid = fn3(raw)
                    if mid:
                        return str(mid)
                except Exception:
                    pass
            fn4 = getattr(self.db, "get_model_by_path", None)
            if callable(fn4):
                try:
                    rec = fn4(raw)
                    rid = self._as_id(rec)
                    if rid:
                        return rid
                except Exception:
                    pass

        return None

    def get_model_id_by_name(self, model_name: str) -> Optional[str]:
        fn = getattr(self.db, "get_model_id_by_name", None)
        if callable(fn):
            try:
                return str(fn(model_name))  # may already be str/uuid
            except Exception:
                pass
        fn2 = getattr(self.db, "get_model_by_name", None)
        if callable(fn2):
            try:
                rec = fn2(model_name)
            except Exception:
                rec = None
            rid = self._as_id(rec)
            return rid
        return None

    # ---------------- Jobs/Artifacts/Results ----------------
    def create_job(
        self, *, model_id: str, benchmark_id: str, config: Dict[str, Any], run_id_hint: Optional[str] = None
    ) -> str:
        return self.db.create_job(model_id=model_id, benchmark_id=benchmark_id, config=config, run_id_hint=run_id_hint)

    def save_job_results(self, *, job_id: str, metrics: Dict[str, Any], status: str) -> None:
        self.db.save_job_results(job_id=job_id, metrics=metrics, status=status)

    def update_job_status(self, job_id: str, status: str, error_message: Optional[str] = None) -> None:
        self.db.update_job_status(job_id, status, error_message=error_message)

    def create_artifact(
        self, job_id: str, *, name: str, type: str, path: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        self.db.create_artifact(job_id, name=name, type=type, path=path, metadata=metadata or {})


    # ----- history helpers for UI -----

    def _attach_model_meta(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Enrich job rows with model_name / model_format / model_arch from DB when possible.
        Safe no-op if DBClient doesn't expose get_model.
        """
        if not rows:
            return rows

        model_ids = {str(r.get("model_id")) for r in rows if r.get("model_id")}
        if not model_ids:
            return rows

        get_model = getattr(self.db, "get_model", None)
        if not callable(get_model):
            return rows

        models: Dict[str, Dict[str, Any]] = {}
        for mid in model_ids:
            try:
                rec = get_model(mid)
            except Exception:
                continue
            if isinstance(rec, dict) and rec.get("id"):
                models[str(rec["id"])] = rec

        import json

        for r in rows:
            mid = str(r.get("model_id")) if r.get("model_id") else None
            m = models.get(mid or "")
            if not m:
                continue

            # model name
            r.setdefault("model_name", m.get("name") or mid)

            # model format
            fmt = m.get("format") or m.get("model_format")
            if fmt:
                r.setdefault("model_format", _enum_to_str(fmt, ""))

            # architecture from metadata if available
            meta = m.get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            arch = meta.get("arch") or meta.get("architecture") or m.get("arch")
            if arch:
                r.setdefault("model_arch", arch)

        return rows


    def list_jobs(
        self, *, model_id: Optional[str] = None, benchmark_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        rows = self.db.list_jobs(model_id=model_id, benchmark_id=benchmark_id)
        rows = self._attach_model_meta(rows)
        # Ensure each row has combined_score
        for r in rows:
            m = (r.get("metrics") or {}) or {}
            if "combined_score" not in m:
                try:
                    m = dict(m); m["combined_score"] = float(self._combined.combined_score(m))
                    r["metrics"] = m
                except Exception:
                    pass
        return rows

    def list_latest_job_per_model_for_benchmark(self, benchmark_id: str) -> List[Dict[str, Any]]:
        rows = self.db.list_latest_job_per_model_for_benchmark(benchmark_id)
        rows = self._attach_model_meta(rows)
        for r in rows:
            m = (r.get("metrics") or {}) or {}
            if "combined_score" not in m:
                try:
                    m = dict(m); m["combined_score"] = float(self._combined.combined_score(m))
                    r["metrics"] = m
                except Exception:
                    pass
        return rows


    # ---------------- Internals ----------------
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
        return str(action or "updated"), (str(bench_id) if bench_id else None)

    def _ensure_benchmark_id(self, *, cfg, benchmark_yaml: str) -> Optional[str]:
        for fname in ("get_benchmark_by_path", "find_benchmark_by_path"):
            f = getattr(self.db, fname, None)
            if callable(f):
                rec = f(str(benchmark_yaml))
                rid = self._as_id(rec)
                if rid:
                    return rid
        for fname in ("get_benchmark_by_name", "find_benchmark_by_name"):
            f = getattr(self.db, fname, None)
            if callable(f):
                rec = f(getattr(cfg, "benchmark_name", None) or Path(benchmark_yaml).stem)
                rid = self._as_id(rec)
                if rid:
                    return rid
        # create from YAML
        try:
            import yaml
            data = yaml.safe_load(Path(benchmark_yaml).read_text(encoding="utf-8")) or {}
        except Exception:
            data = {}
        creator = getattr(self.db, "create_benchmark", None)
        if callable(creator):
            bid, _ = creator(
                name=str(getattr(cfg, "benchmark_name", None) or data.get("benchmark_name") or Path(benchmark_yaml).stem),
                task=(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "detection"))),
                domain=(getattr(getattr(cfg, "domain", None), "value", getattr(cfg, "domain", "plant_disease"))),
                path=str(benchmark_yaml),
                dataset_config=data.get("dataset"),
                eval_config=data.get("eval"),
                metadata=data,
                dataset_kind=str((data.get("dataset") or {}).get("kind", "unknown")),
                created_by=None,
            )
            return str(bid) if bid else None
        return None

    def _save_job_results_robust(self, *, job_id: str, metrics: Dict[str, Any], status: str = "completed") -> None:
        # primary
        try:
            fn = getattr(self.db, "save_job_results", None)
            if callable(fn):
                try:
                    fn(job_id=job_id, metrics=metrics, status=status)
                    return
                except TypeError:
                    fn(job_id, metrics, status)
                    return
        except Exception:
            pass
        # split variants
        try:
            fn = getattr(self.db, "update_job_status", None)
            if callable(fn):
                try:
                    fn(job_id, status, error_message=None)
                except TypeError:
                    fn(job_id=job_id, status=status, error_message=None)
        except Exception:
            pass
        for name in ("set_job_metrics", "update_job_metrics", "attach_metrics"):
            fn = getattr(self.db, name, None)
            if callable(fn):
                try:
                    fn(job_id, metrics)
                except TypeError:
                    fn(job_id=job_id, metrics=metrics)
                return
        # complete/finish
        for name in ("complete_job", "finish_job"):
            fn = getattr(self.db, name, None)
            if callable(fn):
                try:
                    fn(job_id=job_id, metrics=metrics, status=status)
                except TypeError:
                    try:
                        fn(job_id, metrics, status)
                    except TypeError:
                        fn(job_id, metrics)
                return

    @staticmethod
    def _normalize_result(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if isinstance(result, tuple) and len(result) == 2:
            return result[0] or {}, result[1] or {}
        if isinstance(result, dict):
            return result.get("metrics", {}) or {}, result.get("artifacts", {}) or {}
        return getattr(result, "metrics", {}) or {}, getattr(result, "artifacts", {}) or {}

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

    # ----- small helpers -----
    @staticmethod
    def _as_id(rec: Any) -> Optional[str]:
        if rec is None:
            return None
        if isinstance(rec, (str, int)):
            return str(rec)
        if isinstance(rec, dict):
            return rec.get("id") or rec.get("model_id") or rec.get("benchmark_id") or rec.get("job_id")
        return None

    def _create_artifact_robust(
        self, job_id: str, *, name: str, type: str, path: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        try:
            self.create_artifact(job_id, name=name, type=type, path=path, metadata=metadata or {})
        except TypeError:
            # positional fallback
            self.db.create_artifact(job_id, name, type, path, metadata or {})