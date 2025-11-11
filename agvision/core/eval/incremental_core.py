# from __future__ import annotations

# from pathlib import Path
# from typing import Any, Dict, Iterable, List, Callable, Optional
# import json
# import os
# import time
# import logging

# logger = logging.getLogger("agvision.incremental")

# from .hashing import (
#     sha256_file,
#     normalized_config_hash,
#     model_hash_from_file,
#     sample_key_from_hashes,
# )

# from .store import CacheStore
# from .reporter import save_summary
# from .runs import make_run_dir
# from .db_utils import open_runsdb
# from .incremental_io import PredictionsWriter

# try:
#     from agvision.core.io.s3_cache import S3Cache
# except Exception:
#     S3Cache = None


# # ------------------------- Public API -------------------------

# def run_incremental(
#     cfg: Any,
#     dataset: Any,
#     *,
#     infer_batch: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
#     sample_id_key: str = "path",
#     resolve_sample_from_id: Optional[Callable[[str], Dict[str, Any]]] = None,
#     cancel: Any = None,
#     run_id: Optional[int] = None,   # None => Start; otherwise Resume
# ) -> Dict[str, Any]:

#     # [LOG] צילום מצב ENV
#     logger.info(
#         "ENV snapshot | S3_ENDPOINT=%s S3_ENDPOINT_URL=%s S3_SECURE=%s CACHE_BUCKET=%s CACHE_PREFIX=%s "
#         "CACHE_DISTRIBUTED=%s CACHE_LOCAL_SQLITE=%s",
#         os.getenv("S3_ENDPOINT"), os.getenv("S3_ENDPOINT_URL"), os.getenv("S3_SECURE"),
#         os.getenv("CACHE_BUCKET"), os.getenv("CACHE_PREFIX"),
#         os.getenv("CACHE_DISTRIBUTED"), os.getenv("CACHE_LOCAL_SQLITE"),
#     )

#     run_dir = Path(make_run_dir(cfg))
#     runs_root = Path(getattr(getattr(cfg, "paths", None), "runs_root", "runs")).expanduser().resolve()
#     cache = CacheStore(runs_root / ".cache.sqlite")
#     rdb, backend_kind = open_runsdb(cfg, runs_root)

#     cfg_dict = _cfg_to_dict(cfg)
#     cfg_hash = normalized_config_hash(cfg_dict)
#     model_w = getattr(getattr(cfg, "model", object()), "weights", None)
#     mdl_hash = model_hash_from_file(model_w)

#     # [LOG] מידע על מודל/קונפיג
#     logger.info("Hashes | cfg_hash=%s mdl_hash=%s weights=%s", cfg_hash[:12], mdl_hash[:12], model_w)

#     s3 = _build_s3_cache_from_env()

#     logger.info(
#         "Run init | runs_root=%s backend=%s s3=%s sqlite_cache=%s run_dir=%s",
#         str(runs_root), backend_kind, bool(s3), cache.db_path, str(run_dir)
#     )

#     if run_id is None:
#         return _start_impl(
#             cfg, dataset, infer_batch, sample_id_key, cache, rdb, run_dir, cfg_hash, mdl_hash, cancel, s3
#         )
#     else:
#         return _resume_impl(
#             cfg, dataset, infer_batch, sample_id_key, resolve_sample_from_id, cache, rdb, run_id, cancel, s3,
#             cfg_hash, mdl_hash
#         )


# # ------------------------- Start implementation -------------------------

# def _start_impl(
#     cfg: Any,
#     dataset: Any,
#     infer_batch: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
#     sample_id_key: str,
#     cache: CacheStore,
#     rdb: Any,
#     run_dir: Path,
#     cfg_hash: str,
#     mdl_hash: str,
#     cancel: Any,
#     s3: Optional["S3Cache"],
# ) -> Dict[str, Any]:

#     it = dataset.iter_samples("val") if hasattr(dataset, "iter_samples") else iter(dataset)
#     manifest: List[Dict[str, Any]] = list(it)
#     total = len(manifest)

#     task   = getattr(cfg.task, "value", str(cfg.task)).lower()
#     domain = getattr(cfg.domain, "value", str(cfg.domain)).lower()
#     bench  = str(getattr(cfg, "benchmark_name", getattr(getattr(cfg, "benchmark", None), "name", "")))

#     run_id = rdb.create_run(
#         task=task, domain=domain, benchmark=bench,
#         config_hash=cfg_hash, model_hash=mdl_hash,
#         total_samples=total, run_dir=str(run_dir)
#     )
#     B = int(getattr(cfg, "batch_size", getattr(getattr(cfg, "eval", None), "batch_size", 64)) or 64)
#     batches = [manifest[i:i + B] for i in range(0, total, B)]
#     rdb.create_batches(run_id, len(batches))

#     logger.info(
#         "Run start | id=%s task=%s/%s bench=%s total=%d batch_size=%d batches=%d",
#         run_id, task, domain, bench, total, B, len(batches)
#     )

#     for bidx, batch in enumerate(batches):
#         for s in batch:
#             sid = str(s[sample_id_key])
#             content_hash = _safe_content_hash_from_sample(s, sample_id_key)
#             key = sample_key_from_hashes(content_hash, mdl_hash, cfg_hash)
#             rdb.upsert_sample_pending(run_id, dataset_sample_id=sid, sample_hash=key, batch_index=bidx)

#     writer = PredictionsWriter(Path(run_dir) / "predictions.json")
#     processed_delta = 0
#     use_sqlite = _env_true("CACHE_LOCAL_SQLITE", default=True)

#     for bidx, batch in enumerate(batches):
#         if _is_cancelled(cancel):
#             logger.warning("Run paused by cancel token | run_id=%s processed_delta=%d", run_id, processed_delta)
#             rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
#             break

#         logger.info("Batch %d/%d → running", bidx + 1, len(batches))
#         rdb.mark_batch(run_id, bidx, "running")

#         run_ids_pending = list(_iter_pending_ids_for_batch(rdb, run_id, bidx))
#         if not run_ids_pending:
#             logger.info("Batch %d → already done (no pending)", bidx + 1)
#             rdb.mark_batch(run_id, bidx, "done")
#             continue

#         sid_set = set(run_ids_pending)
#         exec_batch = [s for s in batch if str(s[sample_id_key]) in sid_set]
#         logger.info("Batch %d → pending=%d exec_batch=%d", bidx + 1, len(run_ids_pending), len(exec_batch))

#         todo: List[Dict[str, Any]] = []
#         preds_to_append: List[Dict[str, Any]] = []

#         # [LOG] מונים לבאץ׳
#         hit_s3 = 0
#         hit_sqlite = 0
#         miss = 0

#         for s in exec_batch:
#             sid = str(s[sample_id_key])
#             content_hash = _safe_content_hash_from_sample(s, sample_id_key)
#             key = sample_key_from_hashes(content_hash, mdl_hash, cfg_hash)

#             pred = None
#             src = None
#             if s3:
#                 try:
#                     if s3.exists_pred(key):
#                         pred = s3.load_pred(key)
#                         src = "S3"
#                 except Exception as e:
#                     logger.warning("S3 read error | sid=%s key=%s err=%s", sid, key[:12], e)

#             if pred is None and use_sqlite:
#                 pred = cache.get(key)
#                 if pred is not None and src is None:
#                     src = "SQLite"

#             if pred is not None:
#                 if src == "S3":
#                     hit_s3 += 1
#                 elif src == "SQLite":
#                     hit_sqlite += 1
#                 logger.info("HIT %-6s | sid=%s key=%s", src, sid, key[:12])
#                 rdb.mark_sample_done(run_id, sid, pred)
#                 preds_to_append.append(pred)
#                 processed_delta += 1
#             else:
#                 miss += 1
#                 logger.info("MISS      | sid=%s key=%s → will infer", sid, key[:12])
#                 s["_ag_key"] = key
#                 todo.append(s)

#         if todo:
#             logger.info("Infer start | batch=%d size=%d", bidx + 1, len(todo))
#             t0 = time.time()
#             preds = infer_batch(todo)
#             dt = time.time() - t0
#             logger.info("Infer done  | batch=%d dt=%.3fs", bidx + 1, dt)
#             if len(preds) != len(todo):
#                 raise RuntimeError("infer_batch must return one prediction per input sample.")
#             for s, pred in zip(todo, preds):
#                 sid = str(s[sample_id_key])
#                 key = s.get("_ag_key") or sample_key_from_hashes(
#                     _safe_content_hash_from_sample(s, sample_id_key), mdl_hash, cfg_hash
#                 )
#                 if s3:
#                     try:
#                         s3.save_pred(key, pred)
#                         logger.info("S3 put → s3://%s/%s/%s", getattr(s3, "bucket", "cache"),
#                                     getattr(s3, "prefix", "samples"), f"{key}/pred.json")
#                     except Exception as e:
#                         logger.warning("S3 write error | sid=%s key=%s err=%s", sid, key[:12], e)
#                 if use_sqlite:
#                     cache.put(key, pred)
#                 rdb.mark_sample_done(run_id, sid, pred)
#                 preds_to_append.append(pred)
#                 processed_delta += 1

#         if preds_to_append:
#             writer.append_many(preds_to_append)
#             logger.info("Predictions appended | batch=%d count=%d", bidx + 1, len(preds_to_append))

#         _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
#         rdb.mark_batch(run_id, bidx, "done")
#         logger.info(
#             "Batch %d → done | hits_s3=%d hits_sqlite=%d miss=%d appended=%d",
#             bidx + 1, hit_s3, hit_sqlite, miss, len(preds_to_append)
#         )

#     was_cancelled = _is_cancelled(cancel)
#     status = "completed" if not was_cancelled else "paused"
#     rdb.mark_run(run_id, status=status, processed_delta=processed_delta)

#     preds_path = Path(run_dir) / "predictions.json"
#     preds_all = rdb.fetch_all_metrics(run_id)
#     metrics: Dict[str, Any] = {
#         "status": "ok",
#         "mode": "start",
#         "run_id": run_id,
#         "processed": len(preds_all),
#         "total": total,
#         "predictions_json": str(preds_path),
#         "run_dir": str(run_dir),
#     }
#     save_summary(run_dir, metrics, _cfg_to_dict(cfg))
#     logger.info("Run end | id=%s status=%s processed=%d/%d", run_id, status, metrics["processed"], total)
#     return metrics


# # ------------------------- Resume implementation -------------------------

# def _resume_impl(
#     cfg: Any,
#     dataset: Any,
#     infer_batch: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
#     sample_id_key: str,
#     resolve_sample_from_id: Optional[Callable[[str], Dict[str, Any]]],
#     cache: CacheStore,
#     rdb: Any,
#     run_id: int,
#     cancel: Any,
#     s3: Optional["S3Cache"],
#     cfg_hash: str,
#     mdl_hash: str,
# ) -> Dict[str, Any]:

#     run_row = rdb.get_run(run_id)
#     if not run_row:
#         raise RuntimeError(f"Run id {run_id} not found")
#     run_dir = Path(run_row["run_dir"])
#     total = int(run_row["total_samples"])

#     if run_row["config_hash"] != cfg_hash or run_row["model_hash"] != mdl_hash:
#         raise RuntimeError("Config/model changed since the run was started; refusing to resume.")

#     writer = PredictionsWriter(Path(run_dir) / "predictions.json")
#     processed_delta = 0
#     bidx = 0
#     use_sqlite = _env_true("CACHE_LOCAL_SQLITE", default=True)

#     logger.info("Resume run | id=%s total=%d", run_id, total)

#     while True:
#         pending_ids = list(rdb.iter_pending_samples(run_id, bidx))
#         if not pending_ids:
#             next1 = list(rdb.iter_pending_samples(run_id, bidx + 1))
#             next2 = list(rdb.iter_pending_samples(run_id, bidx + 2))
#             if not next1 and not next2:
#                 break
#             bidx += 1
#             continue

#         if _is_cancelled(cancel):
#             logger.warning("Run paused by cancel token | run_id=%s processed_delta=%d", run_id, processed_delta)
#             rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
#             break

#         rdb.mark_batch(run_id, bidx, "running")
#         logger.info("Batch %d → running (resume) | pending=%d", bidx + 1, len(pending_ids))

#         todo: List[Dict[str, Any]] = []
#         preds_to_append: List[Dict[str, Any]] = []

#         # [LOG] מונים לבאץ׳
#         hit_s3 = 0
#         hit_sqlite = 0
#         miss = 0

#         for sid in pending_ids:
#             s = None
#             if resolve_sample_from_id:
#                 try:
#                     s = resolve_sample_from_id(sid)
#                 except Exception:
#                     s = None

#             content_hash = _safe_content_hash_from_sid_or_sample(sid, s, sample_id_key)
#             key = sample_key_from_hashes(content_hash, mdl_hash, cfg_hash)

#             pred = None
#             src = None
#             if s3:
#                 try:
#                     if s3.exists_pred(key):
#                         pred = s3.load_pred(key)
#                         src = "S3"
#                 except Exception as e:
#                     logger.warning("S3 read error | sid=%s key=%s err=%s", sid, key[:12], e)

#             if pred is None and use_sqlite:
#                 pred = cache.get(key)
#                 if pred is not None and src is None:
#                     src = "SQLite"

#             if pred is not None:
#                 if src == "S3":
#                     hit_s3 += 1
#                 elif src == "SQLite":
#                     hit_sqlite += 1
#                 logger.info("HIT %-6s | sid=%s key=%s", src, sid, key[:12])
#                 rdb.mark_sample_done(run_id, sid, pred)
#                 preds_to_append.append(pred)
#                 processed_delta += 1
#             else:
#                 if s is None:
#                     s = {sample_id_key: sid}
#                 s["_ag_key"] = key
#                 miss += 1
#                 logger.info("MISS      | sid=%s key=%s → will infer", sid, key[:12])
#                 todo.append(s)

#         if todo:
#             logger.info("Infer start | batch=%d size=%d (resume)", bidx + 1, len(todo))
#             t0 = time.time()
#             preds = infer_batch(todo)
#             dt = time.time() - t0
#             logger.info("Infer done  | batch=%d (resume) dt=%.3fs", bidx + 1, dt)
#             if len(preds) != len(todo):
#                 raise RuntimeError("infer_batch must return one prediction per input sample.")
#             for s, pred in zip(todo, preds):
#                 sid = str(s[sample_id_key])
#                 key = s.get("_ag_key") or sample_key_from_hashes(
#                     _safe_content_hash_from_sid_or_sample(sid, s, sample_id_key), mdl_hash, cfg_hash
#                 )
#                 if s3:
#                     try:
#                         s3.save_pred(key, pred)
#                         logger.info("S3 put → s3://%s/%s/%s", getattr(s3, "bucket", "cache"),
#                                     getattr(s3, "prefix", "samples"), f"{key}/pred.json")
#                     except Exception as e:
#                         logger.warning("S3 write error | sid=%s key=%s err=%s", sid, key[:12], e)
#                 if use_sqlite:
#                     cache.put(key, pred)
#                 rdb.mark_sample_done(run_id, sid, pred)
#                 preds_to_append.append(pred)
#                 processed_delta += 1

#         if preds_to_append:
#             writer.append_many(preds_to_append)
#             logger.info("Predictions appended | batch=%d (resume) count=%d", bidx + 1, len(preds_to_append))

#         _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
#         rdb.mark_batch(run_id, bidx, "done")
#         logger.info(
#             "Batch %d (resume) → done | hits_s3=%d hits_sqlite=%d miss=%d appended=%d",
#             bidx + 1, hit_s3, hit_sqlite, miss, len(preds_to_append)
#         )
#         bidx += 1

#     was_cancelled = _is_cancelled(cancel)
#     status = "completed" if not was_cancelled else "paused"
#     rdb.mark_run(run_id, status=status, processed_delta=processed_delta)

#     preds_path = Path(run_dir) / "predictions.json"
#     preds_all = rdb.fetch_all_metrics(run_id)
#     metrics: Dict[str, Any] = {
#         "status": "ok",
#         "mode": "resume",
#         "run_id": run_id,
#         "processed": len(preds_all),
#         "total": total,
#         "predictions_json": str(preds_path),
#         "run_dir": str(run_dir),
#     }
#     save_summary(run_dir, metrics, _cfg_to_dict(cfg))
#     logger.info("Resume end | id=%s status=%s processed=%d/%d", run_id, status, metrics["processed"], total)
#     return metrics


# # ------------------------- helpers -------------------------

# def _write_progress(run_dir: Path, processed: int, total: int) -> None:
#     (Path(run_dir) / "progress.json").write_text(
#         json.dumps({"processed": int(processed), "total": int(total)}, ensure_ascii=False, indent=2),
#         encoding="utf-8",
#     )
#     # [LOG]
#     logger.info("Progress | %d/%d (%.1f%%)", int(processed), int(total),
#                 100.0 * (float(processed) / max(1, float(total))))

# def _iter_pending_ids_for_batch(rdb: Any, run_id: int, batch_index: int) -> Iterable[str]:
#     for sid in rdb.iter_pending_samples(run_id, batch_index):
#         yield sid


# def _is_cancelled(token: Any | None) -> bool:
#     try:
#         return bool(token and token.is_set())
#     except Exception:
#         return bool(token)


# def _cfg_to_dict(cfg):
#     import json as _json
#     try:
#         return cfg.model_dump()
#     except Exception:
#         try:
#             return cfg.dict()
#         except Exception:
#             return _json.loads(_json.dumps(cfg, default=str))


# # ----- S3 / ENV / Hash helpers -----

# def _build_s3_cache_from_env():
#     if S3Cache is None:
#         logger.warning("S3Cache not available (minio not installed or import failed) → running without S3 cache")
#         return None
#     use_dist = _env_true("CACHE_DISTRIBUTED", default=True)
#     if not use_dist:
#         logger.info("Distributed cache disabled by ENV (CACHE_DISTRIBUTED=false)")
#         return None
#     try:
#         s3 = S3Cache.from_env()
#         logger.info("S3 cache enabled | bucket=%s prefix=%s", s3.bucket, s3.prefix)
#         return s3
#     except Exception as e:
#         logger.warning("Failed to init S3 cache from ENV → %s | running without S3", e)
#         return None


# def _env_true(name: str, default: bool = False) -> bool:
#     v = os.getenv(name, None)
#     if v is None:
#         return bool(default)
#     return str(v).strip().lower() in {"1", "true", "yes", "on"}


# def _safe_content_hash_from_sample(s: Dict[str, Any], sample_id_key: str) -> str:
#     p = str(s[sample_id_key])
#     return _safe_content_hash(p)


# def _safe_content_hash_from_sid_or_sample(sid: str, sample: Optional[Dict[str, Any]], sample_id_key: str) -> str:
#     path = None
#     if sample is not None:
#         try:
#             path = str(sample[sample_id_key])
#         except Exception:
#             path = None
#     if path is None:
#         path = sid
#     return _safe_content_hash(path)


# def _safe_content_hash(path_or_id: str) -> str:
#     try:
#         p = Path(path_or_id)
#         if p.exists() and p.is_file():
#             return sha256_file(p)
#     except Exception:
#         pass
#     import hashlib
#     return hashlib.sha256(str(path_or_id).encode("utf-8")).hexdigest()


from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Callable, Optional
import json
import os
import time
import logging

logger = logging.getLogger("agvision.incremental")

from .hashing import (
    sha256_file,
    normalized_config_hash,
    model_hash_from_file,
    sample_key_from_hashes,
)

from .store import CacheStore
from .reporter import save_summary
from .runs import make_run_dir
from .db_utils import open_runsdb
from .incremental_io import PredictionsWriter

try:
    # Optional S3/MinIO distributed cache
    from agvision.core.io.s3_cache import S3Cache
except Exception:
    S3Cache = None


# ------------------------- Public API -------------------------

def run_incremental(
    cfg: Any,
    dataset: Any,
    *,
    infer_batch: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    sample_id_key: str = "path",
    resolve_sample_from_id: Optional[Callable[[str], Dict[str, Any]]] = None,
    cancel: Any = None,
    run_id: Optional[int] = None,   # None => Start; otherwise Resume
) -> Dict[str, Any]:
    """Main entry point for incremental evaluation."""

    # Log environment snapshot for reproducibility/debugging
    logger.info(
        "ENV snapshot | S3_ENDPOINT=%s S3_ENDPOINT_URL=%s S3_SECURE=%s "
        "CACHE_BUCKET=%s CACHE_PREFIX=%s CACHE_DISTRIBUTED=%s CACHE_LOCAL_SQLITE=%s",
        os.getenv("S3_ENDPOINT"), os.getenv("S3_ENDPOINT_URL"), os.getenv("S3_SECURE"),
        os.getenv("CACHE_BUCKET"), os.getenv("CACHE_PREFIX"),
        os.getenv("CACHE_DISTRIBUTED"), os.getenv("CACHE_LOCAL_SQLITE"),
    )

    # Local infra
    run_dir = Path(make_run_dir(cfg))
    runs_root = Path(getattr(getattr(cfg, "paths", None), "runs_root", "runs")).expanduser().resolve()
    cache = CacheStore(runs_root / ".cache.sqlite")
    rdb, backend_kind = open_runsdb(cfg, runs_root)

    # Stable run signatures
    cfg_dict = _cfg_to_dict(cfg)
    cfg_hash = normalized_config_hash(cfg_dict)
    model_w = getattr(getattr(cfg, "model", object()), "weights", None)
    mdl_hash = model_hash_from_file(model_w)
    logger.info("Hashes | cfg_hash=%s mdl_hash=%s weights=%s", cfg_hash[:12], mdl_hash[:12], model_w)

    # Optional distributed cache (S3/MinIO)
    s3 = _build_s3_cache_from_env()
    logger.info(
        "Run init | runs_root=%s backend=%s s3=%s sqlite_cache=%s run_dir=%s",
        str(runs_root), backend_kind, bool(s3), cache.db_path, str(run_dir)
    )

    # Start or resume
    if run_id is None:
        return _start_impl(
            cfg, dataset, infer_batch, sample_id_key, cache, rdb, run_dir, cfg_hash, mdl_hash, cancel, s3
        )
    else:
        return _resume_impl(
            cfg, dataset, infer_batch, sample_id_key, resolve_sample_from_id, cache, rdb,
            run_id, cancel, s3, cfg_hash, mdl_hash
        )


# ------------------------- Start implementation -------------------------

def _start_impl(
    cfg: Any,
    dataset: Any,
    infer_batch: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    sample_id_key: str,
    cache: CacheStore,
    rdb: Any,
    run_dir: Path,
    cfg_hash: str,
    mdl_hash: str,
    cancel: Any,
    s3: Optional["S3Cache"],
) -> Dict[str, Any]:
    """Start a new incremental run (register -> cache hits -> infer misses)."""

    # Build manifest
    it = dataset.iter_samples("val") if hasattr(dataset, "iter_samples") else iter(dataset)
    manifest: List[Dict[str, Any]] = list(it)
    total = len(manifest)

    # Create run + batches
    task   = getattr(cfg.task, "value", str(cfg.task)).lower()
    domain = getattr(cfg.domain, "value", str(cfg.domain)).lower()
    bench  = str(getattr(cfg, "benchmark_name", getattr(getattr(cfg, "benchmark", None), "name", "")))

    run_id = rdb.create_run(
        task=task, domain=domain, benchmark=bench,
        config_hash=cfg_hash, model_hash=mdl_hash,
        total_samples=total, run_dir=str(run_dir)
    )
    B = int(getattr(cfg, "batch_size", getattr(getattr(cfg, "eval", None), "batch_size", 64)) or 64)
    batches = [manifest[i:i + B] for i in range(0, total, B)]
    rdb.create_batches(run_id, len(batches))

    logger.info(
        "Run start | id=%s task=%s/%s bench=%s total=%d batch_size=%d batches=%d",
        run_id, task, domain, bench, total, B, len(batches)
    )

    # Register all samples as 'pending'
    for bidx, batch in enumerate(batches):
        for s in batch:
            sid = str(s[sample_id_key])
            content_hash = _safe_content_hash_from_sample(s, sample_id_key)
            key = sample_key_from_hashes(content_hash, mdl_hash, cfg_hash)
            rdb.upsert_sample_pending(run_id, dataset_sample_id=sid, sample_hash=key, batch_index=bidx)

    writer = PredictionsWriter(Path(run_dir) / "predictions.json")
    processed_delta = 0
    use_sqlite = _env_true("CACHE_LOCAL_SQLITE", default=True)

    # Per-run counters
    totals = {"hits_s3": 0, "hits_sqlite": 0, "miss": 0, "inferred": 0}
    batch_summaries: List[Dict[str, int]] = []

    for bidx, batch in enumerate(batches):
        if _is_cancelled(cancel):
            logger.warning("Run paused by cancel token | run_id=%s processed_delta=%d", run_id, processed_delta)
            rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
            break

        rdb.mark_batch(run_id, bidx, "running")
        logger.info("Batch %d/%d → running", bidx + 1, len(batches))

        run_ids_pending = list(_iter_pending_ids_for_batch(rdb, run_id, bidx))
        if not run_ids_pending:
            logger.info("Batch %d → already done (no pending)", bidx + 1)
            rdb.mark_batch(run_id, bidx, "done")
            continue

        sid_set = set(run_ids_pending)
        exec_batch = [s for s in batch if str(s[sample_id_key]) in sid_set]
        logger.info("Batch %d → pending=%d exec_batch=%d", bidx + 1, len(run_ids_pending), len(exec_batch))

        todo: List[Dict[str, Any]] = []
        preds_to_append: List[Dict[str, Any]] = []

        # Per-batch counters
        hit_s3 = 0
        hit_sqlite = 0
        miss = 0

        for s in exec_batch:
            sid = str(s[sample_id_key])
            content_hash = _safe_content_hash_from_sample(s, sample_id_key)
            key = sample_key_from_hashes(content_hash, mdl_hash, cfg_hash)

            pred = None
            src = None

            # 1) Try local SQLite first (fast)
            if use_sqlite:
                pred = cache.get(key)
                if pred is not None:
                    src = "SQLite"

            # 2) If local miss → try S3 and mirror back to SQLite
            if pred is None and s3:
                try:
                    if s3.exists_pred(key):
                        pred = s3.load_pred(key)
                        src = "S3"
                        if use_sqlite and pred is not None:
                            cache.put(key, pred)  # write-through
                except Exception as e:
                    logger.warning("S3 read error | sid=%s key=%s err=%s", sid, key[:12], e)

            if pred is not None:
                if src == "S3":
                    hit_s3 += 1
                elif src == "SQLite":
                    hit_sqlite += 1
                logger.info("HIT %-6s | sid=%s key=%s", src, sid, key[:12])
                rdb.mark_sample_done(run_id, sid, pred)
                preds_to_append.append(pred)
                processed_delta += 1
            else:
                miss += 1
                logger.info("MISS      | sid=%s key=%s → will infer", sid, key[:12])
                s["_ag_key"] = key
                todo.append(s)

        # Infer for all misses
        if todo:
            logger.info("Infer start | batch=%d size=%d", bidx + 1, len(todo))
            t0 = time.time()
            preds = infer_batch(todo)
            dt = time.time() - t0
            logger.info("Infer done  | batch=%d dt=%.3fs", bidx + 1, dt)

            if len(preds) != len(todo):
                raise RuntimeError("infer_batch must return one prediction per input sample.")

            for s, pred in zip(todo, preds):
                sid = str(s[sample_id_key])
                key = s.get("_ag_key") or sample_key_from_hashes(
                    _safe_content_hash_from_sample(s, sample_id_key), mdl_hash, cfg_hash
                )
                # Write-through on write path: SQLite and S3
                if use_sqlite:
                    cache.put(key, pred)
                if s3:
                    try:
                        s3.save_pred(key, pred)
                        logger.info("S3 put → s3://%s/%s/%s", getattr(s3, "bucket", "cache"),
                                    getattr(s3, "prefix", "samples"), f"{key}/pred.json")
                    except Exception as e:
                        logger.warning("S3 write error | sid=%s key=%s err=%s", sid, key[:12], e)

                rdb.mark_sample_done(run_id, sid, pred)
                preds_to_append.append(pred)
                processed_delta += 1

        # Append predictions atomically
        if preds_to_append:
            writer.append_many(preds_to_append)
            logger.info("Predictions appended | batch=%d count=%d", bidx + 1, len(preds_to_append))

        # Update progress and finalize batch
        _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
        rdb.mark_batch(run_id, bidx, "done")
        logger.info(
            "Batch %d → done | hits_s3=%d hits_sqlite=%d miss=%d appended=%d",
            bidx + 1, hit_s3, hit_sqlite, miss, len(preds_to_append)
        )

        # Accumulate per-batch stats into run totals + persist a JSONL line
        totals["hits_s3"]     += hit_s3
        totals["hits_sqlite"] += hit_sqlite
        totals["miss"]        += miss
        totals["inferred"]    += len(todo)

        batch_summaries.append({
            "batch_index": bidx,
            "hits_s3": hit_s3,
            "hits_sqlite": hit_sqlite,
            "miss": miss,
            "inferred": len(todo),
        })
        (Path(run_dir) / "cache_stats.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in batch_summaries),
            encoding="utf-8"
        )

    # Finalize run
    was_cancelled = _is_cancelled(cancel)
    status = "completed" if not was_cancelled else "paused"
    rdb.mark_run(run_id, status=status, processed_delta=processed_delta)

    preds_path = Path(run_dir) / "predictions.json"
    preds_all = rdb.fetch_all_metrics(run_id)
    metrics: Dict[str, Any] = {
        "status": "ok",
        "mode": "start",
        "run_id": run_id,
        "processed": len(preds_all),
        "total": total,
        "predictions_json": str(preds_path),
        "run_dir": str(run_dir),
    }
    save_summary(run_dir, metrics, _cfg_to_dict(cfg))
    logger.info("Run end | id=%s status=%s processed=%d/%d", run_id, status, metrics["processed"], total)

    # Final cache summary (run-level) and write a compact summary file
    logger.info(
        "Cache summary (start) | hits_sqlite=%d hits_s3=%d miss=%d inferred=%d total=%d",
        totals["hits_sqlite"], totals["hits_s3"], totals["miss"], totals["inferred"], total
    )
    summary_all = {
        "mode": "start",
        "run_id": run_id,
        "total_samples": total,
        "total_hits_sqlite": totals["hits_sqlite"],
        "total_hits_s3": totals["hits_s3"],
        "total_miss": totals["miss"],
        "total_inferred": totals["inferred"],
    }
    (Path(run_dir) / "cache_stats.summary.json").write_text(
        json.dumps(summary_all, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return metrics


# ------------------------- Resume implementation -------------------------

def _resume_impl(
    cfg: Any,
    dataset: Any,
    infer_batch: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]],
    sample_id_key: str,
    resolve_sample_from_id: Optional[Callable[[str], Dict[str, Any]]],
    cache: CacheStore,
    rdb: Any,
    run_id: int,
    cancel: Any,
    s3: Optional["S3Cache"],
    cfg_hash: str,
    mdl_hash: str,
) -> Dict[str, Any]:
    """Resume an interrupted incremental run (continue pending batches/samples)."""

    run_row = rdb.get_run(run_id)
    if not run_row:
        raise RuntimeError(f"Run id {run_id} not found")
    run_dir = Path(run_row["run_dir"])
    total = int(run_row["total_samples"])

    # Guard against resuming with different config/model
    if run_row["config_hash"] != cfg_hash or run_row["model_hash"] != mdl_hash:
        raise RuntimeError("Config/model changed since the run was started; refusing to resume.")

    writer = PredictionsWriter(Path(run_dir) / "predictions.json")
    processed_delta = 0
    use_sqlite = _env_true("CACHE_LOCAL_SQLITE", default=True)

    logger.info("Resume run | id=%s total=%d", run_id, total)

    # Per-run counters
    totals = {"hits_s3": 0, "hits_sqlite": 0, "miss": 0, "inferred": 0}
    batch_summaries: List[Dict[str, int]] = []

    bidx = 0
    while True:
        pending_ids = list(rdb.iter_pending_samples(run_id, bidx))
        if not pending_ids:
            # Peek ahead to decide if we are done
            next1 = list(rdb.iter_pending_samples(run_id, bidx + 1))
            next2 = list(rdb.iter_pending_samples(run_id, bidx + 2))
            if not next1 and not next2:
                break
            bidx += 1
            continue

        if _is_cancelled(cancel):
            logger.warning("Run paused by cancel token | run_id=%s processed_delta=%d", run_id, processed_delta)
            rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
            break

        rdb.mark_batch(run_id, bidx, "running")
        logger.info("Batch %d → running (resume) | pending=%d", bidx + 1, len(pending_ids))

        todo: List[Dict[str, Any]] = []
        preds_to_append: List[Dict[str, Any]] = []

        # Per-batch counters
        hit_s3 = 0
        hit_sqlite = 0
        miss = 0

        for sid in pending_ids:
            # Reconstruct a minimal sample dict if needed
            s = None
            if resolve_sample_from_id:
                try:
                    s = resolve_sample_from_id(sid)
                except Exception:
                    s = None
            if s is None:
                s = {sample_id_key: sid}

            content_hash = _safe_content_hash_from_sid_or_sample(sid, s, sample_id_key)
            key = sample_key_from_hashes(content_hash, mdl_hash, cfg_hash)

            pred = None
            src = None

            # 1) SQLite first
            if use_sqlite:
                pred = cache.get(key)
                if pred is not None:
                    src = "SQLite"

            # 2) Then S3 (and mirror back to SQLite)
            if pred is None and s3:
                try:
                    if s3.exists_pred(key):
                        pred = s3.load_pred(key)
                        src = "S3"
                        if use_sqlite and pred is not None:
                            cache.put(key, pred)
                except Exception as e:
                    logger.warning("S3 read error | sid=%s key=%s err=%s", sid, key[:12], e)

            if pred is not None:
                if src == "S3":
                    hit_s3 += 1
                elif src == "SQLite":
                    hit_sqlite += 1
                logger.info("HIT %-6s | sid=%s key=%s", src, sid, key[:12])
                rdb.mark_sample_done(run_id, sid, pred)
                preds_to_append.append(pred)
                processed_delta += 1
            else:
                miss += 1
                logger.info("MISS      | sid=%s key=%s → will infer", sid, key[:12])
                s["_ag_key"] = key
                todo.append(s)

        # Infer for all misses
        if todo:
            logger.info("Infer start | batch=%d size=%d (resume)", bidx + 1, len(todo))
            t0 = time.time()
            preds = infer_batch(todo)
            dt = time.time() - t0
            logger.info("Infer done  | batch=%d (resume) dt=%.3fs", bidx + 1, dt)

            if len(preds) != len(todo):
                raise RuntimeError("infer_batch must return one prediction per input sample.")

            for s, pred in zip(todo, preds):
                sid = str(s[sample_id_key])
                key = s.get("_ag_key") or sample_key_from_hashes(
                    _safe_content_hash_from_sid_or_sample(sid, s, sample_id_key), mdl_hash, cfg_hash
                )
                # Write-through on write path
                if use_sqlite:
                    cache.put(key, pred)
                if s3:
                    try:
                        s3.save_pred(key, pred)
                        logger.info("S3 put → s3://%s/%s/%s", getattr(s3, "bucket", "cache"),
                                    getattr(s3, "prefix", "samples"), f"{key}/pred.json")
                    except Exception as e:
                        logger.warning("S3 write error | sid=%s key=%s err=%s", sid, key[:12], e)

                rdb.mark_sample_done(run_id, sid, pred)
                preds_to_append.append(pred)
                processed_delta += 1

        # Append predictions and finalize batch
        if preds_to_append:
            writer.append_many(preds_to_append)
            logger.info("Predictions appended | batch=%d (resume) count=%d", bidx + 1, len(preds_to_append))

        _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
        rdb.mark_batch(run_id, bidx, "done")
        logger.info(
            "Batch %d (resume) → done | hits_s3=%d hits_sqlite=%d miss=%d appended=%d",
            bidx + 1, hit_s3, hit_sqlite, miss, len(preds_to_append)
        )

        # Accumulate per-batch stats + persist to JSONL
        totals["hits_s3"]     += hit_s3
        totals["hits_sqlite"] += hit_sqlite
        totals["miss"]        += miss
        totals["inferred"]    += len(todo)

        batch_summaries.append({
            "batch_index": bidx,
            "hits_s3": hit_s3,
            "hits_sqlite": hit_sqlite,
            "miss": miss,
            "inferred": len(todo),
        })
        (Path(run_dir) / "cache_stats.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in batch_summaries),
            encoding="utf-8"
        )

        bidx += 1

    # Finalize run
    was_cancelled = _is_cancelled(cancel)
    status = "completed" if not was_cancelled else "paused"
    rdb.mark_run(run_id, status=status, processed_delta=processed_delta)

    preds_path = Path(run_dir) / "predictions.json"
    preds_all = rdb.fetch_all_metrics(run_id)
    metrics: Dict[str, Any] = {
        "status": "ok",
        "mode": "resume",
        "run_id": run_id,
        "processed": len(preds_all),
        "total": total,
        "predictions_json": str(preds_path),
        "run_dir": str(run_dir),
    }
    save_summary(run_dir, metrics, _cfg_to_dict(cfg))
    logger.info("Resume end | id=%s status=%s processed=%d/%d", run_id, status, metrics["processed"], total)

    # Final cache summary (run-level) + summary file
    logger.info(
        "Cache summary (resume) | hits_sqlite=%d hits_s3=%d miss=%d inferred=%d total=%d",
        totals["hits_sqlite"], totals["hits_s3"], totals["miss"], totals["inferred"], total
    )
    summary_all = {
        "mode": "resume",
        "run_id": run_id,
        "total_samples": total,
        "total_hits_sqlite": totals["hits_sqlite"],
        "total_hits_s3": totals["hits_s3"],
        "total_miss": totals["miss"],
        "total_inferred": totals["inferred"],
    }
    (Path(run_dir) / "cache_stats.summary.json").write_text(
        json.dumps(summary_all, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return metrics


# ------------------------- helpers -------------------------

def _write_progress(run_dir: Path, processed: int, total: int) -> None:
    """Persist coarse-grained progress JSON for UI polling and quick inspection."""
    (Path(run_dir) / "progress.json").write_text(
        json.dumps({"processed": int(processed), "total": int(total)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _iter_pending_ids_for_batch(rdb: Any, run_id: int, batch_index: int) -> Iterable[str]:
    """Yield sample IDs still pending in the given batch."""
    for sid in rdb.iter_pending_samples(run_id, batch_index):
        yield sid


def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check. Supports tokens with .is_set() or truthy flags."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _cfg_to_dict(cfg):
    """Convert cfg-like object to a JSON-serializable dict (pydantic/dataclass fallback)."""
    import json as _json
    try:
        return cfg.model_dump()
    except Exception:
        try:
            return cfg.dict()
        except Exception:
            return _json.loads(_json.dumps(cfg, default=str))


# ------------------------- S3 / ENV / Hash helpers -------------------------

def _build_s3_cache_from_env():
    """Create S3Cache from environment variables if distributed cache is enabled."""
    if S3Cache is None:
        logger.warning("S3Cache not available (minio not installed or import failed) → running without S3 cache")
        return None
    if not _env_true("CACHE_DISTRIBUTED", default=True):
        logger.info("Distributed cache disabled by env (CACHE_DISTRIBUTED=false)")
        return None
    try:
        s3 = S3Cache.from_env()
        logger.info("S3 cache enabled | bucket=%s prefix=%s", s3.bucket, s3.prefix)
        return s3
    except Exception as e:
        logger.warning("Failed to init S3 cache from ENV → %s | running without S3", e)
        return None


def _env_true(name: str, default: bool = False) -> bool:
    """Parse an env var as boolean (1/true/yes/on)."""
    v = os.getenv(name, None)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _safe_content_hash_from_sample(s: Dict[str, Any], sample_id_key: str) -> str:
    """Return strong content hash (sha256 of file contents if file exists, else hash of ID string)."""
    p = str(s[sample_id_key])
    return _safe_content_hash(p)


def _safe_content_hash_from_sid_or_sample(sid: str, sample: Optional[Dict[str, Any]], sample_id_key: str) -> str:
    """Return hash from either sample dict or sid fallback."""
    path = None
    if sample is not None:
        try:
            path = str(sample[sample_id_key])
        except Exception:
            path = None
    if path is None:
        path = sid
    return _safe_content_hash(path)


def _safe_content_hash(path_or_id: str) -> str:
    """If a local file exists, hash its bytes; otherwise hash the identifier string."""
    try:
        p = Path(path_or_id)
        if p.exists() and p.is_file():
            return sha256_file(p)
    except Exception:
        pass
    import hashlib
    return hashlib.sha256(str(path_or_id).encode("utf-8")).hexdigest()
