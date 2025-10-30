# from __future__ import annotations

# from pathlib import Path
# from typing import Any, Dict, Iterable, List, Callable, Optional
# import json
# import time

# from .hashing import sample_key, dict_sig, model_sig
# from .store import CacheStore
# from .reporter import save_summary
# from .runs import make_run_dir
# from .db_utils import open_runsdb
# from .incremental_io import PredictionsWriter  # atomic appends to predictions.json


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
#     """
#     Start or resume an incremental evaluation run managed by a DB and a cache,
#     with atomic appending to predictions.json.

#     Parameters
#     ----------
#     cfg : Any
#         Application config (pydantic/dataclass-like).
#     dataset : Any
#         Dataset adapter. Expected to implement `iter_samples(split)` or be iterable.
#         Samples must provide at least { sample_id_key, 'path', 'label', ... } as needed by infer_batch.
#     infer_batch : Callable
#         Function that receives a list of samples and returns one prediction record
#         per sample (same length), ready to be appended to predictions.json.
#     sample_id_key : str, default "path"
#         Field name used as the stable identifier for samples in the DB state.
#     resolve_sample_from_id : Optional[Callable], default None
#         Optional resolver to reconstruct a sample dict from its ID (used in resume
#         if the dataset is not directly available).
#     cancel : Any, default None
#         Optional cancellation token with `.is_set()` (truthy also accepted).
#     run_id : Optional[int], default None
#         If None → start a new run. If int → resume an existing run.

#     Returns
#     -------
#     Dict[str, Any]
#         Summary with fields such as:
#         {
#           "status": "ok",
#           "mode": "start" | "resume",
#           "run_id": <int>,
#           "processed": <int>,
#           "total": <int>,
#           "predictions_json": <str path>,
#           "run_dir": <str path>
#         }

#     Notes
#     -----
#     • DB keeps per-sample state (pending/done/skipped) and per-batch progress.
#     • Cache (keyed by model+config+sample) enables skip/append without recompute.
#     • predictions.json is written atomically on each batch to be crash-safe.
#     """
#     # 1) Paths and infra
#     run_dir = make_run_dir(cfg)
#     runs_root = Path(getattr(getattr(cfg, "paths", None), "runs_root", "runs")).expanduser().resolve()
#     cache = CacheStore(runs_root / ".cache.sqlite")
#     rdb, _backend_kind = open_runsdb(cfg, runs_root)

#     cfg_dict = _cfg_to_dict(cfg)
#     cfg_hash = dict_sig(cfg_dict)
#     model_w = getattr(cfg.model, "weights", None)
#     mdl_hash = model_sig(model_w)

#     # 2) Start or Resume
#     if run_id is None:
#         return _start_impl(
#             cfg, dataset, infer_batch, sample_id_key, cache, rdb, run_dir, cfg_hash, mdl_hash, cancel
#         )
#     else:
#         return _resume_impl(
#             cfg, dataset, infer_batch, sample_id_key, resolve_sample_from_id, cache, rdb, run_id, cancel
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
# ) -> Dict[str, Any]:
#     """
#     Start a new run:
#       1) Build manifest and batches.
#       2) Create run and register all samples as 'pending'.
#       3) For each batch, skip cached samples, run inference on TODOs,
#          mark state in DB, append predictions atomically.
#     """
#     # 1) Build manifest
#     it = dataset.iter_samples("val") if hasattr(dataset, "iter_samples") else iter(dataset)
#     manifest: List[Dict[str, Any]] = list(it)
#     total = len(manifest)

#     # 2) Create run + batching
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

#     # 3) Register samples (pending) + mark skipped if cached exists
#     for bidx, batch in enumerate(batches):
#         for s in batch:
#             sid = str(s[sample_id_key])
#             key = sample_key(s[sample_id_key], mdl_hash, cfg_hash)
#             rdb.upsert_sample_pending(run_id, dataset_sample_id=sid, sample_hash=key, batch_index=bidx)
#             cached = cache.get(key)
#             if cached is not None:
#                 rdb.mark_sample_skipped(run_id, sid, cached)

#     # 4) Run batches with atomic appends
#     writer = PredictionsWriter(Path(run_dir) / "predictions.json")
#     processed_delta = 0

#     for bidx, batch in enumerate(batches):
#         if _is_cancelled(cancel):
#             rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
#             break

#         rdb.mark_batch(run_id, bidx, "running")

#         # Which samples are still pending in this batch?
#         run_ids_pending = list(_iter_pending_ids_for_batch(rdb, run_id, bidx))
#         if not run_ids_pending:
#             rdb.mark_batch(run_id, bidx, "done")
#             continue

#         sid_set = set(run_ids_pending)
#         exec_batch = [s for s in batch if str(s[sample_id_key]) in sid_set]

#         # Split to cache hits and TODOs
#         todo: List[Dict[str, Any]] = []
#         preds_to_append: List[Dict[str, Any]] = []

#         for s in exec_batch:
#             sid = str(s[sample_id_key])
#             key = sample_key(s[sample_id_key], mdl_hash, cfg_hash)
#             cached = cache.get(key)
#             if cached is not None:
#                 rdb.mark_sample_skipped(run_id, sid, cached)
#                 preds_to_append.append(cached)
#             else:
#                 todo.append(s)

#         if todo:
#             preds = infer_batch(todo)
#             if len(preds) != len(todo):
#                 raise RuntimeError("infer_batch must return one prediction per input sample.")
#             for s, pred in zip(todo, preds):
#                 sid = str(s[sample_id_key])
#                 key = sample_key(s[sample_id_key], mdl_hash, cfg_hash)
#                 cache.put(key, pred)
#                 rdb.mark_sample_done(run_id, sid, pred)
#                 preds_to_append.append(pred)
#                 processed_delta += 1

#         writer.append_many(preds_to_append)
#         _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
#         rdb.mark_batch(run_id, bidx, "done")

#     # 5) Finalize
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
# ) -> Dict[str, Any]:
#     """
#     Resume an existing run:
#       • Fetch pending IDs for each batch from the DB.
#       • Prefer cached predictions when available.
#       • Re-run inference only for remaining TODOs.
#       • Append predictions atomically and update DB state.
#     """
#     run_row = rdb.get_run(run_id)
#     if not run_row:
#         raise RuntimeError(f"Run id {run_id} not found")
#     run_dir = Path(run_row["run_dir"])
#     total = int(run_row["total_samples"])

#     # Config/model guard: refuse to resume if hashes differ from the original run.
#     cfg_hash = dict_sig(_cfg_to_dict(cfg))
#     mdl_hash = model_sig(getattr(cfg.model, "weights", None))
#     if run_row["config_hash"] != cfg_hash or run_row["model_hash"] != mdl_hash:
#         raise RuntimeError("Config/model changed since the run was started; refusing to resume.")

#     writer = PredictionsWriter(Path(run_dir) / "predictions.json")

#     processed_delta = 0
#     bidx = 0
#     while True:
#         pending_ids = list(rdb.iter_pending_samples(run_id, bidx))
#         if not pending_ids:
#             # Look ahead to decide if we are done
#             next1 = list(rdb.iter_pending_samples(run_id, bidx + 1))
#             next2 = list(rdb.iter_pending_samples(run_id, bidx + 2))
#             if not next1 and not next2:
#                 break
#             bidx += 1
#             continue

#         if _is_cancelled(cancel):
#             rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
#             break

#         rdb.mark_batch(run_id, bidx, "running")

#         todo: List[Dict[str, Any]] = []
#         preds_to_append: List[Dict[str, Any]] = []

#         for sid in pending_ids:
#             key = sample_key(sid, mdl_hash, cfg_hash)
#             cached = cache.get(key)
#             if cached is not None:
#                 rdb.mark_sample_skipped(run_id, sid, cached)
#                 preds_to_append.append(cached)
#                 continue

#             if resolve_sample_from_id:
#                 s = resolve_sample_from_id(sid)
#             else:
#                 # Minimal sample; infer_batch must handle {'path': sid} or by sample_id_key.
#                 s = {sample_id_key: sid}
#             todo.append(s)

#         if todo:
#             preds = infer_batch(todo)
#             if len(preds) != len(todo):
#                 raise RuntimeError("infer_batch must return one prediction per input sample.")
#             for s, pred in zip(todo, preds):
#                 sid = str(s[sample_id_key])
#                 key = sample_key(sid, mdl_hash, cfg_hash)
#                 cache.put(key, pred)
#                 rdb.mark_sample_done(run_id, sid, pred)
#                 preds_to_append.append(pred)
#                 processed_delta += 1

#         writer.append_many(preds_to_append)
#         _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
#         rdb.mark_batch(run_id, bidx, "done")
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
#     return metrics


# # ------------------------- helpers -------------------------

# def _write_progress(run_dir: Path, processed: int, total: int) -> None:
#     """
#     Persist coarse-grained progress to support UI polling and quick inspection.
#     """
#     (Path(run_dir) / "progress.json").write_text(
#         json.dumps({"processed": int(processed), "total": int(total)}, ensure_ascii=False, indent=2),
#         encoding="utf-8",
#     )


# def _iter_pending_ids_for_batch(rdb: Any, run_id: int, batch_index: int) -> Iterable[str]:
#     """
#     Yield dataset-level identifiers (strings) for samples still pending in a batch.
#     """
#     for sid in rdb.iter_pending_samples(run_id, batch_index):
#         yield sid


# def _is_cancelled(token: Any | None) -> bool:
#     """
#     Best-effort cancellation check. Supports tokens with .is_set() or truthy flags.
#     """
#     try:
#         return bool(token and token.is_set())
#     except Exception:
#         return bool(token)


# def _cfg_to_dict(cfg):
#     """
#     Convert cfg to a JSON-serializable dict (pydantic/dataclass fallback).
#     """
#     import json as _json
#     try:
#         return cfg.model_dump()
#     except Exception:
#         try:
#             return cfg.dict()
#         except Exception:
#             return _json.loads(_json.dumps(cfg, default=str))


# core/eval/incremental.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Callable, Optional
import json
import time

from .hashing import sample_key, dict_sig, model_sig
from .store import CacheStore
from .reporter import save_summary
from .runs import make_run_dir
from .db_utils import open_runsdb
from .incremental_io import PredictionsWriter  # atomic appends to predictions.json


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
    """
    Start or resume an incremental evaluation run managed by a DB and a cache,
    with atomic appending to predictions.json.

    Parameters
    ----------
    cfg : Any
        Application config (pydantic/dataclass-like).
    dataset : Any
        Dataset adapter. Expected to implement `iter_samples(split)` or be iterable.
        Samples must provide at least { sample_id_key, 'path', 'label', ... } as needed by infer_batch.
    infer_batch : Callable
        Function that receives a list of samples and returns one prediction record
        per sample (same length), ready to be appended to predictions.json.
    sample_id_key : str, default "path"
        Field name used as the stable identifier for samples in the DB state.
    resolve_sample_from_id : Optional[Callable], default None
        Optional resolver to reconstruct a sample dict from its ID (used in resume
        if the dataset is not directly available).
    cancel : Any, default None
        Optional cancellation token with `.is_set()` (truthy also accepted).
    run_id : Optional[int], default None
        If None → start a new run. If int → resume an existing run.

    Returns
    -------
    Dict[str, Any]
        Summary with fields such as:
        {
          "status": "ok",
          "mode": "start" | "resume",
          "run_id": <int>,
          "processed": <int>,
          "total": <int>,
          "predictions_json": <str path>,
          "run_dir": <str path>
        }

    Notes
    -----
    • DB keeps per-sample state (pending/done/skipped) and per-batch progress.
    • Cache (keyed by model+config+sample) enables skip/append without recompute.
    • predictions.json is written atomically on each batch to be crash-safe.
    """
    # 1) Paths and infra
    run_dir = Path(make_run_dir(cfg))
    runs_root = Path(getattr(getattr(cfg, "paths", None), "runs_root", "runs")).expanduser().resolve()
    cache = CacheStore(runs_root / ".cache.sqlite")
    rdb, _backend_kind = open_runsdb(cfg, runs_root)

    cfg_dict = _cfg_to_dict(cfg)
    cfg_hash = dict_sig(cfg_dict)
    model_w = getattr(cfg.model, "weights", None)
    mdl_hash = model_sig(model_w)

    # 2) Start or Resume
    if run_id is None:
        return _start_impl(
            cfg, dataset, infer_batch, sample_id_key, cache, rdb, run_dir, cfg_hash, mdl_hash, cancel
        )
    else:
        return _resume_impl(
            cfg, dataset, infer_batch, sample_id_key, resolve_sample_from_id, cache, rdb, run_id, cancel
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
) -> Dict[str, Any]:
    """
    Start a new run:
      1) Build manifest and batches.
      2) Create run and register all samples as 'pending'.
      3) For each batch, skip cached samples by writing them to predictions.json
         and marking them 'done' (not 'skipped'); run inference for the rest;
         update DB and append atomically.
    """
    # 1) Build manifest
    it = dataset.iter_samples("val") if hasattr(dataset, "iter_samples") else iter(dataset)
    manifest: List[Dict[str, Any]] = list(it)
    total = len(manifest)

    # 2) Create run + batching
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

    # 3) Register samples as pending (no cache check here)
    for bidx, batch in enumerate(batches):
        for s in batch:
            sid = str(s[sample_id_key])
            key = sample_key(s[sample_id_key], mdl_hash, cfg_hash)
            rdb.upsert_sample_pending(run_id, dataset_sample_id=sid, sample_hash=key, batch_index=bidx)

    # 4) Run batches with atomic appends
    writer = PredictionsWriter(Path(run_dir) / "predictions.json")
    processed_delta = 0

    for bidx, batch in enumerate(batches):
        if _is_cancelled(cancel):
            rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
            break

        rdb.mark_batch(run_id, bidx, "running")

        # Which samples are still pending in this batch?
        run_ids_pending = list(_iter_pending_ids_for_batch(rdb, run_id, bidx))
        if not run_ids_pending:
            rdb.mark_batch(run_id, bidx, "done")
            continue

        sid_set = set(run_ids_pending)
        exec_batch = [s for s in batch if str(s[sample_id_key]) in sid_set]

        # Split to cache hits and TODOs
        todo: List[Dict[str, Any]] = []
        preds_to_append: List[Dict[str, Any]] = []

        for s in exec_batch:
            sid = str(s[sample_id_key])
            key = sample_key(s[sample_id_key], mdl_hash, cfg_hash)
            cached = cache.get(key)
            if cached is not None:
                # Count cached sample as processed, mark done, and append its record
                rdb.mark_sample_done(run_id, sid, cached)
                preds_to_append.append(cached)
                processed_delta += 1
            else:
                todo.append(s)

        if todo:
            preds = infer_batch(todo)
            if len(preds) != len(todo):
                raise RuntimeError("infer_batch must return one prediction per input sample.")
            for s, pred in zip(todo, preds):
                sid = str(s[sample_id_key])
                key = sample_key(s[sample_id_key], mdl_hash, cfg_hash)
                cache.put(key, pred)
                rdb.mark_sample_done(run_id, sid, pred)
                preds_to_append.append(pred)
                processed_delta += 1

        writer.append_many(preds_to_append)
        _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
        rdb.mark_batch(run_id, bidx, "done")

    # 5) Finalize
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
) -> Dict[str, Any]:
    """
    Resume an existing run:
      • Fetch pending IDs for each batch from the DB.
      • Prefer cached predictions when available (mark 'done' and append).
      • Re-run inference only for remaining TODOs.
      • Append predictions atomically and update DB state.
    """
    run_row = rdb.get_run(run_id)
    if not run_row:
        raise RuntimeError(f"Run id {run_id} not found")
    run_dir = Path(run_row["run_dir"])
    total = int(run_row["total_samples"])

    # Config/model guard: refuse to resume if hashes differ from the original run.
    cfg_hash = dict_sig(_cfg_to_dict(cfg))
    mdl_hash = model_sig(getattr(cfg.model, "weights", None))
    if run_row["config_hash"] != cfg_hash or run_row["model_hash"] != mdl_hash:
        raise RuntimeError("Config/model changed since the run was started; refusing to resume.")

    writer = PredictionsWriter(Path(run_dir) / "predictions.json")

    processed_delta = 0
    bidx = 0
    while True:
        pending_ids = list(rdb.iter_pending_samples(run_id, bidx))
        if not pending_ids:
            # Look ahead to decide if we are done
            next1 = list(rdb.iter_pending_samples(run_id, bidx + 1))
            next2 = list(rdb.iter_pending_samples(run_id, bidx + 2))
            if not next1 and not next2:
                break
            bidx += 1
            continue

        if _is_cancelled(cancel):
            rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
            break

        rdb.mark_batch(run_id, bidx, "running")

        todo: List[Dict[str, Any]] = []
        preds_to_append: List[Dict[str, Any]] = []

        for sid in pending_ids:
            key = sample_key(sid, mdl_hash, cfg_hash)
            cached = cache.get(key)
            if cached is not None:
                # Count cached sample as processed, mark done, and append its record
                rdb.mark_sample_done(run_id, sid, cached)
                preds_to_append.append(cached)
                processed_delta += 1
                continue

            if resolve_sample_from_id:
                s = resolve_sample_from_id(sid)
            else:
                # Minimal sample; infer_batch must handle {'path': sid} or by sample_id_key.
                s = {sample_id_key: sid}
            todo.append(s)

        if todo:
            preds = infer_batch(todo)
            if len(preds) != len(todo):
                raise RuntimeError("infer_batch must return one prediction per input sample.")
            for s, pred in zip(todo, preds):
                sid = str(s[sample_id_key])
                key = sample_key(sid, mdl_hash, cfg_hash)
                cache.put(key, pred)
                rdb.mark_sample_done(run_id, sid, pred)
                preds_to_append.append(pred)
                processed_delta += 1

        writer.append_many(preds_to_append)
        _write_progress(run_dir, rdb.get_run(run_id)["processed_samples"] + processed_delta, total)
        rdb.mark_batch(run_id, bidx, "done")
        bidx += 1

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
    return metrics


# ------------------------- helpers -------------------------

def _write_progress(run_dir: Path, processed: int, total: int) -> None:
    """
    Persist coarse-grained progress to support UI polling and quick inspection.
    """
    (Path(run_dir) / "progress.json").write_text(
        json.dumps({"processed": int(processed), "total": int(total)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _iter_pending_ids_for_batch(rdb: Any, run_id: int, batch_index: int) -> Iterable[str]:
    """
    Yield dataset-level identifiers (strings) for samples still pending in a batch.
    """
    for sid in rdb.iter_pending_samples(run_id, batch_index):
        yield sid


def _is_cancelled(token: Any | None) -> bool:
    """
    Best-effort cancellation check. Supports tokens with .is_set() or truthy flags.
    """
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _cfg_to_dict(cfg):
    """
    Convert cfg to a JSON-serializable dict (pydantic/dataclass fallback).
    """
    import json as _json
    try:
        return cfg.model_dump()
    except Exception:
        try:
            return cfg.dict()
        except Exception:
            return _json.loads(_json.dumps(cfg, default=str))
