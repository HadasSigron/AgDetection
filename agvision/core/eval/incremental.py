"""Incremental evaluation with batching + Postgres runs status + SQLite cache (start + resume)."""
from __future__ import annotations
from pathlib import Path
import json
from typing import Any, Dict, Iterable

from .hashing import sample_key, dict_sig, model_sig
from .store import CacheStore                # SQLite cache (local)
from .store_postgres import PostgresRunsDB   # RunsDB in Postgres
from .reporter import save_summary
from .runs import make_run_dir


# ---------- Public API ----------

def evaluate_incremental(cfg, dataset, runner, cancel=None) -> Dict[str, Any]:
    """
    Backward-compatible entry point: starts a NEW run.
    To resume an existing paused run use: resume_incremental_run(cfg, dataset, runner, run_id).
    """
    return start_incremental_run(cfg, dataset, runner, cancel=cancel)


def resume_incremental_run(cfg, dataset, runner, run_id: int, cancel=None) -> Dict[str, Any]:
    """Resume a PAUSED run (process only samples with status='pending')."""
    return _resume_impl(cfg, dataset, runner, run_id, cancel=cancel)


# ---------- Start NEW run ----------

def start_incremental_run(cfg, dataset, runner, cancel=None) -> Dict[str, Any]:
    """
    Start a NEW run:
      - Incremental caching (SQLite CacheStore under runs_root/.cache.sqlite)
      - Batch processing (cfg.batch_size, default 64)
      - Runs status in Postgres (runs/run_batches/run_samples)
    """
    # 1) Prepare run directory and signatures
    run_dir = make_run_dir(cfg)
    cfg_sig = dict_sig(_cfg_to_dict(cfg))
    model_w = getattr(cfg.model, "weights", None)
    model_sig_ = model_sig(model_w)

    # 2) Open stores
    runs_root = Path(cfg.paths.runs_root).expanduser().resolve()
    cache = CacheStore(runs_root / ".cache.sqlite")
    dsn = getattr(getattr(cfg, "storage", object()), "runs_postgres_dsn", None)
    if not dsn:
        raise RuntimeError("Missing cfg.storage.runs_postgres_dsn for Postgres RunsDB")
    rdb = PostgresRunsDB(dsn=dsn)

    # 3) Build manifest (val split)
    manifest = list(dataset.iter_samples("val"))   # each: {"path": ...}
    total = len(manifest)

    # 4) Create run (Postgres)
    task   = getattr(cfg.task, "value", str(cfg.task)).lower()
    domain = getattr(cfg.domain, "value", str(cfg.domain)).lower()
    bench  = str(cfg.benchmark_name)
    run_id = rdb.create_run(task=task, domain=domain, benchmark=bench,
                            config_hash=cfg_sig, model_hash=model_sig_,
                            total_samples=total, run_dir=str(run_dir))

    # 5) Partition to batches
    BATCH_SIZE = getattr(cfg, "batch_size", 64)
    batches = [manifest[i:i+BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]
    rdb.create_batches(run_id, len(batches))

    # 6) Register samples as pending; pre-mark skipped if cached
    for bidx, batch in enumerate(batches):
        for smp in batch:
            key = sample_key(smp["path"], model_sig_, cfg_sig)
            rdb.upsert_sample_pending(run_id,
                                      dataset_sample_id=str(smp["path"]),
                                      sample_hash=key,
                                      batch_index=bidx)
            cached = cache.get(key)
            if cached is not None:
                rdb.mark_sample_skipped(run_id, str(smp["path"]), cached)

    # 7) Process batches
    processed_delta = 0
    for bidx, batch in enumerate(batches):
        if cancel and getattr(cancel, "is_set", lambda: False)():
            rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
            break

        rdb.mark_batch(run_id, bidx, "running")
        chunk_preds = []

        for smp in batch:
            if cancel and getattr(cancel, "is_set", lambda: False)():
                rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
                # rdb.mark_batch(run_id, bidx, "failed")
                return {"status": "paused", "run_id": run_id, "mode": "start"}

            key = sample_key(smp["path"], model_sig_, cfg_sig)
            cached = cache.get(key)
            if cached is not None:
                chunk_preds.append(cached)  # already marked skipped
                continue

            # Real inference
            pred = runner.infer_one(smp)
            cache.put(key, pred)
            rdb.mark_sample_done(run_id, str(smp["path"]), pred)
            chunk_preds.append(pred)
            processed_delta += 1

        # Partial save after each batch
        _save_partial(run_dir, chunk_preds,
                      _progress=(rdb.get_run(run_id)["processed_samples"] + processed_delta),
                      _total=total)
        rdb.mark_batch(run_id, bidx, "done")

    # 8) Finalize
    rdb.mark_run(run_id, status="completed", processed_delta=processed_delta)

    # Minimal summary (replace with real aggregation later)
    preds_all = rdb.fetch_all_metrics(run_id)   # done + skipped
    metrics: Dict[str, Any] = {
        "status": "ok",
        "mode": "start",
        "run_id": run_id,
        "processed": len(preds_all),
        "total": total
    }
    save_summary(run_dir, metrics, _cfg_to_dict(cfg))
    return metrics


# ---------- Resume EXISTING run ----------

def _resume_impl(cfg, dataset, runner, run_id: int, cancel=None) -> Dict[str, Any]:
    """
    Continue an existing PAUSED run:
    - reads pending samples from Postgres
    - runs only what's pending
    - appends to predictions.jsonl and updates progress.json
    Assumes cfg (task/domain/benchmark) & model match the paused run (validated).
    """
    # Rebuild signatures (for cache keys)
    cfg_sig = dict_sig(_cfg_to_dict(cfg))
    model_w = getattr(cfg.model, "weights", None)
    model_sig_ = model_sig(model_w)

    # Stores
    runs_root = Path(cfg.paths.runs_root).expanduser().resolve()
    cache = CacheStore(runs_root / ".cache.sqlite")
    dsn = getattr(getattr(cfg, "storage", object()), "runs_postgres_dsn", None)
    if not dsn:
        raise RuntimeError("Missing cfg.storage.runs_postgres_dsn for Postgres RunsDB")
    rdb = PostgresRunsDB(dsn=dsn)

    run_row = rdb.get_run(run_id)
    if not run_row:
        raise RuntimeError(f"Run id {run_id} not found")
    run_dir = Path(run_row["run_dir"])
    total = int(run_row["total_samples"])

    # Safety: ensure same config/model as when the run started
    if run_row["config_hash"] != cfg_sig or run_row["model_hash"] != model_sig_:
        raise RuntimeError("Config/model changed since the run was started; refusing to resume.")

    processed_delta = 0
    bidx = 0
    while True:
        pending_ids: Iterable[str] = list(rdb.iter_pending_samples(run_id, bidx))
        if not pending_ids:
            # try next batches; if none have pending -> exit
            lookahead1 = list(rdb.iter_pending_samples(run_id, bidx + 1))
            lookahead2 = list(rdb.iter_pending_samples(run_id, bidx + 2))
            if not lookahead1 and not lookahead2:
                break
            bidx += 1
            continue

        rdb.mark_batch(run_id, bidx, "running")
        chunk_preds = []

        for sid in pending_ids:
            if cancel and getattr(cancel, "is_set", lambda: False)():
                rdb.mark_run(run_id, status="paused", processed_delta=processed_delta)
                # rdb.mark_batch(run_id, bidx, "failed")
                return {"status": "paused", "mode": "resume", "run_id": run_id}

            smp = {"path": sid}

            key = sample_key(smp["path"], model_sig_, cfg_sig)
            cached = cache.get(key)
            if cached is not None:
                rdb.mark_sample_skipped(run_id, sid, cached)
                chunk_preds.append(cached)
                continue

            pred = runner.infer_one(smp)
            cache.put(key, pred)
            rdb.mark_sample_done(run_id, sid, pred)
            chunk_preds.append(pred)
            processed_delta += 1

        _save_partial(run_dir, chunk_preds,
                      _progress=(rdb.get_run(run_id)["processed_samples"] + processed_delta),
                      _total=total)
        rdb.mark_batch(run_id, bidx, "done")
        bidx += 1

    rdb.mark_run(run_id, status="completed", processed_delta=processed_delta)

    preds_all = rdb.fetch_all_metrics(run_id)
    metrics: Dict[str, Any] = {
        "status": "ok",
        "mode": "resume",
        "run_id": run_id,
        "processed": len(preds_all),
        "total": total
    }
    save_summary(run_dir, metrics, _cfg_to_dict(cfg))
    return metrics


# ---------- Helpers ----------

def _save_partial(run_dir: Path, preds_chunk: list, _progress: int, _total: int):
    pdir = Path(run_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    with (pdir / "predictions.jsonl").open("a", encoding="utf-8") as f:
        for item in preds_chunk:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (pdir / "progress.json").write_text(
        json.dumps({"processed": _progress, "total": _total}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def _cfg_to_dict(cfg):
    """Pydantic v2/v1-agnostic config → dict."""
    import json as _json
    try:
        return cfg.model_dump()           # pydantic v2
    except Exception:
        try:
            return cfg.dict()             # pydantic v1
        except Exception:
            return _json.loads(_json.dumps(cfg, default=str))
