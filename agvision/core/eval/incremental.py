# core/eval/incremental.py
"""
Incremental/Resume helpers for runners with MinIO-backed artifacts.

Design goals:
- Zero duplication across runners (classifier/detector/segmenter).
- Atomic writes to predictions.json (prevent file corruption).
- Cloud-aware resume: build done_ids from S3 markers and/or predictions.json.
- Config signature guard: disable resume automatically when configuration changed.

Environment flags:
RESUME_ENABLED=true|false (default: true)
RESUME_MARKERS_SUBDIR=overlays    # generic zero-byte markers for "done" samples
RESUME_MASKS_SUBDIR=masks         # used by segmenter when masks are produced
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Any
import json
import os
import hashlib
import tempfile
import time

# Lazy import; your existing service already wraps boto/minio
try:
    from agvision.core.io.minio_service import list_objects, download_object, upload_object
except Exception:
    list_objects = download_object = upload_object = None  # type: ignore


# ----------------------------- configuration helpers -----------------------------

def _get_bool_env(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return str(v).lower() in ("1", "true", "yes", "y", "on")


def _read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def compute_config_signature(cfg: Any) -> str:
    """
    Produce a short signature for the essential parts that affect predictions.
    Tweak the fields as needed (imgsz, thresholds, label map, model path/opset…).
    """
    model = getattr(cfg, "model", None)
    evalp = getattr(getattr(cfg, "eval", None), "params", {}) or {}
    dataset = getattr(cfg, "dataset", None)

    payload = {
        "task": str(getattr(cfg, "task", "")),
        "domain": str(getattr(cfg, "domain", "")),
        "benchmark": str(getattr(cfg, "benchmark_name", "")),
        "model_fmt": str(getattr(model, "format", "")),
        "model_weights": str(getattr(model, "weights", "")),
        "imgsz": int(evalp.get("imgsz", getattr(getattr(dataset, "input_size", None), "__int__", lambda: 0)() or getattr(dataset, "input_size", 0) or 0)),
        "conf": float(evalp.get("conf_threshold", getattr(model, "conf_threshold", 0.0) or 0.0)),
        "iou": float(evalp.get("iou_threshold", getattr(model, "iou_threshold", 0.0) or 0.0)),
        "metrics": list(getattr(getattr(cfg, "eval", None), "metrics", []) or []),
    }
    return _hash_text(json.dumps(payload, sort_keys=True))


# ----------------------------- atomic predictions I/O ----------------------------



def _atomic_replace(src: Path, dst: Path, retries: int = 10, delay: float = 0.15) -> None:
    """
    Cross-platform best-effort atomic replace with retries.
    On Windows, antivirus/indexer may briefly lock the destination; we retry.
    """
    last_err = None
    for i in range(retries):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError as e:
            last_err = e
            time.sleep(delay * (1.25 ** i))  # exponential backoff
        except Exception as e:
            last_err = e
            break
    raise last_err if last_err else RuntimeError("atomic replace failed without exception")

class PredictionsWriter:
    """
    Atomic appending to predictions.json with Windows-friendly semantics:
    - Read current JSON (if any)
    - Write to a CLOSED temporary file (NamedTemporaryFile(delete=False))
    - fsync
    - os.replace(temp, dst) with small retries to survive transient locks
    """
    def __init__(self, dst: Path):
        self.dst = Path(dst)
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        if not self.dst.exists():
            self.dst.write_text("[]", encoding="utf-8")

    def append_many(self, records: Iterable[Dict[str, Any]]) -> None:
        # Load existing content
        try:
            existing: List[Dict[str, Any]] = json.loads(self.dst.read_text(encoding="utf-8") or "[]")
        except Exception:
            existing = []
        existing.extend(list(records))

        # Write to a CLOSED temp file in the same directory
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=self.dst.parent, suffix=".json.tmp") as tf:
            json.dump(existing, tf, ensure_ascii=False, indent=2)
            tf.flush()
            os.fsync(tf.fileno())
            temp_path = Path(tf.name)

        # Replace with retries (important on Windows)
        _atomic_replace(temp_path, self.dst)

    def append_one(self, record: Dict[str, Any]) -> None:
        self.append_many([record])



# ----------------------------- done-ids discovery --------------------------------

def _collect_done_from_predictions(pred_path: Path, id_keys: List[str]) -> Set[str]:
    try:
        data = json.loads(_read_text(pred_path) or "[]")
        ids: Set[str] = set()
        for item in data:
            for key in id_keys:
                if key in item:
                    ids.add(str(item[key]))
                    break
        return ids
    except Exception:
        return set()


def _collect_done_from_dir(dir_path: Path, suffix: str, overlay_prefix: str = "overlay_") -> Set[str]:
    done: Set[str] = set()
    if not dir_path.exists():
        return done
    for p in dir_path.rglob(f"*{suffix}"):
        name = p.stem
        if name.startswith(overlay_prefix):
            name = name[len(overlay_prefix):]
        done.add(name)
    return done


def _s3_list_ids_from_prefix(bucket: str, prefix: str, suffix: str, overlay_prefix: str = "overlay_") -> Set[str]:
    """
    Extract IDs from S3 object keys by filename.
    Example: <prefix>/overlays/overlay_<id>.png  ->  <id>
    """
    if not list_objects:
        return set()
    try:
        objects = list_objects(bucket=bucket, prefix=prefix.rstrip("/") + "/")
    except Exception:
        return set()

    done: Set[str] = set()
    for obj in objects:
        key = obj.get("Key") or obj.get("key") or ""
        if not key or not key.endswith(suffix):
            continue
        stem = Path(key).stem
        if stem.startswith(overlay_prefix):
            stem = stem[len(overlay_prefix):]
        done.add(stem)
    return done


@dataclass
class ResumeContext:
    run_dir: Path
    s3_bucket: Optional[str] = None
    s3_prefix: Optional[str] = None
    id_keys: List[str] = None  # e.g., ["id"] or ["image_id", "id"]

    def __post_init__(self) -> None:
        if self.id_keys is None:
            self.id_keys = ["id"]


def discover_done_ids(ctx: ResumeContext) -> Set[str]:
    """
    Build the done-IDs set from local files (predictions/masks/overlays) and S3 markers.
    Priority/merge strategy:
      - Start with local predictions.json (fast).
      - Add local masks/overlays.
      - If S3 is configured, union with S3 overlays/masks listings (source of truth across machines).
    """
    run_dir = ctx.run_dir
    markers_subdir = os.getenv("RESUME_MARKERS_SUBDIR", "overlays")
    masks_subdir = os.getenv("RESUME_MASKS_SUBDIR", "masks")

    done: Set[str] = set()

    # 1) Local predictions
    pred = run_dir / "predictions.json"
    done |= _collect_done_from_predictions(pred, id_keys=ctx.id_keys)

    # 2) Local masks/overlays
    done |= _collect_done_from_dir(run_dir / masks_subdir, suffix=".png")
    done |= _collect_done_from_dir(run_dir / markers_subdir, suffix=".png")

    # 3) S3 listings (lightweight; no downloads)
    if ctx.s3_bucket and ctx.s3_prefix and list_objects:
        done |= _s3_list_ids_from_prefix(ctx.s3_bucket, f"{ctx.s3_prefix}/{markers_subdir}", ".png")
        done |= _s3_list_ids_from_prefix(ctx.s3_bucket, f"{ctx.s3_prefix}/{masks_subdir}", ".png")

    return done


# ----------------------------- marking progress ----------------------------------

def mark_done_local(run_dir: Path, sample_id: str) -> None:
    """
    Create a tiny local marker for the processed sample (idempotent).
    """
    subdir = os.getenv("RESUME_MARKERS_SUBDIR", "overlays")
    path = Path(run_dir) / subdir
    path.mkdir(parents=True, exist_ok=True)
    (path / f"overlay_{sample_id}.png").touch()


def mark_done_s3(bucket: str, prefix: str, sample_id: str) -> None:
    """
    Upload a tiny zero-byte marker to S3 to indicate the sample is processed.
    This enables cross-machine resume without downloading predictions.json.
    """
    if not upload_object or not bucket or not prefix:
        return
    subdir = os.getenv("RESUME_MARKERS_SUBDIR", "overlays")
    key = f"{prefix.rstrip('/')}/{subdir}/overlay_{sample_id}.png"
    # Create a tiny temp file (0 bytes) and upload
    with tempfile.NamedTemporaryFile("wb", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        upload_object(bucket, key, tmp_path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)  # type: ignore
        except Exception:
            pass


# ----------------------------- guard: config signature ---------------------------

def should_disable_resume(run_dir: Path, current_sig: str) -> bool:
    """
    Disable resume if the stored config signature differs from the current one.
    """
    sig_file = Path(run_dir) / "config.sig"
    if not sig_file.exists():
        return False
    prev_sig = _read_text(sig_file).strip()
    return prev_sig and prev_sig != current_sig


def write_config_signature(run_dir: Path, current_sig: str) -> None:
    (Path(run_dir) / "config.sig").write_text(current_sig, encoding="utf-8")
