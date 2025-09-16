# ui/workers/eval_worker.py
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import traceback

# Qt compatibility: prefer PyQt6, fallback to PyQt5
try:
    from PyQt6.QtCore import QObject, QRunnable, pyqtSignal  # type: ignore
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QObject, QRunnable, pyqtSignal  # type: ignore

from pathlib import Path
from core.datasets.factory import build_dataset_adapter
from core.runners.registry import get_runner
from ui.workers.eval_worker_merge import build_appconfig


def run_once(
    benchmark_yaml: str,
    auto_model: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    cancel_token: Any | None = None,
) -> Dict[str, Any]:
    """
    Minimal end-to-end execution:
      YAML -> AppConfig -> Dataset Adapter -> Runner.run()

    Params
    ------
    benchmark_yaml : str
        Path to the benchmark YAML (required).
    auto_model : Dict[str, Any] | None
        Auto-detected model dict (e.g., {"format":"onnx","path":"...","imgsz":640}).
    model_name : str | None
        Back-compat for 'script' plugins under models/<name>.py.
    overrides : Dict[str, Any] | None
        Optional shallow dict to tweak 'eval', 'model', 'dataset', or 'paths'.
    cancel_token : Any | None
        Optional cooperative cancel object exposing .is_set().

    Returns
    -------
    Dict[str, Any] with 'metrics' and 'artifacts' keys.
    """
    cfg = build_appconfig(
        benchmark_yaml=benchmark_yaml,
        auto_model=auto_model,
        model_name=model_name,
        overrides=overrides,
    )

    dataset = build_dataset_adapter(cfg)
    runner = get_runner(cfg.task)
    result = runner.run(dataset, cfg, cancel_token)

    out_dir = result.get("artifacts", {}).get("run_dir") or result.get("artifacts", {}).get("out_dir")
    if out_dir:
        out_path = Path(out_dir) / "run_config.json"
        try:
            cfg_json = cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg)
            out_path.write_text(cfg_json, encoding="utf-8")
        except Exception:
            pass

    return result


class WorkerSignals(QObject):
    """
    Qt signals for long-running evaluation jobs.

    Signals
    -------
    started : ()
    progress : (int,)
    message : (str,)
    error : (str,)
    result : (object,)
    finished : (object,)
    """
    started = pyqtSignal()
    progress = pyqtSignal(int)
    message = pyqtSignal(str)
    error = pyqtSignal(str)
    result = pyqtSignal(object)
    finished = pyqtSignal(object)


class EvalWorker(QRunnable):
    """
    QRunnable that executes a model evaluation on a background thread.

    Typical UI usage (YAML-based):
        EvalWorker(
            benchmark_yaml="configs/benchmarks/segmentation/coco8-seg-masks.yaml",
            auto_model={"format":"onnx","path":"models/weights/yolov8n-seg.onnx","imgsz":640},
            overrides={"eval":{"device":"cpu","batch_size":2}},
            cancel_token=token,
        )
    """

    def __init__(
        self,
        # Path-driven inputs:
        benchmark_yaml: Optional[str] = None,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,

        # Or pre-built inputs:
        task: Optional[str] = None,
        dataset: Any | None = None,
        config: Dict[str, Any] | Any | None = None,

        # Cancellation:
        cancel_token: Any | None = None,
    ) -> None:
        super().__init__()
        self._mode = "yaml" if benchmark_yaml else "prebuilt"
        self.benchmark_yaml = benchmark_yaml
        self.auto_model = auto_model or {}
        self.model_name = model_name
        self.overrides = overrides or {}

        self.task = task
        self.dataset = dataset
        self.config = config

        self.cancel_token = cancel_token
        self.signals = WorkerSignals()

    # -------------------------- helpers --------------------------

    def _is_cancelled(self) -> bool:
        """Best-effort cancellation check supporting different token shapes."""
        try:
            if hasattr(self.cancel_token, "is_set"):
                return bool(self.cancel_token.is_set())
            return bool(self.cancel_token)
        except Exception:
            return bool(self.cancel_token)

    @staticmethod
    def _normalize_result(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Normalize Runner result to (metrics, artifacts)."""
        if isinstance(result, tuple) and len(result) == 2:
            return result[0] or {}, result[1] or {}
        if isinstance(result, dict):
            return result.get("metrics", {}) or {}, result.get("artifacts", {}) or {}
        metrics = getattr(result, "metrics", {}) or {}
        artifacts = getattr(result, "artifacts", {}) or {}
        return metrics, artifacts

    # --------------------------- run ---------------------------

    def run(self) -> None:  # executed on a worker thread
        self.signals.started.emit()
        self.signals.message.emit("[EvalWorker] Starting evaluation...")
        try:
            if self._is_cancelled():
                self.signals.message.emit("[EvalWorker] Cancelled before start.")
                self.signals.finished.emit({"cancelled": True, "metrics": {}, "artifacts": {}})
                return

            # 1) Build final AppConfig from YAML + auto_model + overrides
            if self._mode != "yaml":
                raise ValueError("EvalWorker: YAML mode is required for this pipeline.")
            cfg = build_appconfig(
                benchmark_yaml=str(self.benchmark_yaml),
                auto_model=(self.auto_model or None),
                model_name=(self.model_name or None),
                overrides=self.overrides,
            )

            # 2) Log exactly what will run (super helpful to catch mismatches)
            try:
                self.signals.message.emit(
                    "[EvalWorker] Config → "
                    f"task={getattr(cfg, 'task', '?')}, "
                    f"benchmark={getattr(cfg, 'benchmark_name', '?')}, "
                    f"dataset.kind={getattr(cfg.dataset, 'kind', '?')}, "
                    f"img_dir={getattr(cfg.dataset, 'img_dir', '?')}, "
                    f"mask_dir/ann={getattr(cfg.dataset, 'mask_dir', getattr(cfg.dataset, 'ann_file', '?'))}, "
                    f"metrics={list(getattr(cfg.eval, 'metrics', []))}"
                )
            except Exception:
                pass


            # ---- DEBUG: print resolved image/mask dirs, file counts, and name matching preview
            from pathlib import Path

            def _res(root, sub, default_rel=None):
                p = Path(str(sub)) if sub is not None else (Path(str(root)) / (default_rel or ""))
                return p if p.is_absolute() else (Path(str(root)) / p)

            try:
                root = Path(str(getattr(cfg.dataset, "root", "."))).expanduser().resolve()
                img_dir = getattr(cfg.dataset, "img_dir", None)
                mask_dir = getattr(cfg.dataset, "mask_dir", None)
                img_p = _res(root, img_dir, default_rel="images")
                msk_p = _res(root, mask_dir, default_rel="masks")

                self.signals.message.emit(
                    "[EvalWorker] Resolved paths:\n"
                    f"  images={img_p}\n"
                    f"  masks={msk_p}"
                )

                img_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
                if img_p.exists():
                    img_count = sum(len(list(img_p.glob(e))) for e in img_exts)
                else:
                    img_count = -1

                if msk_p.exists():
                    # masks are usually PNGs; don't wrap len(...) with sum() — that's the previous bug
                    msk_count = len(list(msk_p.glob("*.png")))
                else:
                    msk_count = -1

                self.signals.message.emit(f"[EvalWorker] Files found: images={img_count}, masks={msk_count}")

                # If we have files, check name matching (stems)
                if img_count > 0 and msk_count > 0:
                    # collect stems (limit to avoid huge sets)
                    img_stems = set(p.stem for e in img_exts for p in img_p.glob(e))
                    msk_stems = set(p.stem for p in msk_p.glob("*.png"))
                    inter = sorted(img_stems & msk_stems)
                    only_imgs = sorted(img_stems - msk_stems)
                    only_msks = sorted(msk_stems - img_stems)

                    self.signals.message.emit(
                        f"[EvalWorker] Name match preview: matched={len(inter)}, "
                        f"images_only={len(only_imgs)}, masks_only={len(only_msks)}"
                    )
                    if inter[:5]:
                        self.signals.message.emit(f"[EvalWorker] First matches: {inter[:5]}")
                    if only_imgs[:3]:
                        self.signals.message.emit(f"[EvalWorker] Examples with image but no mask: {only_imgs[:3]}")
                    if only_msks[:3]:
                        self.signals.message.emit(f"[EvalWorker] Examples with mask but no image: {only_msks[:3]}")
                else:
                    self.signals.message.emit(
                        "[EvalWorker] ERROR: no files found in one or both folders. "
                        "Check YAML root/img_dir/mask_dir and file extensions."
                    )
            except Exception as e:
                self.signals.message.emit(f"[EvalWorker] DEBUG path resolution failed: {e}")


            # 3) Build dataset adapter and check it is non-empty
            dataset = build_dataset_adapter(cfg)

            # count samples robustly
            def _count(ds: Any) -> int:
                if hasattr(ds, "__len__"):
                    try:
                        return int(len(ds))  # type: ignore[call-arg]
                    except Exception:
                        pass
                if hasattr(ds, "iter_samples"):
                    try:
                        return sum(1 for _ in ds.iter_samples())
                    except Exception:
                        pass
                # as a last resort try iter(ds)
                try:
                    return sum(1 for _ in iter(ds))
                except Exception:
                    return -1

            n_samples = _count(dataset)
            self.signals.message.emit(f"[EvalWorker] Dataset size: {n_samples} samples.")
            if n_samples <= 0:
                self.signals.message.emit(
                    "[EvalWorker] ERROR: dataset has 0 samples. "
                    "Check dataset.root/img_dir/mask_dir (are paths correct and accessible?)."
                )
                self.signals.finished.emit({"cancelled": True, "metrics": {}, "artifacts": {}})
                return

            # 4) Get the proper runner by cfg.task and run
            runner = get_runner(cfg.task)
            self.signals.message.emit(f"[EvalWorker] Using runner: {runner.__class__.__name__}")
            raw_result = runner.run(dataset, cfg, self.cancel_token)

            # 5) Normalize, persist config next to artifacts if possible
            metrics, artifacts = self._normalize_result(raw_result)
            out_dir = artifacts.get("run_dir") or artifacts.get("out_dir")
            if out_dir:
                out_path = Path(out_dir) / "run_config.json"
                try:
                    cfg_json = cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg)
                    out_path.write_text(cfg_json, encoding="utf-8")
                    self.signals.message.emit(f"[EvalWorker] Saved run_config.json to: {out_path}")
                except Exception as e:
                    self.signals.message.emit(f"[EvalWorker] Failed to save run_config.json: {e}")
            else:
                self.signals.message.emit("[EvalWorker] WARNING: runner did not return run_dir/out_dir in artifacts.")

            # 6) Emit to UI
            self.signals.result.emit({"metrics": metrics, "artifacts": artifacts})
            self.signals.finished.emit({"cancelled": False, "metrics": metrics, "artifacts": artifacts})

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})


__all__ = ["EvalWorker", "WorkerSignals", "run_once"]
