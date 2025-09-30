from __future__ import annotations
from pathlib import Path
from typing import Optional
from .handlers import ExportHandler
import shutil
import logging

logger = logging.getLogger(__name__)

class UltralyticsHandler(ExportHandler):
    name = "ultralytics"

    def can_handle(self, weights: Path) -> bool:
        return weights.suffix.lower() in {".pt", ".pth"} or "yolo" in weights.stem.lower() or "yolov" in weights.stem.lower()

    def export(self,
               weights: Path,
               out: Path,
               imgsz: int = 640,
               opset: Optional[int] = None,
               simplify: bool = True,
               dynamic: bool = False,
               trusted: bool = False) -> Path:
        try:
            from ultralytics import YOLO
        except Exception as e:
            raise RuntimeError("ultralytics package not installed or failed import") from e

        weights = weights.expanduser().resolve()
        out = out.expanduser().resolve()
        kwargs = {"format": "onnx", "imgsz": imgsz, "dynamic": dynamic, "simplify": simplify}
        if opset is not None:
            kwargs["opset"] = opset

        y = YOLO(str(weights))
        ret = y.export(**kwargs)
        candidate = None
        if isinstance(ret, (list, tuple)) and len(ret) > 0:
            candidate = Path(ret[0])
        elif isinstance(ret, str):
            candidate = Path(ret)
        else:
            candidate = weights.with_suffix(".onnx")
            dist = Path("dist") / candidate.name
            if dist.exists():
                candidate = dist

        if not candidate.exists():
            raise RuntimeError(f"Ultralytics export completed but ONNX not found at {candidate}")

        if candidate.resolve() != out.resolve():
            from .utils import atomic_write_bytes
            data = candidate.read_bytes()
            atomic_write_bytes(out, data)
        logger.info(f"Exported ONNX to {out}")
        return out