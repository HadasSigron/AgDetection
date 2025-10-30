# core/convert/handlers_ultralytics.py
from __future__ import annotations
from pathlib import Path
from typing import Optional
import sys
import logging

logger = logging.getLogger(__name__)

class UltralyticsHandler:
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
            raise RuntimeError("ultralytics package not installed") from e

        weights = weights.expanduser().resolve()
        out = out.expanduser().resolve()
        
        # CRITICAL FIX: Force simplify=False to avoid onnxslim crash
        # onnxslim appears to call sys.exit() which kills the process
        kwargs = {
            "format": "onnx",
            "imgsz": imgsz,
            "dynamic": dynamic,
            "simplify": False  # <-- Changed from True to False!
        }
        if opset is not None:
            kwargs["opset"] = opset

        logger.info(f"Exporting with Ultralytics (simplify disabled): {weights}")
        
        try:
            y = YOLO(str(weights))
            ret = y.export(**kwargs)
            
            # Find exported file
            candidate = None
            if isinstance(ret, (list, tuple)) and len(ret) > 0:
                candidate = Path(ret[0])
            elif isinstance(ret, str):
                candidate = Path(ret)
            else:
                candidate = weights.with_suffix(".onnx")

            if not candidate or not candidate.exists():
                # Search in parent directory
                fallback = weights.parent / f"{weights.stem}.onnx"
                if fallback.exists():
                    candidate = fallback
                else:
                    raise RuntimeError(f"ONNX not found. Expected: {candidate or fallback}")

            # Move to target if needed
            if candidate.resolve() != out.resolve():
                from .utils import atomic_write_bytes
                data = candidate.read_bytes()
                atomic_write_bytes(out, data)
                logger.info(f"Moved ONNX: {candidate} -> {out}")
            
            return out
            
        except Exception as e:
            logger.error(f"Ultralytics export error: {e}")
            raise