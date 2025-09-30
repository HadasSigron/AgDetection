from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
import time
import json
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

from .handlers import ExportHandler, discover_handlers
from .verifier import Verifier
from .utils import compute_file_hash, FileLock, atomic_write_bytes

@dataclass
class ConversionReport:
    weights: str
    onnx: Optional[str]
    success: bool
    exporter: Optional[str]
    warnings: List[str]
    duration_sec: float
    model_hash: Optional[str]
    extra: Dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

class ModelConverter:
    def __init__(self, handlers: Optional[List[ExportHandler]] = None):
        self.handlers = handlers or discover_handlers()
        self.verifier = Verifier()
        logger.info(f"Discovered handlers: {[h.name for h in self.handlers]}")

    def ensure_onnx(
        self,
        weights: Path,
        imgsz: int = 640,
        opset: Optional[int] = None,
        simplify: bool = True,
        dynamic: bool = False,
        trusted: bool = False,
        report_out: Optional[Path] = None
    ) -> ConversionReport:
        t0 = time.time()
        weights = weights.expanduser().resolve()
        model_hash: Optional[str] = None
        try:
            model_hash = compute_file_hash(weights)
        except Exception as e:
            logger.warning(f"Failed to compute hash: {e}")
            model_hash = None

        onnx_target = weights.with_suffix(".onnx")
        onnx_target.parent.mkdir(parents=True, exist_ok=True)  # Ensure dir exists
        logger.debug(f"ONNX target path: {onnx_target}")
        lock = FileLock(onnx_target)
        warnings: List[str] = []
        exporter_used: Optional[str] = None
        success: bool = False
        produced: Optional[Path] = None
        extra: Dict[str, Any] = {}

        try:
            with lock:
                if onnx_target.exists():
                    try:
                        self.verifier.smoke_run(onnx_target, imgsz=imgsz)
                        logger.info("Using existing valid ONNX")
                        return ConversionReport(
                            str(weights), str(onnx_target), True, "existing", warnings, time.time()-t0, model_hash, extra
                        )
                    except Exception as e:
                        warnings.append(f"Existing ONNX failed smoke run: {e}")

                for h in self.handlers:
                    if not h.can_handle(weights):
                        continue
                    exporter_used = h.name
                    try:
                        produced = h.export(weights, onnx_target, imgsz=imgsz, opset=opset,
                                            simplify=simplify, dynamic=dynamic, trusted=trusted)
                        self.verifier.smoke_run(produced, imgsz=imgsz)
                        success = True
                        break
                    except Exception as e:
                        warnings.append(f"Handler {h.name} failed: {e}")
                        produced = None
                        exporter_used = None

                if not success:
                    extra["handler_warnings"] = warnings
                    return ConversionReport(str(weights), None, False, exporter_used, warnings, time.time()-t0, model_hash, extra)

                report = ConversionReport(str(weights), str(Path(produced).resolve()), True, exporter_used, warnings, time.time()-t0, model_hash, extra)
                report_path = Path(report_out) if report_out else Path(str(produced) + ".conversion.json")
                atomic_write_bytes(report_path, report.to_json().encode("utf-8"))

                return report
        finally:
            pass