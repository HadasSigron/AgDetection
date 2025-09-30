# core/convert/manager.py
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any
import time
import json
import logging
import signal
from contextlib import contextmanager

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

from .handlers import ExportHandler, discover_handlers
from .verifier import Verifier
from .utils import compute_file_hash, FileLock, atomic_write_bytes


@contextmanager
def timeout(seconds: int):
    """
    Context manager for setting a timeout on blocking operations.
    Only functional on Unix systems with SIGALRM support.
    On Windows, this is a no-op but won't break execution.
    """
    def timeout_handler(signum, frame):
        raise TimeoutError(f"Operation exceeded {seconds}s timeout")
    
    # SIGALRM only exists on Unix-like systems
    if hasattr(signal, 'SIGALRM'):
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        # Windows fallback - no actual timeout enforcement
        yield


@dataclass
class ConversionReport:
    """
    Result of a model conversion attempt to ONNX format.
    
    Attributes:
        weights: Source model file path
        onnx: Resulting ONNX file path (None if conversion failed)
        success: Whether conversion succeeded
        exporter: Name of handler that performed export
        warnings: List of non-fatal issues encountered
        duration_sec: Total time spent on conversion
        model_hash: SHA256 hash of source weights
        extra: Additional metadata
    """
    weights: str
    onnx: Optional[str]
    success: bool
    exporter: Optional[str]
    warnings: List[str]
    duration_sec: float
    model_hash: Optional[str]
    extra: Dict[str, Any]

    def to_json(self) -> str:
        """Serialize report to JSON string."""
        return json.dumps(asdict(self), indent=2)


class ModelConverter:
    """
    Unified ONNX conversion orchestrator for PyTorch/Ultralytics/TorchScript models.
    
    Features:
      - Reuses existing valid ONNX files (avoids redundant conversions)
      - File locking prevents concurrent conversion attempts
      - Smoke testing validates ONNX integrity before accepting result
      - Graceful fallback across multiple export strategies
    """

    def __init__(self, handlers: Optional[List[ExportHandler]] = None):
        """
        Initialize converter with export handlers.
        
        Args:
            handlers: Custom list of handlers (defaults to auto-discovery)
        """
        self.handlers = handlers or discover_handlers()
        self.verifier = Verifier()
        logger.info(f"Initialized with handlers: {[h.name for h in self.handlers]}")

    def ensure_onnx(
        self,
        weights: Path,
        imgsz: int = 640,
        opset: Optional[int] = None,
        simplify: bool = True,
        dynamic: bool = False,
        trusted: bool = False,
        report_out: Optional[Path] = None,
        timeout_sec: int = 300
    ) -> ConversionReport:
        """
        Ensure a model is available in ONNX format.
        
        Conversion is skipped if a valid ONNX file already exists alongside
        the source weights. Otherwise, iterates through available handlers
        until one succeeds or all fail.
        
        Args:
            weights: Path to source model (.pt, .pth, etc.)
            imgsz: Input image size for export
            opset: ONNX opset version (None = handler default)
            simplify: Whether to apply ONNX simplification
            dynamic: Enable dynamic batch dimension
            trusted: Allow potentially unsafe operations (legacy checkpoints)
            report_out: Optional path for detailed conversion report JSON
            timeout_sec: Max seconds per handler attempt (Unix only)
        
        Returns:
            ConversionReport with success status and ONNX path
        """
        t0 = time.time()
        weights = weights.expanduser().resolve()
        warnings: List[str] = []
        exporter_used: Optional[str] = None
        extra: Dict[str, Any] = {}

        # Compute model hash for cache validation
        try:
            model_hash = compute_file_hash(weights)
        except Exception as e:
            logger.warning(f"Failed to compute hash: {e}")
            model_hash = None

        onnx_target = weights.with_suffix(".onnx")
        onnx_target.parent.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Target ONNX path: {onnx_target}")

        # --- Step 1: Attempt to reuse existing ONNX ---
        if onnx_target.exists():
            try:
                self.verifier.smoke_run(onnx_target, imgsz=imgsz)
                logger.info("Reusing existing valid ONNX")
                return ConversionReport(
                    str(weights),
                    str(onnx_target),
                    True,
                    "existing",
                    warnings,
                    time.time() - t0,
                    model_hash,
                    extra
                )
            except Exception as e:
                warnings.append(f"Existing ONNX failed validation: {e}")
                logger.warning(warnings[-1])
                # Proceed to fresh conversion

        # --- Step 2: Acquire filesystem lock and convert ---
        lock = FileLock(onnx_target)
        success: bool = False
        produced: Optional[Path] = None

        try:
            with lock:
                # Double-check after acquiring lock (another process may have completed)
                if onnx_target.exists():
                    try:
                        self.verifier.smoke_run(onnx_target, imgsz=imgsz)
                        logger.info("Reusing ONNX created during lock wait")
                        return ConversionReport(
                            str(weights),
                            str(onnx_target),
                            True,
                            "existing",
                            warnings,
                            time.time() - t0,
                            model_hash,
                            extra
                        )
                    except Exception as e:
                        warnings.append(f"Post-lock ONNX validation failed: {e}")

                # Iterate handlers until one succeeds
                for h in self.handlers:
                    if not h.can_handle(weights):
                        logger.debug(f"Handler {h.name} cannot handle {weights.suffix}")
                        continue
                    
                    exporter_used = h.name
                    logger.info(f"Attempting export with handler: {h.name}")
                    
                    try:
                        # Apply timeout wrapper (no-op on Windows)
                        with timeout(timeout_sec):
                            produced = h.export(
                                weights, onnx_target,
                                imgsz=imgsz,
                                opset=opset,
                                simplify=simplify,
                                dynamic=dynamic,
                                trusted=trusted
                            )
                        
                        # Verify file existence
                        if not produced or not produced.exists():
                            raise FileNotFoundError(
                                f"Handler returned success but ONNX missing: {produced}"
                            )
                        
                        # Smoke test to validate ONNX integrity
                        logger.info(f"Validating exported ONNX: {produced}")
                        self.verifier.smoke_run(produced, imgsz=imgsz)
                        
                        success = True
                        logger.info(f"Handler {h.name} succeeded")
                        break
                    
                    except TimeoutError as te:
                        msg = f"Handler {h.name} timed out after {timeout_sec}s"
                        logger.error(msg)
                        warnings.append(msg)
                        produced = None
                        exporter_used = None
                    
                    except SystemExit as se:
                        # Catch handlers that call sys.exit() (should be rare after fixes)
                        msg = f"Handler {h.name} called sys.exit({se.code})"
                        logger.error(msg)
                        warnings.append(msg)
                        produced = None
                        exporter_used = None
                    
                    except Exception as e:
                        msg = f"Handler {h.name} failed: {e}"
                        logger.error(msg, exc_info=True)
                        warnings.append(msg)
                        produced = None
                        exporter_used = None

                # Check if any handler succeeded
                if not success:
                    extra["handler_warnings"] = warnings
                    logger.error("All handlers failed to produce valid ONNX")
                    return ConversionReport(
                        str(weights),
                        None,
                        False,
                        exporter_used,
                        warnings,
                        time.time() - t0,
                        model_hash,
                        extra
                    )

                # --- Step 3: Write conversion report ---
                report = ConversionReport(
                    str(weights),
                    str(produced.resolve()),
                    True,
                    exporter_used,
                    warnings,
                    time.time() - t0,
                    model_hash,
                    extra
                )
                
                report_path = (
                    Path(report_out) if report_out 
                    else Path(str(produced) + ".conversion.json")
                )
                atomic_write_bytes(report_path, report.to_json().encode("utf-8"))
                logger.info(f"Conversion report saved: {report_path}")

                return report
                
        except Exception as e:
            # Catch-all for unexpected errors during lock acquisition
            logger.error(f"Unexpected error during conversion: {e}", exc_info=True)
            warnings.append(f"Unexpected error: {e}")
            return ConversionReport(
                str(weights),
                None,
                False,
                exporter_used,
                warnings,
                time.time() - t0,
                model_hash,
                extra
            )