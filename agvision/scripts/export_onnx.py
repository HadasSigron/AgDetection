# scripts/export_onnx.py
"""
Backward-compatible wrapper used by runners: export_to_onnx(weights, out_path, input_size=(1,3,H,W))
Returns path to produced ONNX file or raises.
"""
from __future__ import annotations
from pathlib import Path
from typing import Tuple, Optional
from agvision.core.convert.manager import ModelConverter

def export_to_onnx(weights: str, out: str, input_size: Tuple[int,int,int,int] | None = None, imgsz: int = 640, opset: Optional[int] = None, simplify: bool = True, dynamic: bool = False, trusted: bool = False) -> str:
    """
    Wrapper used by DetectorRunner._load_detector.
    - weights: path to .pt
    - out: path to desired .onnx
    - input_size: optional (1,3,H,W) - we only use imgsz from it for convenience
    Returns produced ONNX path (string) on success.
    Raises on failure.
    """
    weights_p = Path(weights).expanduser().resolve()
    out_p = Path(out).expanduser().resolve()
    if input_size is not None:
        try:
            _, c, h, w = input_size
            imgsz = int(h)
        except Exception:
            pass

    conv = ModelConverter()
    report = conv.ensure_onnx(weights_p, imgsz=imgsz, opset=opset, simplify=simplify, dynamic=dynamic, trusted=trusted, report_out=out_p.with_suffix(".conversion.json"))
    if not report.success or report.onnx is None:
        raise RuntimeError(f"ONNX export failed: {report.warnings}")
    # out may not equal produced path if handler put it elsewhere; ensure copy to requested out
    produced = Path(report.onnx)
    if produced.resolve() != out_p.resolve():
        data = produced.read_bytes()
        from agvision.core.convert.utils import atomic_write_bytes
        atomic_write_bytes(out_p, data)
    return str(out_p)
