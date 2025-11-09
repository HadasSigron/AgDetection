#!/usr/bin/env python3
"""
Standalone ONNX exporter (safe defaults).
- default: simplify=False (won't call onnxslim)
- if --simplify is requested, it checks that onnxslim is installed and exits with helpful message if not.
Run:
  python -m scripts.convert_to_onnx --model /path/to/model.pt --out /path/to/model.onnx --imgsz 640
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import traceback

def preflight_requirements(simplify_requested: bool):
    # basic checks: ultralytics + onnx present; if simplify requested, require onnxslim present
    missing = []
    try:
        import ultralytics  # noqa: F401
    except Exception:
        missing.append("ultralytics")
    try:
        import onnx  # noqa: F401
    except Exception:
        missing.append("onnx")
    if simplify_requested:
        try:
            import onnxslim  # noqa: F401
        except Exception:
            missing.append("onnxslim (required for simplify)")
    if missing:
        print("[ERROR] Missing required packages:", missing, file=sys.stderr)
        print("Install them in your venv before running. Example:", file=sys.stderr)
        print("  pip install ultralytics onnx onnxruntime onnxsim onnxslim", file=sys.stderr)
        sys.exit(2)

def export_with_ultralytics(weights: Path, out: Path, imgsz: int, opset: int | None, simplify: bool, dynamic: bool):
    # Import locally so errors are printed as stacktrace
    from ultralytics import YOLO  # type: ignore
    y = YOLO(str(weights))
    kwargs = {"format": "onnx", "imgsz": imgsz, "dynamic": dynamic, "simplify": simplify}
    if opset:
        kwargs["opset"] = int(opset)
    print("[INFO] Calling ultralytics export with args:", kwargs)
    ret = y.export(**kwargs)
    # ret might be path, list, tuple or None. Resolve candidate.
    candidate = None
    if isinstance(ret, (list, tuple)) and len(ret) > 0:
        candidate = Path(ret[0])
    elif isinstance(ret, str):
        candidate = Path(ret)
    else:
        candidate = weights.with_suffix(".onnx")
        dist = Path.cwd() / "dist" / candidate.name
        if dist.exists():
            candidate = dist

    if not candidate.exists():
        raise RuntimeError(f"ONNX not found after export (expected {candidate})")
    # ensure desired output file path
    if candidate.resolve() != out.resolve():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(candidate.read_bytes())
    return out

def smoke_check(onnx_path: Path, imgsz: int):
    # basic format check + run one inference via onnxruntime
    import onnx
    import numpy as np
    import onnxruntime as ort

    print("[INFO] Running ONNX checker...")
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    print("[INFO] ONNX format OK. Running a smoke inference with onnxruntime (CPU)...")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()
    if not inp:
        print("[WARN] ONNX has no inputs reported by runtime.")
        return
    # prepare dummy input (fallback to (1,3,imgsz,imgsz))
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    feeds = {inp[0].name: dummy}
    outs = sess.run(None, feeds)
    print("[INFO] Smoke run produced", len(outs), "outputs. Shapes:", [getattr(o, "shape", None) for o in outs])

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=None)
    p.add_argument("--simplify", action="store_true", help="Enable onnxslim simplification (requires onnxslim installed).")
    p.add_argument("--dynamic", action="store_true")
    p.add_argument("--no-smoke", action="store_true")
    args = p.parse_args(argv)

    weights = Path(args.model).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not weights.exists():
        print(f"[ERROR] Model file not found: {weights}", file=sys.stderr)
        sys.exit(1)

    # Preflight: do not attempt auto-install; instead fail with instructions
    preflight_requirements(args.simplify)

    try:
        produced = export_with_ultralytics(weights, out, args.imgsz, args.opset, args.simplify, args.dynamic)
        print("[INFO] Export finished, produced:", produced)
        if not args.no_smoke:
            smoke_check(produced, args.imgsz)
        print("[INFO] Success")
        return 0
    except Exception as e:
        print("[ERROR] Export failed:", file=sys.stderr)
        traceback.print_exc()
        return 3

if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
