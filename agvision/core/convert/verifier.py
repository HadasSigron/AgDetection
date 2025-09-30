from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
import onnxruntime as ort
import numpy as np
import logging

logger = logging.getLogger(__name__)

class Verifier:
    def smoke_run(self, onnx_path: Path, imgsz: int = 640, providers: list[str] | None = None) -> Dict[str, Any]:
        providers = providers or ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(onnx_path), providers=providers)
        inputs = sess.get_inputs()
        if not inputs:
            raise RuntimeError("ONNX has no inputs")
        dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
        feeds = {inputs[0].name: dummy}
        outs = sess.run(None, feeds)
        shapes = [o.shape if hasattr(o, "shape") else None for o in outs]
        logger.debug(f"Smoke run successful: {len(outs)} outputs")
        return {"num_outputs": len(outs), "output_shapes": shapes}