from agvision.core.preprocessing.protocol import PreprocessingAlgorithm, ImageBatch, RunnerResult
import time
import numpy as np

class IdentityAlgorithm:
    name = "identity"
    version = "0.1"
    description = "No-op (returns images unchanged)"

    def config_schema(self):
        return {"type":"object","properties":{}}

    def run(self, batch: ImageBatch, config, cancel_token, progress_cb=None):
        start = time.time()
        items = []
        total = len(batch)
        for i, it in enumerate(batch):
            if callable(cancel_token) and cancel_token():
                return {"metrics": {"processed_count": i, "duration_sec": time.time()-start}, "artifacts": {}, "items": items, "status":"partial", "errors":[{"code":"CANCELLED","message":"user cancelled"}]}
            items.append({"id": it["id"], "output_image": it["image"], "meta": {}})
            if progress_cb: progress_cb(i+1, total)
        duration = time.time()-start
        artifacts = {"processed_images_dir": "path/to/run"}  # plugin should write files in real use
        metrics = {"processed_count": total, "duration_sec": duration, "throughput_img_per_sec": total/max(duration,1e-6)}
        return {"metrics": metrics, "artifacts": artifacts, "items": items, "status":"ok", "errors": None}

# register on import
from agvision.core.preprocessing.registry import register_algorithm
register_algorithm(IdentityAlgorithm())
