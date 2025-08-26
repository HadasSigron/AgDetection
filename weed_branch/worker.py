from __future__ import annotations
import os, json, time, uuid, hashlib
from typing import Optional
from datetime import datetime

from PyQt6.QtCore import QThread, pyqtSignal

import numpy as np
from io_utils import collect_pairs, load_image_rgb, load_mask_bool, save_mask_png
from metrics import binary_iou
from model_onnx import ONNXSegModel


def short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


class EvalWorker(QThread):
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    partial = pyqtSignal(dict)
    finished = pyqtSignal(dict)

    def __init__(self,
                 onnx_path: str,
                 images_dir: str,
                 masks_dir: str,
                 out_dir: str,
                 limit: Optional[int],
                 conf: float,
                 input_w: int,
                 input_h: int,
                 cancel_flag: dict):
        super().__init__()
        self.onnx_path = onnx_path
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.out_dir = out_dir
        self.limit = limit
        self.conf = float(conf)
        self.input_size = (int(input_h), int(input_w))  # (H,W)
        self.cancel_flag = cancel_flag

        os.makedirs(self.out_dir, exist_ok=True)
        self.run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S") + "_" + short_hash(f"{onnx_path}|{images_dir}|{masks_dir}")
        self.run_dir = os.path.join(self.out_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)

        self.csv_path = os.path.join(self.run_dir, "per_image.csv")
        self.json_path = os.path.join(self.run_dir, "summary.json")
        self.pred_dir = os.path.join(self.run_dir, "pred_masks")
        os.makedirs(self.pred_dir, exist_ok=True)

    def run(self):
        start = time.time()
        self.status.emit("Loading pairs…")
        pairs = collect_pairs(self.images_dir, self.masks_dir, self.limit)
        total = len(pairs)
        if total == 0:
            self.status.emit("No image/mask pairs found.")
            self.finished.emit({"ok": False, "error": "no_pairs"})
            return
        self.status.emit(f"Found {total} pairs")

        self.status.emit("Loading ONNX model…")
        model = ONNXSegModel(self.onnx_path)

        ious = []
        rows = []
        for idx, (img_p, msk_p) in enumerate(pairs, start=1):
            if self.cancel_flag.get("cancel"):
                self.status.emit("Stopping…")
                break

            img = load_image_rgb(img_p)
            gt = load_mask_bool(msk_p)

            pred = model.infer_mask_union(img, input_size=self.input_size, conf_th=self.conf)
            iou = binary_iou(pred, gt)
            ious.append(iou)

            # save pred mask
            out_name = os.path.basename(os.path.splitext(img_p)[0]) + "_pred.png"
            save_mask_png(os.path.join(self.pred_dir, out_name), pred)

            rows.append({"image": img_p, "mask": msk_p, "iou": float(iou)})
            self.partial.emit({"index": idx, "total": total, "image": img_p, "iou": float(iou)})
            self.progress.emit(int(idx * 100 / total))
            if idx % 5 == 0:
                self.status.emit(f"Processed {idx}/{total}")

        # write CSV
        try:
            import csv
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["image", "mask", "iou"])
                w.writeheader()
                for r in rows:
                    w.writerow(r)
        except Exception as e:
            self.status.emit(f"CSV write failed: {e}")

        summary = {
            "run_id": self.run_id,
            "num_pairs": len(rows),
            "miou": float(np.mean(ious)) if ious else None,
            "elapsed_sec": round(time.time() - start, 2),
            "artifacts": {
                "run_dir": self.run_dir,
                "pred_masks": self.pred_dir,
                "csv": self.csv_path
            }
        }
        try:
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        self.finished.emit(summary)
