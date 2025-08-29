from __future__ import annotations
import os, json, time, hashlib, csv
from typing import Optional, List, Tuple
from datetime import datetime

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from io_utils import collect_pairs, load_image_rgb, load_mask_bool, save_mask_png
from metrics import (
    binary_iou, confusion_counts, precision_recall_f1,
    dice_from_counts, pixel_accuracy
)
import model_onnx

def short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]

# ===== חשוב =====
# אם בתיקיית המסכות שלך "הרקע לבן" והאובייקט/עשב "שחור" – צריך להפוך את המסכה,
# כדי ש-True ייצג את האובייקט. השאירי True במצב הזה. אם ה-GT כבר בינארי True=אובייקט, שימי False.
INVERT_MASK = True

class EvalWorker(QThread):
    # signals ל-GUI
    progress = pyqtSignal(int)   # 0..100
    status   = pyqtSignal(str)   # טקסט
    partial  = pyqtSignal(dict)  # {"index","total","image","iou"}
    finished = pyqtSignal(dict)  # סיכום

    def __init__(self,
                 onnx_path: str,
                 images_dir: str,
                 masks_dir: str,
                 out_dir: str,
                 limit: Optional[int],
                 conf: float,
                 input_w: int,
                 input_h: int,
                 cancel_flag: dict,
                 resume_run_dir: Optional[str] = None):
        super().__init__()
        self.onnx_path = onnx_path
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.out_dir = out_dir
        self.limit = limit
        self.conf = float(conf)
        self.input_size = (int(input_h), int(input_w))  # (H, W)
        self.cancel_flag = cancel_flag

        os.makedirs(self.out_dir, exist_ok=True)

        # Resume לאותה תיקיית ריצה או יצירת חדשה
        if resume_run_dir:
            self.run_dir = resume_run_dir
            self.run_id = os.path.basename(self.run_dir)
            self.status.emit(f"Resume: continuing previous run dir: {self.run_dir}")
        else:
            self.run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S") + "_" + short_hash(
                f"{onnx_path}|{images_dir}|{masks_dir}"
            )
            self.run_dir = os.path.join(self.out_dir, self.run_id)
            os.makedirs(self.run_dir, exist_ok=True)

        self.csv_path  = os.path.join(self.run_dir, "per_image.csv")
        self.json_path = os.path.join(self.run_dir, "summary.json")
        self.pred_dir  = os.path.join(self.run_dir, "pred_masks")
        os.makedirs(self.pred_dir, exist_ok=True)

    # ----- utils -----
    def _already_done_set(self) -> set:
        """
        מזהה אילו תמונות כבר עובדו בריצה הזו:
        - לפי per_image.csv אם קיים (שדה 'image')
        - ואם אין CSV, לפי קבצי *_pred.png בתיקיית pred_masks
        מחזיר סט של שמות-קובץ תמונה (basename).
        """
        done = set()
        if os.path.isfile(self.csv_path):
            try:
                with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
                    r = csv.DictReader(f)
                    for row in r:
                        if row.get("image"):
                            done.add(os.path.basename(row["image"]))
            except Exception:
                pass

        if not done:
            # fallback: לפי קבצי הפלט
            for fn in os.listdir(self.pred_dir):
                if fn.endswith("_pred.png"):
                    base = fn.replace("_pred.png", "")
                    done.add(base + ".png")
                    done.add(base + ".jpg")
                    done.add(base + ".jpeg")
        return done

    def _write_rows_csv_append(self, rows: List[dict]) -> None:
        """כותב/מוסיף את השורות ל-CSV, יוצר header אם צריך."""
        fieldnames = [
            "image","mask","iou",
            "precision","recall","f1","dice","pixel_acc",
            "tp","fp","fn","tn",
            "pred_area","gt_area","inference_ms"
        ]
        write_header = not os.path.isfile(self.csv_path)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                w.writeheader()
            for r in rows:
                w.writerow(r)

    def _compute_overall_miou_from_csv(self) -> Optional[float]:
        """קורא את כל per_image.csv (ישן+חדש) ומחשב mIoU כולל."""
        if not os.path.isfile(self.csv_path):
            return None
        vals: List[float] = []
        try:
            with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
                r = csv.DictReader(f)
                for row in r:
                    try:
                        vals.append(float(row["iou"]))
                    except Exception:
                        pass
        except Exception:
            return None
        return float(np.mean(vals)) if vals else None

    # ----- main thread run -----
    def run(self):
        t_start = time.time()
        self.status.emit("Loading pairs…")
        all_pairs: List[Tuple[str, str]] = collect_pairs(self.images_dir, self.masks_dir, self.limit)
        if not all_pairs:
            self.status.emit("No image/mask pairs found.")
            self.finished.emit({"ok": False, "error": "no_pairs"})
            return

        # סינון פריטים שכבר חושבו בריצה הנוכחית (Resume)
        done_set = self._already_done_set()
        pairs_to_do = []
        for img_p, msk_p in all_pairs:
            if os.path.basename(img_p) in done_set:
                continue
            pairs_to_do.append((img_p, msk_p))

        self.status.emit(f"Found {len(all_pairs)} pairs; will process {len(pairs_to_do)} now")
        total_to_do = len(pairs_to_do)
        processed = 0
        stopped = False

        # מודל
        self.status.emit("Loading ONNX model…")
        model = model_onnx.ONNXSegModel(self.onnx_path)

        # מצטברים לריצה הזו
        ious_pass: List[float] = []
        TP = FP = FN = TN = 0
        infer_time_sum = 0.0

        for (img_p, msk_p) in pairs_to_do:
            if self.cancel_flag.get("cancel"):
                stopped = True
                self.status.emit("Stopping…")
                self.progress.emit(int(processed * 100 / max(1, total_to_do)))
                break

            img = load_image_rgb(img_p)
            gt  = load_mask_bool(msk_p)
            if INVERT_MASK:
                gt = ~gt  # הופך: שחור=אובייקט -> True

            # אינפרנס
            t0 = time.time()
            pred = model.infer_mask_union(img, input_size=self.input_size, conf_th=self.conf)
            dt  = time.time() - t0
            infer_time_sum += dt

            # מדדים פר-תמונה
            iou = binary_iou(pred, gt)
            tp, fp, fn, tn = confusion_counts(pred, gt)
            prec, rec, f1 = precision_recall_f1(tp, fp, fn)
            dice = dice_from_counts(tp, fp, fn)
            pix_acc = pixel_accuracy(tp, tn, fp, fn)
            pred_area = int(pred.astype(bool).sum())
            gt_area   = int(gt.astype(bool).sum())

            # צבירה
            ious_pass.append(iou)
            TP += tp; FP += fp; FN += fn; TN += tn

            # שמירת מסכה
            out_name = os.path.basename(os.path.splitext(img_p)[0]) + "_pred.png"
            save_mask_png(os.path.join(self.pred_dir, out_name), pred)

            # כתיבה ל-CSV (מורחב)
            self._write_rows_csv_append([{
                "image": img_p,
                "mask": msk_p,
                "iou": float(iou),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "dice": float(dice),
                "pixel_acc": float(pix_acc),
                "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "pred_area": pred_area,
                "gt_area": gt_area,
                "inference_ms": round(dt * 1000.0, 3)
            }])

            processed += 1
            self.partial.emit({
                "index": processed,
                "total": total_to_do,
                "image": img_p,
                "iou": float(iou)
            })
            self.progress.emit(int(processed * 100 / max(1, total_to_do)))
            if processed % 5 == 0:
                self.status.emit(f"Processed {processed}/{total_to_do}")

        # חישובי מדדים כוללים לריצה הזו
        miou_pass = float(np.mean(ious_pass)) if ious_pass else None
        prec, rec, f1 = precision_recall_f1(TP, FP, FN)
        dice = dice_from_counts(TP, FP, FN)
        pix_acc = pixel_accuracy(TP, TN, FP, FN)
        avg_infer_ms = (infer_time_sum / processed * 1000.0) if processed else None
        fps = (processed / infer_time_sum) if infer_time_sum > 0 else None

        # mIoU כולל (כל השורות ב-CSV, ישן+חדש)
        miou_overall = self._compute_overall_miou_from_csv()

        summary = {
            "run_id": self.run_id,
            "num_pairs": processed,
            "elapsed_sec": round(time.time() - t_start, 2),
            "stopped": stopped,
            "progress_percent": int(processed * 100 / max(1, total_to_do)),
            "miou": miou_overall,  # תאימות לאחור
            "metrics": {
                "mean_iou_overall": miou_overall,
                "mean_iou_this_pass": miou_pass,
                "pixel_acc_this_pass": pix_acc,
                "precision_this_pass": prec,
                "recall_this_pass": rec,
                "f1_this_pass": f1,
                "dice_this_pass": dice,
                "tp": int(TP), "fp": int(FP), "fn": int(FN), "tn": int(TN),
                "avg_infer_ms": avg_infer_ms,
                "fps": fps,
            },
            "artifacts": {
                "run_dir": self.run_dir,
                "pred_masks": self.pred_dir,
                "csv": self.csv_path,
            },
        }

        # כתיבת summary.json
        try:
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        self.finished.emit(summary)
