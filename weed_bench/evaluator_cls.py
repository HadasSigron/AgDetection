"""
Simple classification evaluator for Sprint-1.

- Reads image list from CSV (uses read_split_csv helper).
- Supports CSVs with columns like: image/filename and label (name or id).
- Runs a classification model (Ultralytics YOLO classification or any model
  that supports .predict on numpy images) and computes:
    Accuracy, Precision, Recall, F1 (macro and per-class).
- Writes per-sample JSONL under runs/<ts>/results.jsonl so Stop shows partials.
"""

import os
import glob, json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from ultralytics import YOLO

from .io import read_split_csv, ensure_run_dir

def safe_norm_list(arr):
    return [int(x) for x in arr]

def precision_recall_f1(y_true, y_pred, labels):
    """Compute precision/recall/f1 per class and macro averages (no sklearn)."""
    # labels: list of class ids
    tp = {l: 0 for l in labels}
    fp = {l: 0 for l in labels}
    fn = {l: 0 for l in labels}
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    per = {}
    precisions = []
    recalls = []
    f1s = []
    for l in labels:
        P = tp[l] / (tp[l] + fp[l]) if (tp[l] + fp[l]) > 0 else 0.0
        R = tp[l] / (tp[l] + fn[l]) if (tp[l] + fn[l]) > 0 else 0.0
        F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
        per[l] = {"precision": P, "recall": R, "f1": F, "support": tp[l] + fn[l]}
        precisions.append(P); recalls.append(R); f1s.append(F)
    macro = {
        "precision_macro": float(np.mean(precisions)) if precisions else 0.0,
        "recall_macro": float(np.mean(recalls)) if recalls else 0.0,
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
    }
    return per, macro

class ClassificationEvaluator:
    """
    Evaluator that runs a classification model on images from a CSV.
    CSV must contain an image column (image/filename) and a label column (label/class/name).
    """

    def __init__(
        self,
        model_path: str,
        csv_path: str,
        images_dir: str,
        label_column: Optional[str] = None,   # if None, auto-detected
        labels_csv: Optional[str] = None,     # optional label name->id mapping CSV
        batch_size: int = 16,
    ):
        self.model_path = model_path
        self.csv_path = csv_path
        self.images_dir = images_dir
        self.batch = batch_size

        # load image list (filenames or paths)
        rel_paths = read_split_csv(csv_path)
        self.images = [
            s if os.path.isabs(s := str(p)) else os.path.join(str(images_dir), os.path.basename(s))
            for p in rel_paths
        ]
        self.total = len(self.images)

        # --- resume: collect already-processed image basenames from previous runs ---
        processed = set()
        # assume runs/ is project runs folder (adjust if you use a different root)
        runs_root = os.path.join(os.getcwd(), "runs")
        pattern = os.path.join(runs_root, "*", "results.jsonl")

        for fp in glob.glob(pattern):
            try:
                with open(fp, "r", encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                            img = r.get("image", "")
                            if img:
                                processed.add(os.path.basename(img))
                        except Exception:
                            continue
            except Exception:
                continue

        # filter self.images to keep only not-yet-processed files
        if processed:
            self.images = [p for p in self.images if os.path.basename(p) not in processed]
            self.total = len(self.images)
        # --- end resume snippet ---

        # Load CSV to detect label column and mapping
        import pandas as pd
        df = pd.read_csv(csv_path)
        # detect image column was done in read_split_csv; detect label col:
        possible_label_cols = ["label", "class", "class_name", "name", "category"]
        self.label_col = label_column
        if self.label_col is None:
            for c in df.columns:
                if c.lower() in possible_label_cols:
                    self.label_col = c
                    break
        if self.label_col is None:
            raise ValueError(f"Could not find a label column in CSV. Columns: {list(df.columns)}")

        # build label mapping (name->id) if labels are strings
        labels_raw = df[self.label_col].astype(str).tolist()
        uniq = sorted(list(dict.fromkeys(labels_raw)))  # stable unique
        self.name2id = {name: idx for idx, name in enumerate(uniq)}
        self.id2name = {v:k for k,v in self.name2id.items()}

        # Try to load chosen model with Ultralytics (classification)
        try:
            # ensure task classify if possible
            self.model = YOLO(model_path, task="classify")
        except Exception as e:
            raise RuntimeError(f"Failed to instantiate classification model: {e}")

        # run dir + jsonl
        self.run_dir = ensure_run_dir()
        self.jsonl_path = os.path.join(self.run_dir, "results.jsonl")
        self._jsonl = open(self.jsonl_path, "a", encoding="utf-8")

        # accumulators
        self._processed = 0
        self.y_true = []
        self.y_pred = []
        self.y_score = []  # confidence/prob for predicted class

    def _chunk(self, seq: List[str], n: int):
        for i in range(0, len(seq), n):
            yield seq[i : i + n]

    def run_batches(self, cancel_token: Dict[str, bool]):
        """
        Run inference in batches and yield progress dicts:
            {"processed": int, "total": int, "run_dir": str}
        """
        import os
        for paths in self._chunk(self.images, self.batch):
            if cancel_token.get("stop"):
                break

            imgs_np, valid_paths = [], []
            for pth in paths:
                im = cv2.imread(pth)
                if im is None:
                    continue
                imgs_np.append(im)
                valid_paths.append(pth)

            if not imgs_np:
                self._processed += len(paths)
                yield {"processed": self._processed, "total": self.total, "run_dir": self.run_dir}
                continue

            # predict with ultralytics (classification)
            # returns list of results; each result should include .probs or .boxes for classification
            results = self.model.predict(source=imgs_np, verbose=False, device="cpu")

            for pth, res, im in zip(valid_paths, results, imgs_np):
                # derive predicted class id and score (robust)
                pred_id = None
                pred_score = None

                # Try to fetch probs in a robust way
                probs = getattr(res, "probs", None)

                if probs is not None:
                    try:
                        # torch tensor?
                        try:
                            import torch
                            if isinstance(probs, torch.Tensor):
                                probs = probs.detach().cpu().numpy()
                        except Exception:
                            # torch might not be importable here; ignore
                            pass

                        # numpy array-like (has .numpy())
                        if hasattr(probs, "numpy") and not isinstance(probs, (list, tuple)):
                            try:
                                probs = probs.numpy()
                            except Exception:
                                # fall through
                                pass

                        # has tolist()
                        if hasattr(probs, "tolist") and not isinstance(probs, (list, tuple)):
                            try:
                                probs = probs.tolist()
                            except Exception:
                                pass

                        # finally ensure numpy array if possible
                        if not isinstance(probs, (list, tuple, np.ndarray)):
                            try:
                                probs = list(probs)
                            except Exception:
                                # can't convert
                                probs = None

                        if probs is not None:
                            probs = np.asarray(probs, dtype=float)
                    except Exception:
                        # worst-case fallback: give up on probs
                        probs = None

                # If we have a numeric probs array, compute argmax safely
                # treat .size as attribute (int) if present, otherwise fallback to 0
                if probs is not None and getattr(probs, "size", 0) > 0:
                    # now probs is numpy array -> safe argmax
                    pred_id = int(np.argmax(probs))
                    pred_score = float(np.max(probs))
                else:
                    # fallback: some ultralytics versions expose top1 in res.cls or res.labels
                    try:
                        maybe_cls = getattr(res, "cls", None)
                        if maybe_cls is not None:
                            # maybe_cls could be tensor/array/list
                            if isinstance(maybe_cls, (list, tuple, np.ndarray)):
                                pred_id = int(np.asarray(maybe_cls).ravel()[0])
                            else:
                                try:
                                    pred_id = int(maybe_cls)
                                except Exception:
                                    pred_id = None
                            pred_score = 1.0 if pred_id is not None else None
                    except Exception:
                        pred_id = None
                        pred_score = None

                # Final safety defaults so downstream code doesn't crash
                if pred_id is None:
                    pred_id = 0
                if pred_score is None:
                    pred_score = 0.0

                # map ground-truth label
                # find label from CSV: we rely on read_split_csv order to match images list
                # to get GT, we parse the csv row by filename
                import pandas as pd
                df = pd.read_csv(self.csv_path)  # small cost; fine for sprint1
                img_base = os.path.basename(pth)
                rows = df[df.apply(lambda r: os.path.basename(str(r[df.columns[0]])) == img_base, axis=1)]
                if len(rows) == 0:
                    # fallback: can't find GT, skip
                    gt_id = None
                    gt_name = None
                else:
                    gt_val = str(rows.iloc[0][self.label_col])
                    gt_id = self.name2id.get(gt_val, None)
                    gt_name = gt_val

                # record if gt exists
                if gt_id is not None:
                    self.y_true.append(int(gt_id))
                    self.y_pred.append(int(pred_id))
                    self.y_score.append(float(pred_score) if pred_score is not None else 0.0)

                # write JSONL row for partials
                self._jsonl.write(json.dumps({
                    "image": pth,
                    "gt": gt_name,
                    "pred": {"id": int(pred_id), "score": float(pred_score) if pred_score is not None else None}
                }) + "\n")

            self._processed += len(valid_paths)
            yield {"processed": self._processed, "total": self.total, "run_dir": self.run_dir}

    def summarize(self):
        # compute metrics
        if len(self.y_true) == 0:
            self._jsonl.close()
            return {"accuracy": -1.0, "message": "No GT labels matched; check CSV vs images."}

        total = len(self.y_true)
        correct = sum(1 for t, p in zip(self.y_true, self.y_pred) if t == p)
        accuracy = correct / total

        labels = sorted(set(self.y_true + self.y_pred))
        per, macro = precision_recall_f1(self.y_true, self.y_pred, labels)

        # close jsonl
        self._jsonl.close()

        # pack result
        res = {
            "accuracy": float(accuracy),
            "total": int(total),
            "correct": int(correct),
            "per_class": per,
        }
        res.update(macro)
        return res