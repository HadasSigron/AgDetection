import os
import time
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
from PIL import Image
import logging

from agvision.core.types.runner_result import ensure_runner_result  # convert & validate

logger = logging.getLogger(__name__)

def ensure_folder(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_mask_png(mask: np.ndarray, path: str):
    Image.fromarray(mask.astype(np.uint8)).save(path)

def make_overlay(image: np.ndarray, mask: np.ndarray, alpha=0.5):
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    img = Image.fromarray(image.astype(np.uint8)).convert("RGBA")
    h, w = mask.shape[:2]
    palette = [
        (0,0,0,0),
        (255,0,0,int(255*alpha)),
        (0,255,0,int(255*alpha)),
        (0,0,255,int(255*alpha)),
        (255,255,0,int(255*alpha)),
    ]
    overlay = Image.new("RGBA", (w,h), (0,0,0,0))
    mask_uint8 = mask.astype(np.uint8)
    for cls in np.unique(mask_uint8):
        if int(cls) == 0:
            continue
        color = palette[int(cls) % len(palette)]
        cls_mask = Image.fromarray((mask_uint8 == cls).astype(np.uint8) * 255)
        color_layer = Image.new("RGBA", (w,h), color)
        overlay.paste(color_layer, (0,0), cls_mask)
    blended = Image.alpha_composite(img, overlay)
    return blended.convert("RGB")

def compute_per_class_iou_and_dice_batch(gt_masks, pred_masks, n_classes: Optional[int]=None):
    assert gt_masks.shape == pred_masks.shape
    if n_classes is None:
        n_classes = int(max(int(gt_masks.max()), int(pred_masks.max())) + 1)
    eps = 1e-7
    per_class_iou = {}
    per_class_dice = {}
    for c in range(n_classes):
        gt_c = (gt_masks == c)
        pred_c = (pred_masks == c)
        inter = int((gt_c & pred_c).sum())
        union = int((gt_c | pred_c).sum())
        gt_sum = int(gt_c.sum())
        pred_sum = int(pred_c.sum())
        iou = 1.0 if union == 0 else inter / (union + eps)
        dice = 1.0 if (gt_sum + pred_sum) == 0 else (2.0 * inter) / (gt_sum + pred_sum + eps)
        per_class_iou[c] = float(iou)
        per_class_dice[c] = float(dice)
    mean_iou = float(np.mean(list(per_class_iou.values())))
    mean_dice = float(np.mean(list(per_class_dice.values())))
    return {"per_class_iou": per_class_iou, "per_class_dice": per_class_dice, "mean_iou": mean_iou, "mean_dice": mean_dice}

def is_cancelled(cancel_token) -> bool:
    if cancel_token is None: return False
    if hasattr(cancel_token, "is_set") and callable(cancel_token.is_set):
        return cancel_token.is_set()
    if hasattr(cancel_token, "cancelled"):
        return bool(getattr(cancel_token, "cancelled"))
    if callable(cancel_token):
        return bool(cancel_token())
    return False

class SegmenterRunner:
    """
    Segmentation runner that matches the shape & behavior of existing runners.
    Usage: runner = SegmenterRunner(); res = runner.run(dataset, config, cancel_token)
    """
    def __init__(self, registry=None):
        self.registry = registry

    def _load_model(self, model_spec, device="cpu"):
        # prefer wrapper with .predict; otherwise try registry.load_model_wrapper if provided
        if hasattr(model_spec, "predict"):
            return model_spec
        if self.registry and hasattr(self.registry, "load_model_wrapper"):
            try:
                wrapper = self.registry.load_model_wrapper(model_spec, device=device)
                if wrapper is not None:
                    return wrapper
            except Exception:
                logger.debug("registry load_model_wrapper failed for %s", model_spec, exc_info=True)
        # fallback: expect model_spec is a callable or path handled elsewhere by project
        raise RuntimeError("Please provide a model wrapper or ensure registry.load_model_wrapper can load model_spec")

    def run(self, dataset, config: Dict[str, Any], cancel_token=None):
        t0 = time.time()
        model_spec = config.get("model")
        device = config.get("device", "cpu")
        batch_size = int(config.get("batch_size", 4))
        output_root = config.get("output_root", "runs/segmentation")
        n_classes = config.get("n_classes", None)

        ts = time.strftime("%Y%m%d-%H%M%S")
        run_dir = os.path.join(output_root, ts)
        preds_dir = os.path.join(run_dir, "predicted_masks")
        overlays_dir = os.path.join(run_dir, "overlays")
        ensure_folder(preds_dir); ensure_folder(overlays_dir)

        model = self._load_model(model_spec, device=device)

        # get dataloader or create generator batching
        if hasattr(dataset, "as_dataloader"):
            dataloader = dataset.as_dataloader(batch_size=batch_size)
        else:
            def gen_batches():
                bimgs, bmasks, bmeta = [], [], []
                for item in dataset:
                    bimgs.append(item["image"])
                    bmasks.append(item["mask"])
                    bmeta.append(item.get("id", None))
                    if len(bimgs) >= batch_size:
                        yield bimgs, bmasks, bmeta
                        bimgs, bmasks, bmeta = [], [], []
                if bimgs:
                    yield bimgs, bmasks, bmeta
            dataloader = gen_batches()

        all_gt, all_pred = [], []
        processed = 0

        for batch in dataloader:
            if is_cancelled(cancel_token):
                logger.info("SegmenterRunner cancelled after %d samples", processed)
                break
            if isinstance(batch, tuple) and len(batch) == 3:
                batch_images, batch_gt, batch_meta = batch
            else:
                items = batch
                batch_images = [it["image"] for it in items]
                batch_gt = [it["mask"] for it in items]
                batch_meta = [it.get("id", i) for i, it in enumerate(items)]

            imgs_np = np.stack([
                (img.astype(np.uint8) if img.ndim == 3 else np.repeat(img[:, :, None], 3, axis=2).astype(np.uint8))
                for img in batch_images
            ], axis=0)

            preds = model.predict(imgs_np)  # expect (B,H,W)
            preds = np.asarray(preds)
            gts = np.stack([m.astype(np.uint8) for m in batch_gt], axis=0)

            all_gt.append(gts); all_pred.append(preds)

            # save artifacts
            for i, meta in enumerate(batch_meta):
                sid = meta if isinstance(meta, (str,int)) else f"sample_{processed + i}"
                pred_path = os.path.join(preds_dir, f"{sid}.png")
                save_mask_png(preds[i], pred_path)
                ov = make_overlay(imgs_np[i], preds[i])
                ov.save(os.path.join(overlays_dir, f"{sid}.jpg"))

            processed += preds.shape[0]

        if len(all_gt) == 0:
            metrics = {"error": "no samples processed"}
            return metrics, artifacts

        gt_arr = np.concatenate(all_gt, axis=0)
        pred_arr = np.concatenate(all_pred, axis=0)

        # prefer core.metrics.segmentation if available in repo
        try:
            from agvision.core.metrics import segmentation as seg_metrics
            compute_fn = getattr(seg_metrics, "compute_segmentation_metrics", None) or getattr(seg_metrics, "evaluate", None)
            if compute_fn:
                metric_res = compute_fn(gt_arr, pred_arr, n_classes=n_classes)
            else:
                metric_res = compute_per_class_iou_and_dice_batch(gt_arr, pred_arr, n_classes=n_classes)
        except Exception:
            metric_res = compute_per_class_iou_and_dice_batch(gt_arr, pred_arr, n_classes=n_classes)

        duration = time.time() - t0
        metrics = {"task": "Segmentation", "n_samples": int(gt_arr.shape[0]), "duration_sec": float(duration), **metric_res}
        artifacts = {"predicted_masks_dir": preds_dir, "overlays_dir": overlays_dir, "run_dir": run_dir}

        return metrics, artifacts
