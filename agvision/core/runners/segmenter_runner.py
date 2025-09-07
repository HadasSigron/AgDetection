import os
import time
import numpy as np
from typing import Dict, Any, Tuple, Optional
from PIL import Image
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# helper: safe cancel check (supports Event-like or simple object)
def is_cancelled(cancel_token) -> bool:
    if cancel_token is None:
        return False
    if hasattr(cancel_token, "is_set") and callable(cancel_token.is_set):
        return cancel_token.is_set()
    if hasattr(cancel_token, "cancelled"):
        return bool(getattr(cancel_token, "cancelled"))
    if callable(cancel_token):
        # support passing a function
        return bool(cancel_token())
    return False

def ensure_folder(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_mask_png(mask: np.ndarray, path: str):
    # mask: HxW (int classes) or HxW (binary 0/1)
    im = Image.fromarray(mask.astype(np.uint8))
    im.save(path)

def make_overlay(image: np.ndarray, mask: np.ndarray, alpha=0.5) -> Image.Image:
    """
    image: HxWxC np.uint8
    mask: HxW ints (0..n_classes-1) or binary 0/1
    returns PIL Image
    """
    img = Image.fromarray(image.astype(np.uint8)).convert("RGBA")
    h, w = mask.shape[:2]
    # simple colormap (repeatable)
    palette = [
        (0,0,0,0), # background transparent
        (255,0,0,120),
        (0,255,0,120),
        (0,0,255,120),
        (255,255,0,120),
        (255,0,255,120),
        (0,255,255,120),
    ]
    overlay = Image.new("RGBA", (w, h), (0,0,0,0))
    mask_uint8 = mask.astype(np.uint8)
    # for each class >0 draw a colored mask
    for cls in np.unique(mask_uint8):
        if cls == 0:
            continue
        color = palette[int(cls) % len(palette)]
        # create binary mask
        cls_mask = Image.fromarray((mask_uint8 == cls).astype(np.uint8) * 255)
        color_layer = Image.new("RGBA", (w,h), color)
        overlay.paste(color_layer, (0,0), cls_mask)
    blended = Image.alpha_composite(img, overlay)
    return blended.convert("RGB")

def compute_per_class_iou_and_dice_batch(gt_masks: np.ndarray, pred_masks: np.ndarray, n_classes: Optional[int]=None):
    """
    gt_masks/pred_masks: shape (N, H, W) ints
    returns dict with per-class IoU & Dice and means
    """
    assert gt_masks.shape == pred_masks.shape
    N, H, W = gt_masks.shape
    if n_classes is None:
        n_classes = int(max(gt_masks.max(), pred_masks.max()) + 1)
    eps = 1e-7
    per_class_iou = {}
    per_class_dice = {}
    for c in range(n_classes):
        gt_c = (gt_masks == c)
        pred_c = (pred_masks == c)
        inter = np.logical_and(gt_c, pred_c).sum()
        union = np.logical_or(gt_c, pred_c).sum()
        gt_sum = gt_c.sum()
        pred_sum = pred_c.sum()
        # IoU:
        if union == 0:
            iou = 1.0  # both empty -> perfect
        else:
            iou = inter / (union + eps)
        # Dice:
        denom = gt_sum + pred_sum
        if denom == 0:
            dice = 1.0
        else:
            dice = (2.0 * inter) / (denom + eps)
        per_class_iou[int(c)] = float(iou)
        per_class_dice[int(c)] = float(dice)
    # mean (exclude class 0 background? keep configurable later)
    mean_iou = float(np.mean(list(per_class_iou.values())))
    mean_dice = float(np.mean(list(per_class_dice.values())))
    return {"per_class_iou": per_class_iou, "per_class_dice": per_class_dice, "mean_iou": mean_iou, "mean_dice": mean_dice}

class SegmenterRunner:
    """
    Runner for segmentation tasks.

    Expected config keys:
      - model: path or model wrapper instance (if wrapper provided directly)
      - device: "cpu" / "cuda" / "auto"
      - batch_size: int
      - output_root: base path for runs (defaults to runs/segmentation/... )
      - n_classes: optional
    """
    def __init__(self, registry=None):
        self.registry = registry  # optional model registry/autodetect

    def _load_model(self, model_spec: Any, device: str = "cpu"):
        """
        Accept either:
          - a model wrapper instance (has predict(images)->np.array)
          - a path string: try to load via core.models loaders (preferred)
        """
        # If it's already a wrapper with predict -> use as-is
        if hasattr(model_spec, "predict"):
            return model_spec
        # else attempt to use registry/autodetect loader
        if self.registry:
            wrapper = self.registry.load_model_wrapper(model_spec, device=device)
            if wrapper:
                return wrapper
        # fallback: try torch load - expects wrapper around it
        try:
            import torch
            checkpoint = torch.load(model_spec, map_location=device)
            # user should provide a wrapper class in core/models for real models
            # we'll create a trivial wrapper that expects a 'forward' returning logits/masks
            class TorchWrapper:
                def __init__(self, model):
                    self.model = model
                    self.model.eval()
                def predict(self, images: np.ndarray):
                    # images: list or np array HxWxC uint8 -> convert to tensor
                    with torch.no_grad():
                        # naive preprocessing - users should use real wrappers
                        tensor = torch.from_numpy(images).permute(0,3,1,2).float() / 255.0
                        out = self.model(tensor)  # assume returns logits [B, C, H, W] or [B,1,H,W]
                        if out.ndim == 4:
                            probs = torch.softmax(out, dim=1)
                            preds = torch.argmax(probs, dim=1).cpu().numpy().astype(np.uint8)
                        else:
                            probs = torch.sigmoid(out)
                            preds = (probs > 0.5).cpu().numpy().astype(np.uint8)[:,0]
                        return preds
            return TorchWrapper(checkpoint)
        except Exception as e:
            logger.warning("Could not load model_spec as path: %s", e)
            raise RuntimeError("Model loading failed; please provide model wrapper or registry") from e

    def run(self, dataset, config: Dict[str, Any], cancel_token=None) -> Tuple[Dict, Dict]:
        start = time.time()
        # config defaults
        model_spec = config.get("model")
        device = config.get("device", "cpu")
        batch_size = int(config.get("batch_size", 4))
        output_root = config.get("output_root", "runs/segmentation")
        n_classes = config.get("n_classes", None)

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = os.path.join(output_root, timestamp)
        ensure_folder(out_dir)
        preds_dir = os.path.join(out_dir, "predicted_masks")
        overlay_dir = os.path.join(out_dir, "overlays")
        ensure_folder(preds_dir)
        ensure_folder(overlay_dir)

        # load model
        model = self._load_model(model_spec, device=device)

        # obtain iterable/dataloader from dataset adapter
        if hasattr(dataset, "as_dataloader"):
            dataloader = dataset.as_dataloader(batch_size=batch_size)
        else:
            # dataset is iterable/generator - create simple batching
            def gen_batches():
                batch_images, batch_gt, batch_meta = [], [], []
                for item in dataset:
                    img = item.get("image")
                    mask = item.get("mask")
                    meta = item.get("id", None) or item.get("meta", {})
                    batch_images.append(img)
                    batch_gt.append(mask)
                    batch_meta.append(meta)
                    if len(batch_images) >= batch_size:
                        yield batch_images, batch_gt, batch_meta
                        batch_images, batch_gt, batch_meta = [], [], []
                if batch_images:
                    yield batch_images, batch_gt, batch_meta
            dataloader = gen_batches()

        all_gt = []
        all_pred = []
        artifacts = {"predicted_masks_dir": preds_dir, "overlays_dir": overlay_dir, "run_dir": out_dir}
        processed = 0

        for batch in dataloader:
            if is_cancelled(cancel_token):
                logger.info("Run cancelled after %d samples", processed)
                break
            # unpack depending on generator type
            if isinstance(batch, tuple) and len(batch) == 3:
                batch_images, batch_gt, batch_meta = batch
            else:
                # assume each element is item dict
                items = batch
                batch_images = [it["image"] for it in items]
                batch_gt = [it["mask"] for it in items]
                batch_meta = [it.get("id", idx) for idx, it in enumerate(items)]
            # predict
            # ensure uint8 HxWxC numpy
            imgs_np = np.stack([img.astype(np.uint8) if img.ndim==3 else np.repeat(img[:,:,None],3,axis=2).astype(np.uint8) for img in batch_images], axis=0)
            preds = model.predict(imgs_np)  # expect (B,H,W) ints
            preds = np.asarray(preds)
            gts = np.stack([m.astype(np.uint8) for m in batch_gt], axis=0)
            # append for metrics
            all_gt.append(gts)
            all_pred.append(preds)
            # save artifacts per-sample
            for i, meta in enumerate(batch_meta):
                sample_id = meta if isinstance(meta, (str,int)) else meta.get("id","sample")
                pred_mask = preds[i]
                img = imgs_np[i]
                # save predicted mask png
                pred_path = os.path.join(preds_dir, f"{sample_id}.png")
                save_mask_png(pred_mask, pred_path)
                # overlay
                overlay_img = make_overlay(img, pred_mask)
                overlay_path = os.path.join(overlay_dir, f"{sample_id}.jpg")
                overlay_img.save(overlay_path)
            processed += preds.shape[0]

        # concat
        if len(all_gt) == 0:
            metrics = {"error": "no samples processed"}
            return metrics, artifacts
        gt_arr = np.concatenate(all_gt, axis=0)
        pred_arr = np.concatenate(all_pred, axis=0)
        # compute metrics
        metric_res = compute_per_class_iou_and_dice_batch(gt_arr, pred_arr, n_classes=n_classes)
        duration = time.time() - start
        metrics = {
            "task": "Segmentation",
            "n_samples": int(gt_arr.shape[0]),
            "duration_sec": float(duration),
            **metric_res
        }
        return metrics, artifacts
