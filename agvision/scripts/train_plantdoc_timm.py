#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PlantDoc image classification fine-tuning (folder-per-class).
- Uses timm pretrained backbones (e.g., convnext_tiny, efficientnet_b3).
- Strong but realistic augmentations (color/lighting).
- Class-imbalance aware (WeightedRandomSampler).
- Mixed precision on CUDA, cosine LR, early saving of best model.
- Exports ONNX and writes labels.json next to it.
- Designed to run completely outside your app; you only load the final ONNX in the UI.

Usage:
  python train_plantdoc_timm.py --data_root "<root with train/ and val/>" \
      --arch convnext_tiny --imgsz 384 --epochs 30 --bs 32 --lr 3e-4 --export_onnx
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import timm


# ----------------------------- Transforms -------------------------------------


def build_transforms(imgsz: int) -> Tuple[transforms.Compose, transforms.Compose]:
    """Image augmentations suitable for plant leaves/diseases."""
    mean = (0.485, 0.456, 0.406)  # ImageNet stats
    std = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(imgsz, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
        transforms.RandomApply([transforms.RandomAffine(degrees=12, translate=(0.03, 0.03))], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(imgsz * 1.15)),
        transforms.CenterCrop(imgsz),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, val_tf


# ----------------------------- Utils ------------------------------------------


def class_weights_from_counts(counts: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights normalized around 1.0."""
    counts = np.maximum(counts.astype(np.float32), 1.0)
    inv = 1.0 / counts
    return inv / inv.mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Return top-1 accuracy on the provided loader."""
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return float(correct) / max(total, 1)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ----------------------------- Main train -------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser("PlantDoc fine-tuning (timm)")
    ap.add_argument("--data_root", required=True, help="Root folder containing train/ and val/ class subfolders")
    ap.add_argument("--arch", default="convnext_tiny", help="Any timm model with pretrained weights")
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=6, help="Early-stop patience (epochs without val improvement)")
    ap.add_argument("--out", default="runs_finetune/plantdoc_cls", help="Output directory")
    ap.add_argument("--export_onnx", action="store_true", help="Export ONNX after training")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Data
    tf_train, tf_val = build_transforms(args.imgsz)
    ds_train = datasets.ImageFolder(Path(args.data_root) / "train", transform=tf_train)
    ds_val = datasets.ImageFolder(Path(args.data_root) / "val", transform=tf_val)
    num_classes = len(ds_train.classes)
    print(f"[INFO] Classes: {num_classes} → {ds_train.classes[:5]}{'...' if num_classes > 5 else ''}")

    # Sampler for imbalance
    targets = np.array([y for _, y in ds_train], dtype=np.int64)
    bincount = np.bincount(targets, minlength=num_classes)
    w_per_class = class_weights_from_counts(bincount)
    sample_weights = w_per_class[targets]
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    dl_train = DataLoader(ds_train, batch_size=args.bs, sampler=sampler, num_workers=4, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=args.bs, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = timm.create_model(args.arch, pretrained=True, num_classes=num_classes)
    model.to(device)

    # Loss / Optim / Sched
    try:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    except TypeError:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # Train loop
    best_acc, no_improve = 0.0, 0
    best_ckpt = out_dir / "best.pt"
    save_json(ds_train.classes, out_dir / "labels.json")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

        scheduler.step()
        val_acc = evaluate(model, dl_val, device)
        print(f"[E{epoch:03d}] train_loss={running/len(dl_train):.4f}  val_acc={val_acc:.4f}")

        # Save best + early stop
        if val_acc >= best_acc + 1e-6:
            best_acc = val_acc
            no_improve = 0
            torch.save(
                {"arch": args.arch, "imgsz": args.imgsz, "state_dict": model.state_dict(), "classes": ds_train.classes},
                best_ckpt,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[INFO] Early stop: no improvement for {args.patience} epochs.")
                break

    print(f"[INFO] Best val acc: {best_acc:.4f}  |  ckpt: {best_ckpt}  |  time: {time.time()-t0:.1f}s")

    # Export ONNX
    if args.export_onnx:
        onnx_path = out_dir / "plantdoc_cls.onnx"
        dummy = torch.randn(1, 3, args.imgsz, args.imgsz, device=device)
        model.eval()
        # load best weights before export
        if best_ckpt.exists():
            state = torch.load(best_ckpt, map_location="cpu")
            model = timm.create_model(state["arch"], pretrained=False, num_classes=len(state["classes"]))
            model.load_state_dict(state["state_dict"])
            model.to(device).eval()

        torch.onnx.export(
            model,
            dummy,
            onnx_path.as_posix(),
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"[INFO] Exported ONNX → {onnx_path}")
        print(f"[INFO] Class labels JSON → {out_dir/'labels.json'}")


if __name__ == "__main__":
    main()
