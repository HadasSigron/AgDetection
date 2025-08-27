#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_model.py

Purpose
-------
Validate a locally downloaded PyTorch model can be loaded and run **fully offline**.

What it checks
--------------
1) File integrity (presence of config and weight files; size > 0).
2) Hugging Face models:
   - Attempts multiple loader families (SequenceClassification, CausalLM, MaskedLM, AutoModel).
   - Uses `local_files_only=True` and respects TRANSFORMERS_OFFLINE.
   - If a tokenizer exists, runs a tiny forward pass on a dummy text.
3) timm + plain PyTorch state_dict models:
   - Creates the specified backbone (e.g., 'resnet18') and loads weights from a .pt/.pth file.
   - Runs a tiny forward pass (dummy image tensor, 224x224).
4) Prints device/dtype, param counts, and basic CUDA info when available.

Usage
-----
# Hugging Face (local dir):
python verify_model.py --hf_dir "C:/models/xlmr-nli"

# timm vision (state_dict path + backbone name):
python verify_model.py --timm_arch "resnet18" --state_dict "C:/models/plant_classifier/weights.pt" --num_classes 2

Environment (optional)
----------------------
# Force offline mode for Transformers:
Windows (PowerShell):  $env:TRANSFORMERS_OFFLINE="1"
Linux/macOS (bash):    export TRANSFORMERS_OFFLINE=1
"""
from __future__ import annotations
import os, sys, json, argparse, pathlib
from typing import Optional

def sizeof_fmt(num: float, suffix="B") -> str:
    """Human-readable file size."""
    for unit in ["","K","M","G","T","P","E","Z"]:
        if abs(num) < 1024.0:
            return f"{num:3.1f} {unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f} Y{suffix}"

def print_header(title: str) -> None:
    print("\n" + "="*80)
    print(title)
    print("="*80)

def check_file(p: pathlib.Path) -> None:
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")
    if p.is_file() and p.stat().st_size <= 0:
        raise ValueError(f"Empty file: {p}")
    if p.is_file():
        print(f"[OK] {p.name:30s} size={sizeof_fmt(p.stat().st_size)}")

def try_hf_load(local_dir: pathlib.Path) -> None:
    """Attempt to load a local HF model using multiple common heads."""
    from transformers import (
        AutoTokenizer, AutoModel,
        AutoModelForSequenceClassification,
        AutoModelForCausalLM, AutoModelForMaskedLM,
    )
    print_header("HuggingFace: structural checks")
    cfg = local_dir / "config.json"
    check_file(cfg)
    has_bin = any((local_dir / n).exists() for n in ("pytorch_model.bin",))
    has_sft = any(p.suffix == ".safetensors" for p in local_dir.glob("*.safetensors"))
    if not (has_bin or has_sft):
        raise FileNotFoundError("Weights not found (neither pytorch_model.bin nor *.safetensors).")

    print("[OK] Found weight files (*.bin or *.safetensors)")
    # Optional tokenizer files
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        print("[OK] Tokenizer loaded")
    except Exception as e:
        print(f"[WARN] No tokenizer loaded ({e.__class__.__name__}: {e})")

    print_header("HuggingFace: model load attempts")
    last_err = None
    model = None
    loaders = [
        ("AutoModelForSequenceClassification", AutoModelForSequenceClassification),
        ("AutoModelForCausalLM", AutoModelForCausalLM),
        ("AutoModelForMaskedLM", AutoModelForMaskedLM),
        ("AutoModel", AutoModel),
    ]
    for name, cls in loaders:
        try:
            print(f"Trying {name} …", end=" ")
            model = cls.from_pretrained(local_dir, local_files_only=True)
            print("✔")
            break
        except Exception as e:
            print(f"✖ ({e.__class__.__name__})")
            last_err = e

    if model is None:
        raise RuntimeError(f"Failed to load HF model via any Auto* loader. Last error: {last_err}")

    model.eval()
    # Summaries
    import torch
    n_params = sum(p.numel() for p in model.parameters())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = next(model.parameters()).dtype
    print_header("HuggingFace: summary")
    print(f"device available: {device}, torch.cuda.is_available()={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA capability: {torch.cuda.get_device_capability(0)}")
    print(f"model dtype:      {dtype}")
    print(f"total parameters: {n_params:,}")

    # Tiny forward (if tokenizer available)
    if tokenizer is not None:
        print_header("HuggingFace: tiny forward pass")
        text = "Hello, this is a quick offline smoke test."
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            _ = model(**inputs)
        print("[OK] Forward pass succeeded on dummy text")

def try_timm_load(arch: str, state_path: pathlib.Path, num_classes: int) -> None:
    """Load a timm model + state_dict and run a tiny forward pass."""
    import torch, timm
    print_header("timm: structural checks")
    check_file(state_path)

    print_header("timm: build architecture")
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    print(f"[OK] Created {arch} (num_classes={num_classes})")

    print_header("timm: load state_dict")
    state = torch.load(state_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)  # strict=False tolerates head-name differences
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    dtype = next(model.parameters()).dtype
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[OK] Weights loaded. dtype={dtype}, params={n_params:,}, device_available={device}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.cuda.get_device_name(0)}")

    print_header("timm: tiny forward pass (1x3x224x224)")
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    print(f"[OK] Forward pass shape: {tuple(y.shape)}")

def main() -> None:
    ap = argparse.ArgumentParser(description="Offline verification for local PyTorch models.")
    ap.add_argument("--hf_dir", type=str, default=None,
                    help="Local directory of a HuggingFace model (contains config.json + weights).")
    ap.add_argument("--timm_arch", type=str, default=None,
                    help="timm backbone name, e.g., resnet18, efficientnet_b0, convnext_tiny, etc.")
    ap.add_argument("--state_dict", type=str, default=None,
                    help="Path to a .pt/.pth file with a state_dict for the timm model.")
    ap.add_argument("--num_classes", type=int, default=1000,
                    help="num_classes for timm head (set to your actual classifier head).")
    args = ap.parse_args()

    if args.hf_dir is None and (args.timm_arch is None or args.state_dict is None):
        ap.error("Specify either --hf_dir OR (--timm_arch AND --state_dict).")

    # HuggingFace branch
    if args.hf_dir:
        hf_dir = pathlib.Path(args.hf_dir).resolve()
        print_header("HuggingFace: path & offline guard")
        print(f"HF local dir: {hf_dir}")
        if not hf_dir.exists():
            raise FileNotFoundError(f"Directory not found: {hf_dir}")
        # Ensure fully offline load attempt:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try_hf_load(hf_dir)

    # timm branch
    if args.timm_arch and args.state_dict:
        try_timm_load(args.timm_arch, pathlib.Path(args.state_dict).resolve(), args.num_classes)

    print_header("RESULT")
    print("[SUCCESS] Model verification completed with no critical errors.")

if __name__ == "__main__":
    main()
