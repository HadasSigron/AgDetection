#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_model_dbg.py

Deep-diagnosis runner to pinpoint where a local HuggingFace model load stops.
- Prints step-by-step progress with explicit flushes.
- Forces offline mode and disables tokenizers parallelism (common Windows hang).
- Verifies that 'sentencepiece' is importable (required for XLM-R).
- Adds faulthandler timed dumps so if something hangs, you'll see *where*.

Usage:
  python verify_model_dbg.py --hf_dir "C:/.../weights/xlmr-nli"
Optional:
  --skip_tokenizer  # if you only want to test model load (bypass tokenizer)
"""
from __future__ import annotations
import os, sys, argparse, pathlib, importlib, traceback, faulthandler

# --- Safety toggles (before importing transformers/tokenizers) ---
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Dump Python traceback every 45s in case of a hang.
faulthandler.enable()
faulthandler.dump_traceback_later(45, repeat=True)

def p(msg: str) -> None:
    """Print with flush so we see progress in PowerShell immediately."""
    print(msg, flush=True)

def check_dep(mod_name: str) -> bool:
    """Try to import a module, print its version if available."""
    p(f"[dep] importing '{mod_name}' ...")
    try:
        m = importlib.import_module(mod_name)
        ver = getattr(m, "__version__", "OK")
        p(f"[dep] '{mod_name}' version: {ver}")
        return True
    except Exception as e:
        p(f"[dep] '{mod_name}' FAILED: {e.__class__.__name__}: {e}")
        return False

def list_dir(d: pathlib.Path) -> None:
    p(f"[ls] Listing files in: {d}")
    for f in sorted(d.iterdir()):
        try:
            size = f.stat().st_size if f.is_file() else 0
            kind = "dir" if f.is_dir() else f"{size} bytes"
            p(f"  - {f.name}  ({kind})")
        except Exception as e:
            p(f"  - {f.name}  <stat failed: {e}>")

def try_load_tokenizer(local_dir: pathlib.Path):
    p("== Step: AutoTokenizer.from_pretrained() ==")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    p("[OK] Tokenizer loaded.")
    return tok

def try_load_model(local_dir: pathlib.Path):
    p("== Step: AutoModel* load attempts ==")
    from transformers import (
        AutoModelForSequenceClassification,
        AutoModelForCausalLM, AutoModelForMaskedLM, AutoModel,
    )
    loaders = [
        ("AutoModelForSequenceClassification", AutoModelForSequenceClassification),
        ("AutoModelForCausalLM", AutoModelForCausalLM),
        ("AutoModelForMaskedLM", AutoModelForMaskedLM),
        ("AutoModel", AutoModel),
    ]
    last_err = None
    for name, cls in loaders:
        p(f"  -> Trying {name} ...")
        try:
            mdl = cls.from_pretrained(local_dir, local_files_only=True)
            p(f"  -> {name} OK")
            mdl.eval()
            return mdl
        except Exception as e:
            p(f"  -> {name} FAILED: {e.__class__.__name__}: {e}")
            last_err = e
    raise RuntimeError(f"All Auto* loaders failed. Last error: {last_err}")

def tiny_forward_text(tok, mdl):
    p("== Step: tiny forward (dummy text) ==")
    import torch
    inputs = tok("Hello offline world!", return_tensors="pt")
    with torch.no_grad():
        out = mdl(**inputs)
    logits = getattr(out, "logits", None)
    last = getattr(out, "last_hidden_state", None)
    if logits is not None:
        p(f"[OK] logits shape: {tuple(logits.shape)}")
    elif last is not None:
        p(f"[OK] last_hidden_state shape: {tuple(last.shape)}")
    else:
        p("[WARN] No logits/last_hidden_state on output; still callable.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_dir", required=True, help="Local HF model directory.")
    ap.add_argument("--skip_tokenizer", action="store_true", help="Bypass tokenizer loading.")
    args = ap.parse_args()

    local_dir = pathlib.Path(args.hf_dir).resolve()
    p(f"HF_DIR: {local_dir}")
    if not local_dir.exists():
        raise FileNotFoundError(local_dir)

    list_dir(local_dir)

    # Dependency checks (common culprits for XLM-R)
    have_tf = check_dep("transformers")
    have_tok = check_dep("tokenizers")
    have_spm = check_dep("sentencepiece")  # REQUIRED for SentencePiece-based tokenizers like XLM-R

    if not (have_tf and have_tok):
        p("[FATAL] Missing 'transformers' or 'tokenizers'. Install them and retry.")
        sys.exit(2)

    # Load tokenizer (unless skipped)
    tok = None
    if not args.skip_tokenizer:
        try:
            tok = try_load_tokenizer(local_dir)
        except Exception as e:
            p(f"[ERR] Tokenizer load raised: {e.__class__.__name__}: {e}")
            p("[HINT] If this is XLM-R, make sure 'sentencepiece' is installed.")
            p("[HINT] You can re-run with --skip_tokenizer to continue debugging the model load itself.")

    # Load model
    try:
        mdl = try_load_model(local_dir)
    except Exception as e:
        p(f"[FATAL] Model load failed: {e.__class__.__name__}: {e}")
        traceback.print_exc()
        sys.exit(3)

    # Tiny forward if tokenizer available
    if tok is not None:
        try:
            tiny_forward_text(tok, mdl)
        except Exception as e:
            p(f"[WARN] Forward pass failed: {e.__class__.__name__}: {e}")

    p("\n=== RESULT ===")
    p("[SUCCESS] Completed without an unexplained exit.")

if __name__ == "__main__":
    main()
