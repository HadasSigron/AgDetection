# download_nli_weights_safe.py
from __future__ import annotations
"""
Safe downloader for Hugging Face model files (no heavy model instantiation).

Why this file?
- Avoids loading the huge "xlm-roberta-large" model into RAM.
- Uses `snapshot_download` to fetch repo files directly to disk.
- Copies/links the exact files the Transformers runtime expects.

Result:
AgDetection/xlmr-nli/
  ├─ config.json
  ├─ tokenizer_config.json
  ├─ special_tokens_map.json
  ├─ sentencepiece.bpe.model
  ├─ pytorch_model.bin
  └─ (possibly) rust_model.ot / tf_model.h5 (if present upstream)

Run:
  (.venv) python download_nli_weights_safe.py
"""

import os
import shutil
from pathlib import Path
from typing import Iterable

from huggingface_hub import snapshot_download, hf_hub_url
from transformers.utils import logging as tx_logging

# -----------------------------------------------------------------------------
# Settings
# -----------------------------------------------------------------------------
MODEL_ID   = "joeddav/xlm-roberta-large-xnli"
TARGET_DIR = Path(__file__).with_name("xlmr-nli")  # AgDetection/xlmr-nli

# Files we actually care about for Transformers "from_pretrained(local_folder)"
REQUIRED_PATTERNS: Iterable[str] = (
    "config.json",
    "pytorch_model.bin",                 # main weights (PyTorch)
    "rust_model.ot",                     # optional (Rust/Onnx), ignore if missing
    "tf_model.h5",                       # optional (TF), ignore if missing
    "tokenizer.json",                    # optional; not all repos have it
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",           # XLM-R uses SentencePiece
    "added_tokens.json",                 # optional
    "chat_template.jinja",               # optional
)

# Optional: reduce console noise but keep INFO from hf-hub when useful
tx_logging.set_verbosity_info()

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def bytes_to_gb(n: int) -> float:
    return round(n / (1024**3), 2)

def free_disk_space(path: Path) -> int:
    """Return free disk space in bytes for the drive containing 'path'."""
    total, used, free = shutil.disk_usage(str(path))
    return free

def main() -> None:
    print(f"[INFO] CWD: {Path.cwd()}")
    print(f"[INFO] Saving to: {TARGET_DIR.resolve()}")
    ensure_dir(TARGET_DIR)
    print("[OK] mkdir")

    # -------------------------------------------------------------------------
    # Safety check: free disk space (model ~1.4–1.6 GB incl. tokenizer & config)
    # -------------------------------------------------------------------------
    free_bytes = free_disk_space(TARGET_DIR)
    print(f"[INFO] Free disk space: ~{bytes_to_gb(free_bytes)} GB")
    if free_bytes < 3 * 1024**3:  # 3 GB safety margin
        print("[WARN] Low disk space. Download may fail. Consider freeing space.")

    # -------------------------------------------------------------------------
    # Download all relevant files into a *local snapshot* folder in cache
    #  - resume_download=True handles partial downloads
    #  - allow_patterns filters only files we need
    # -------------------------------------------------------------------------
    print(f"[INFO] Downloading snapshot of {MODEL_ID} ...")
    snapshot_path = snapshot_download(
        repo_id=MODEL_ID,
        allow_patterns=list(REQUIRED_PATTERNS),  # keep it lean
        resume_download=True,
        local_files_only=False,                  # ensure we fetch if not cached
        max_workers=4,                           # parallel chunks
    )
    print(f"[OK] Snapshot at: {snapshot_path}")

    # -------------------------------------------------------------------------
    # Copy files from the snapshot directory to TARGET_DIR
    # Note: On Windows without Developer Mode, hf-hub uses "degraded" (no symlinks),
    # so snapshot files are regular files. We still copy to be explicit.
    # -------------------------------------------------------------------------
    found_any = False
    for pattern in REQUIRED_PATTERNS:
        src = Path(snapshot_path) / pattern
        if src.exists():
            dst = TARGET_DIR / src.name
            # Copy only if different or missing
            if (not dst.exists()) or (src.stat().st_size != dst.stat().st_size):
                shutil.copy2(src, dst)
            print(f"[OK] file ready: {dst.name} ({src.stat().st_size/1e6:.1f} MB)")
            found_any = True
        else:
            # Optional files may not exist; it's fine.
            print(f"[INFO] not present in repo: {pattern}")

    if not found_any:
        raise RuntimeError("No required files were found. Check network/cache/permissions.")

    # -------------------------------------------------------------------------
    # List final files
    # -------------------------------------------------------------------------
    print("\n[DONE] Saved files in xlmr-nli:")
    for f in sorted(TARGET_DIR.glob("*")):
        print(f" - {f.name} ({f.stat().st_size/1e6:.1f} MB)")

    print("\n[HINT] You can now load from the local folder, e.g.:")
    print("  from transformers import AutoTokenizer, AutoModelForSequenceClassification")
    print(f"  tok   = AutoTokenizer.from_pretrained(r'{TARGET_DIR}')")
    print(f"  model = AutoModelForSequenceClassification.from_pretrained(r'{TARGET_DIR}')")

if __name__ == "__main__":
    # Optional: calm noisy symlink warning on Windows
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
