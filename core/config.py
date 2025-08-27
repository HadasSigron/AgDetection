# core/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # project root (e.g., P2_app)
DATA = ROOT / "data"
CACHE = DATA / "cache"
SAMPLES = DATA / "samples"
REPORTS = ROOT / "reports"                  # ← added
WEIGHTS = ROOT / "weights"                  # ← added
INTENT_MODEL_DIR = WEIGHTS / "xlmr-nli"     # ← added

DB_PATH = CACHE / "results.sqlite"

BATCH_SIZE = 16
NUM_WORKERS = 2
POLL_MS = 500

for p in (DATA, CACHE, SAMPLES, REPORTS, WEIGHTS):
    p.mkdir(parents=True, exist_ok=True)
