# core/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # תיקיית הפרויקט (P2_app)
DATA = ROOT / "data"
CACHE = DATA / "cache"
SAMPLES = DATA / "samples"                   # ← זה הקבוע שחסר

DB_PATH = CACHE / "results.sqlite"

BATCH_SIZE = 16
NUM_WORKERS = 2
POLL_MS = 500

for p in (DATA, CACHE, SAMPLES):
    p.mkdir(parents=True, exist_ok=True)
