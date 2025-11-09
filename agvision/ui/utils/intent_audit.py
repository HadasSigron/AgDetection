# ui/utils/intent_audit.py
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

class IntentAuditLogger:
    """
    Append-only JSONL logger for intent predictions and user verification.
    Writes to: runs/intent_audit/{date}/audit.jsonl
    """
    def __init__(self, repo_root: Optional[Path] = None) -> None:
        root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        date = datetime.now().strftime("%Y-%m-%d")
        self.dir = root / "runs" / "intent_audit" / date
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "audit.jsonl"

    def log(self,
            text: str,
            predicted_tag: str,
            confidence: float,
            mapping_route: Dict[str, Any] | None,
            is_correct: Optional[bool],
            corrected_tag: Optional[str]) -> None:
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "text": text,
            "predicted_tag": predicted_tag,
            "confidence": float(confidence),
            "route": mapping_route or {},
            "is_correct": is_correct,         # True/False/None (if user skipped)
            "corrected_tag": corrected_tag,   # if user corrected
        }
        with self.file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
