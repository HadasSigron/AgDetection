from __future__ import annotations

from pathlib import Path
from typing import Iterable, Dict, Any
import json
import os
import tempfile
import time


class PredictionsWriter:
    """
    Atomic appending to predictions.json with cross-platform safety.

    This class ensures that predictions are appended to the JSON file safely,
    even if the process crashes mid-write or if antivirus/indexing services
    temporarily lock the file (especially on Windows).

    Behavior
    --------
    • Reads the existing predictions.json (if it exists and is a JSON list).
    • Extends it with new records provided by append_many().
    • Writes to a CLOSED temporary file in the same directory.
    • Calls fsync() to flush data to disk.
    • Atomically replaces the destination file using os.replace().
    • Retries several times on Windows if PermissionError occurs.

    Result: crash- and power-loss-resistant persistence for incremental runs.
    """

    def __init__(self, dst: Path):
        """
        Initialize the writer for the given destination file path.

        If the file does not exist, an empty JSON list '[]' will be created so
        the file is always a valid JSON array.
        """
        self.dst = Path(dst)
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        if not self.dst.exists():
            self.dst.write_text("[]", encoding="utf-8")

    def append_many(self, records: Iterable[Dict[str, Any]]) -> None:
        """
        Append a list of prediction records to predictions.json atomically.

        Parameters
        ----------
        records : Iterable[Dict[str, Any]]
            Iterable of JSON-serializable prediction dictionaries.

        Notes
        -----
        • No-op if 'records' is empty.
        • Existing content is loaded, extended, then written to a temp file and
          atomically replaced to avoid partial writes or file corruption.
        """
        records = list(records)
        if not records:
            return  # nothing to append

        # Load existing predictions safely.
        try:
            existing = json.loads(self.dst.read_text(encoding="utf-8") or "[]")
            if not isinstance(existing, list):
                existing = []
        except Exception:
            existing = []

        # Append new records.
        existing.extend(records)

        # Write to a temporary file first.
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            delete=False,
            dir=self.dst.parent,
            suffix=".json.tmp",
        ) as tf:
            json.dump(existing, tf, ensure_ascii=False, indent=2)
            tf.flush()
            os.fsync(tf.fileno())
            temp_path = Path(tf.name)

        # Try to atomically replace the destination file (with retries).
        last_err: Exception | None = None
        for i in range(10):
            try:
                os.replace(str(temp_path), str(self.dst))
                return
            except PermissionError as e:
                # Windows can temporarily lock files; back off and retry.
                last_err = e
                time.sleep(0.15 * (1.25 ** i))
            except Exception as e:
                last_err = e
                break

        # Cleanup temp file if replacement failed.
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass

        if last_err:
            raise last_err
