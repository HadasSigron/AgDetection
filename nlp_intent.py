# nlp_intent.py
from __future__ import annotations

"""
Offline intent classification utilities.

This module provides a *pure-local* scikit-learn based intent classifier
that reads a pre-trained pipeline from disk (joblib). No internet calls,
no Hugging Face APIs. It also exposes a tiny training helper so you can
(re)build the joblib model from a small JSONL file when needed.

Files:
- intent_tfidf.joblib           (produced by train_intent_offline.py)
- data/intent_seed.jsonl        (tiny seed set; each line: {"text": "...", "label": "..."})

Usage (in app.py):
    from nlp_intent import load_intent_or_fallback
    clf = load_intent_or_fallback("intent_tfidf.joblib", threshold=0.45)
    label, conf = clf.classify("detect leaf rust")
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import joblib
import numpy as np


@dataclass
class LocalIntentResult:
    """Container for a single intent prediction."""
    label: str
    confidence: float


class LocalIntentClassifier:
    """
    Local-only intent classifier backed by a scikit-learn pipeline.

    The pipeline must:
      • implement predict_proba(texts) -> [[p_class0, p_class1, ...]]
      • expose .classes_ (ordered class labels)
    """

    def __init__(self, model_path: str = "intent_tfidf.joblib", threshold: float = 0.45) -> None:
        # Hard-disable any accidental online usage in case other libs are present.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.pipeline = joblib.load(model_path)  # raises FileNotFoundError if missing
        if not hasattr(self.pipeline, "predict_proba"):
            raise RuntimeError("Pipeline must implement predict_proba().")
        self.labels: List[str] = list(getattr(self.pipeline, "classes_", []))
        self.threshold: float = float(threshold)

    def classify(self, text: str) -> Tuple[str, float]:
        """
        Returns (label, confidence). If confidence < threshold, returns ("ERROR", conf).
        """
        probs: np.ndarray = self.pipeline.predict_proba([text])[0]
        idx: int = int(np.argmax(probs))
        conf: float = float(probs[idx])
        label: str = self.labels[idx] if self.labels else str(idx)
        if conf < self.threshold:
            return ("ERROR", conf)
        return (label, conf)


def load_intent_or_fallback(model_path: str = "intent_tfidf.joblib", threshold: float = 0.45) -> LocalIntentClassifier:
    """
    Helper factory for the UI code. Always returns a *local* classifier; raises if the file is missing.
    """
    return LocalIntentClassifier(model_path=model_path, threshold=threshold)
