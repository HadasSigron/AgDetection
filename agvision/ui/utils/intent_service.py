# ui/utils/intent_service.py
from __future__ import annotations

"""
Production-grade intent service:
- Multilingual sentence encoder (Sentence-Transformers)
- Tag head (LogisticRegression/Calibrated) over embeddings   -> required
- Optional Task head over embeddings                          -> optional
- Optional TF-IDF fallback for Tag when embedding pipeline is missing
- Abstention policy (ERROR) via confidence threshold and top-2 margin
- Single-load model (meant to be constructed once on app startup)

Returned object: IntentPrediction(tag, confidence, meta, task, task_confidence)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import joblib

# Sentence-Transformer is optional at import time (handle environments w/o transformers/torch)
try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


@dataclass
class IntentPrediction:
    """A compact prediction container exposed to the UI."""
    tag: str
    confidence: float
    meta: Dict[str, Any]
    task: Optional[str] = None
    task_confidence: Optional[float] = None


class IntentService:
    """
    High-level text→intent classifier with optional task head and TF-IDF fallback.
    Typical construction is done via `IntentService.load(...)`.
    """
    ERROR_TAG = "ERROR"

    # ----------------------------- lifecycle -----------------------------

    def __init__(
        self,
        encoder: Optional["SentenceTransformer"],
        tag_clf: Optional[Any],
        task_clf: Optional[Any],
        tfidf_clf: Optional[Any],
        confidence_threshold: float,
        top_margin_threshold: float,
    ) -> None:
        self.encoder = encoder
        self.tag_clf = tag_clf
        self.task_clf = task_clf
        self.tfidf_clf = tfidf_clf

        self.threshold = float(confidence_threshold)
        self.margin = float(top_margin_threshold)

        # Service is available if we have at least one way to produce Tag predictions
        self.available: bool = (self.tag_clf is not None) or (self.tfidf_clf is not None)

        # Cache class lists for readability in meta
        self._tag_classes: Optional[List[str]] = None
        self._task_classes: Optional[List[str]] = None

        if self.tag_clf is not None and hasattr(self.tag_clf, "classes_"):
            self._tag_classes = [str(c) for c in list(self.tag_clf.classes_)]
        if self.task_clf is not None and hasattr(self.task_clf, "classes_"):
            self._task_classes = [str(c) for c in list(self.task_clf.classes_)]

    @classmethod
    def load(
        cls,
        embed_model_name_or_path: Optional[str],
        embed_clf_path: str,
        tfidf_clf_path: str = "",
        confidence_threshold: float = 0.55,
        top_margin_threshold: float = 0.07,
        task_clf_path: Optional[str] = None,
    ) -> "IntentService":
        """
        Construct the service from disk artifacts and optional encoder.

        Args:
            embed_model_name_or_path: Sentence-Transformer model id or path (for embeddings).
            embed_clf_path: path to joblib classifier over embeddings (Tag head). REQUIRED for embed path.
            tfidf_clf_path: optional joblib TF-IDF pipeline (Tag fallback when embeddings unavailable).
            confidence_threshold: min probability for top-1 to accept.
            top_margin_threshold: min (p1 - p2) to accept.
            task_clf_path: optional joblib classifier over embeddings (Task head).
        """
        encoder = None
        if SentenceTransformer is not None and embed_model_name_or_path:
            try:
                encoder = SentenceTransformer(embed_model_name_or_path)
            except Exception:
                encoder = None  # keep running; we may have TF-IDF fallback

        tag_clf = None
        p_embed = Path(embed_clf_path) if embed_clf_path else None
        if p_embed and p_embed.exists():
            try:
                tag_clf = joblib.load(str(p_embed))
            except Exception:
                tag_clf = None

        task_clf = None
        if task_clf_path:
            p_task = Path(task_clf_path)
            if p_task.exists():
                try:
                    task_clf = joblib.load(str(p_task))
                except Exception:
                    task_clf = None

        tfidf_clf = None
        p_tfidf = Path(tfidf_clf_path) if tfidf_clf_path else None
        if p_tfidf and p_tfidf.exists():
            try:
                tfidf_clf = joblib.load(str(p_tfidf))
            except Exception:
                tfidf_clf = None

        return cls(
            encoder=encoder,
            tag_clf=tag_clf,
            task_clf=task_clf,
            tfidf_clf=tfidf_clf,
            confidence_threshold=confidence_threshold,
            top_margin_threshold=top_margin_threshold,
        )

    # ----------------------------- utilities -----------------------------

    def _encode(self, text: str) -> Optional[np.ndarray]:
        """Return (1, D) embedding array or None if encoder is not available."""
        if not self.encoder or not text:
            return None
        try:
            vec = self.encoder.encode([text], normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32)
        except Exception:
            return None

    @staticmethod
    def _top2(proba: np.ndarray) -> Tuple[int, float, float, Optional[int]]:
        """
        Given a probability vector, return:
        top_idx, top_prob, second_prob, second_idx
        """
        if proba.size == 0:
            return -1, 0.0, 0.0, None
        order = np.argsort(proba)[::-1]
        top = int(order[0])
        p1 = float(proba[top])
        if proba.size > 1:
            second = int(order[1])
            p2 = float(proba[second])
        else:
            second, p2 = None, 0.0
        return top, p1, p2, second

    # ------------------------------- predict -------------------------------

    def predict(self, text: str) -> IntentPrediction:
        """
        Predict (Tag, Task?) for the given free text with abstention policy.
        Strategy:
          1) Prefer embedding Tag head when available.
          2) Otherwise use TF-IDF Tag fallback.
          3) If neither exists -> ERROR.
          4) If accepted Tag and we have encoder+task_clf -> also predict Task.
        """
        text = (text or "").strip()
        if not self.available or not text:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"reason": "model_unavailable_or_empty"})

        # ---- TAG PREDICTION (primary: embed head; fallback: tfidf) ----
        tag_proba: Optional[np.ndarray] = None
        tag_classes: List[str] = []

        # Try embedding-based tag head
        if self.tag_clf is not None and self.encoder is not None:
            emb = self._encode(text)
            if emb is not None:
                try:
                    tag_proba = self.tag_clf.predict_proba(emb)[0]
                    tag_classes = self._tag_classes or [str(c) for c in list(self.tag_clf.classes_)]
                except Exception:
                    tag_proba = None

        # Fallback: TF-IDF tag head
        if tag_proba is None and self.tfidf_clf is not None:
            try:
                tag_proba = self.tfidf_clf.predict_proba([text])[0]
                tag_classes = [str(c) for c in list(self.tfidf_clf.classes_)]
            except Exception:
                tag_proba = None

        if tag_proba is None:
            # No way to get tag prediction
            return IntentPrediction(self.ERROR_TAG, 0.0, {"reason": "no_tag_head_available"})

        # Decide acceptance (threshold + margin)
        top_idx, p1, p2, _ = self._top2(tag_proba)
        tag = tag_classes[top_idx]
        margin_ok = (p1 - p2) >= self.margin
        if (p1 < self.threshold) or (not margin_ok):
            return IntentPrediction(
                self.ERROR_TAG,
                p1,
                meta={"tag": {"dist": tag_proba.tolist(), "classes": tag_classes}},
            )

        # ---- TASK PREDICTION (optional; requires encoder + task_clf) ----
        task: Optional[str] = None
        task_conf: Optional[float] = None
        task_meta: Dict[str, Any] = {}

        if self.task_clf is not None and self.encoder is not None:
            emb = self._encode(text)
            if emb is not None:
                try:
                    t_proba = self.task_clf.predict_proba(emb)[0]
                    t_classes = self._task_classes or [str(c) for c in list(self.task_clf.classes_)]
                    t_idx, t1, _, _ = self._top2(t_proba)
                    task = str(t_classes[t_idx])
                    task_conf = float(t1)
                    task_meta = {"dist": t_proba.tolist(), "classes": t_classes}
                except Exception:
                    task = None
                    task_conf = None

        # ---- assemble meta and return ----
        meta = {
            "tag": {"dist": tag_proba.tolist(), "classes": tag_classes},
        }
        if task_meta:
            meta["task"] = task_meta

        return IntentPrediction(
            tag=str(tag),
            confidence=float(p1),
            meta=meta,
            task=task,
            task_confidence=task_conf,
        )
