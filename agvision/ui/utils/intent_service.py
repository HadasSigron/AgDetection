# ui/utils/intent_service.py
from __future__ import annotations
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Callable

import joblib

try:
    # Preferred robust semantic embeddings (multilingual)
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False


@dataclass
class IntentPrediction:
    """
    Lightweight value object for returning intent predictions.
    """
    tag: str
    confidence: float
    meta: Dict[str, Any]


class IntentService:
    """
    Intent classification service (singleton-like) that loads models once and serves predictions.

    Priority:
      1) Embedding backend: SentenceTransformer encoder + calibrated classifier (e.g., LogisticRegression with CalibratedClassifierCV).
      2) TF-IDF pipeline backend (fallback), a scikit-learn Pipeline with predict_proba.

    Safety:
      - Confidence gating with both absolute threshold and "top-2 margin".
      - Returns "ERROR" tag when low confidence or when no backend is available.
    """
    _instance: Optional["IntentService"] = None
    _lock = threading.Lock()

    ERROR_TAG = "ERROR"

    def __init__(
        self,
        embed_model_name_or_path: Optional[str],
        embed_clf_path: Optional[str],
        tfidf_clf_path: Optional[str],
        confidence_threshold: float = 0.55,
        top_margin_threshold: float = 0.07,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.top_margin_threshold = float(top_margin_threshold)

        # Embedding backend
        self._embed_encoder: Optional["SentenceTransformer"] = None
        self._embed_clf = None

        # TF-IDF fallback
        self._tfidf_clf = None

        # Try to initialize the embedding backend
        if _HAS_ST and embed_model_name_or_path and embed_clf_path and Path(embed_clf_path).exists():
            try:
                self._embed_encoder = SentenceTransformer(embed_model_name_or_path)
                self._embed_clf = joblib.load(embed_clf_path)
            except Exception:
                # Graceful degrade: if either fails, treat as unavailable
                self._embed_encoder = None
                self._embed_clf = None

        # Try to initialize the TF-IDF fallback
        if tfidf_clf_path and Path(tfidf_clf_path).exists():
            try:
                self._tfidf_clf = joblib.load(tfidf_clf_path)
            except Exception:
                self._tfidf_clf = None

    # ---------- lifecycle ----------

    @classmethod
    def load(
        cls,
        embed_model_name_or_path: Optional[str],
        embed_clf_path: Optional[str],
        tfidf_clf_path: Optional[str],
        confidence_threshold: float = 0.55,
        top_margin_threshold: float = 0.07,
    ) -> "IntentService":
        """
        Create or return the singleton instance. This is safe to call multiple times.
        """
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(
                    embed_model_name_or_path=embed_model_name_or_path,
                    embed_clf_path=embed_clf_path,
                    tfidf_clf_path=tfidf_clf_path,
                    confidence_threshold=confidence_threshold,
                    top_margin_threshold=top_margin_threshold,
                )
            return cls._instance

    @property
    def available(self) -> bool:
        """
        True if at least one backend (embedding or TF-IDF) is available.
        """
        if self._embed_encoder is not None and self._embed_clf is not None:
            return True
        if self._tfidf_clf is not None:
            return True
        return False

    # ---------- prediction ----------

    def predict(self, text: str) -> IntentPrediction:
        """
        Public prediction API. Returns ERROR when no backend is available or confidence is low.
        """
        text = (text or "").strip()
        if not text or not self.available:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": None, "reason": "unavailable_or_empty"})

        # Prefer embedding backend for maximum robustness
        try:
            p = self._predict_embed(text)
            if p is not None:
                return p
        except Exception as ex:
            # Do not explode the UI – return ERROR with diagnostic meta
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": "embed", "exception": str(ex)})

        # Fallback to TF-IDF pipeline
        try:
            p = self._predict_tfidf(text)
            if p is not None:
                return p
        except Exception as ex:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": "tfidf", "exception": str(ex)})

        return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": None, "reason": "no_backend_worked"})

    # ---------- backends ----------

    def _predict_embed(self, text: str) -> Optional[IntentPrediction]:
        """
        Predict using embeddings + calibrated classifier. Returns None if backend unavailable.
        """
        if self._embed_encoder is None or self._embed_clf is None:
            return None

        import numpy as np

        # Encode to sentence embeddings (normalize for cosine-like geometry)
        emb = self._embed_encoder.encode([text], normalize_embeddings=True)  # shape: (1, d)
        probs = self._embed_clf.predict_proba(np.asarray(emb))[0]            # shape: (C,)

        classes_ = getattr(self._embed_clf, "classes_", None)
        if classes_ is None:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": "embed", "reason": "no_classes"})

        max_idx = int(np.argmax(probs))
        sorted_probs = np.sort(probs)[::-1]
        top = float(sorted_probs[0])
        second = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
        margin = top - second
        tag = str(classes_[max_idx])
        dist = {str(c): float(p) for c, p in zip(classes_, probs)}

        if top < self.confidence_threshold or margin < self.top_margin_threshold:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": "embed", "margin": margin, "dist": dist})
        return IntentPrediction(tag, top, {"backend": "embed", "margin": margin, "dist": dist})

    def _predict_tfidf(self, text: str) -> Optional[IntentPrediction]:
        """
        Predict using a TF-IDF scikit-learn Pipeline (fallback). Returns None if backend unavailable.
        """
        if self._tfidf_clf is None:
            return None

        import numpy as np

        pipe = self._tfidf_clf
        probs = pipe.predict_proba([text])[0]
        classes_ = getattr(pipe, "classes_", None)
        if classes_ is None:
            # Some pipelines keep classes_ on the last step
            last = getattr(pipe, "steps", [None])[-1]
            estimator = last[1] if last else None
            classes_ = getattr(estimator, "classes_", None)
        if classes_ is None:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": "tfidf", "reason": "no_classes"})

        max_idx = int(np.argmax(probs))
        sorted_probs = np.sort(probs)[::-1]
        top = float(sorted_probs[0])
        second = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
        margin = top - second
        tag = str(classes_[max_idx])
        dist = {str(c): float(p) for c, p in zip(classes_, probs)}

        if top < self.confidence_threshold or margin < self.top_margin_threshold:
            return IntentPrediction(self.ERROR_TAG, 0.0, {"backend": "tfidf", "margin": margin, "dist": dist})
        return IntentPrediction(tag, top, {"backend": "tfidf", "margin": margin, "dist": dist})
