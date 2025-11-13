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

REPO_ROOT = Path(__file__).resolve().parents[2]


# Sentence-Transformer is optional at import time (handle environments w/o transformers/torch)
try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

model_name = "all-MiniLM-L6-v2"  # Replace with your model name or path
try:
    encoder = SentenceTransformer(model_name)
    print(f"Successfully loaded embedding model: {model_name}")
except Exception as e:
    print(f"Failed to load embedding model: {e}")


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

        print(f"[DEBUG] IntentService.available: {self.available}")

    @classmethod
    def load(
        cls,
        embed_model_name_or_path: Optional[str] = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        embed_clf_path: str = "",
        tfidf_clf_path: str = "",
        confidence_threshold: float = 0.55,
        top_margin_threshold: float = 0.07,
        task_clf_path: Optional[str] = None,
    ) -> "IntentService":
        print("[DEBUG] Starting IntentService.load...")
        print(f"[DEBUG] embed_model_name_or_path (raw): {embed_model_name_or_path}")

        # 🔹 Force a default encoder if config passed None/empty
        if not embed_model_name_or_path:
            embed_model_name_or_path = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            print(f"[DEBUG] Falling back to default embed model: {embed_model_name_or_path}")

        encoder = None
        if SentenceTransformer is not None and embed_model_name_or_path:
            try:
                print(f"[DEBUG] Attempting to load embedding model: {embed_model_name_or_path}")
                encoder = SentenceTransformer(embed_model_name_or_path)
                print(f"[DEBUG] Successfully loaded embedding model: {embed_model_name_or_path}")
            except Exception as e:
                print(f"[ERROR] Failed to load embedding model: {e}")
                encoder = None  # Fallback to TF-IDF if available


        # ----------------- Resolve paths (with defaults) -----------------
        # If config did not pass a path, fall back to repo-local defaults.
        if not embed_clf_path:
            default_embed = REPO_ROOT / "data" / "nlp" / "intent_embed_lr.joblib"
            embed_clf_path = str(default_embed)
            print(f"[DEBUG] Using default embed_clf_path: {embed_clf_path}")

        if not task_clf_path:
            default_task = REPO_ROOT / "data" / "nlp" / "intent_task_lr.joblib"
            task_clf_path = str(default_task)
            print(f"[DEBUG] Using default task_clf_path: {task_clf_path}")

        # TF-IDF really is optional; only resolve if provided
        if tfidf_clf_path:
            tfidf_clf_path = str(Path(tfidf_clf_path))

        # ----------------- Load tag classifier -----------------
        tag_clf = None
        p_embed = Path(embed_clf_path) if embed_clf_path else None
        if p_embed and p_embed.exists():
            try:
                print(f"[DEBUG] Attempting to load tag classifier from: {p_embed}")
                tag_clf = joblib.load(str(p_embed))
                print(f"[DEBUG] Successfully loaded tag classifier from: {p_embed}")
            except Exception as e:
                print(f"[ERROR] Failed to load tag classifier: {e}")
                tag_clf = None
        else:
            print(f"[WARN] Tag classifier path does not exist: {p_embed}")

        # ----------------- Load task classifier -----------------
        task_clf = None
        p_task = Path(task_clf_path) if task_clf_path else None
        if p_task and p_task.exists():
            try:
                print(f"[DEBUG] Attempting to load task classifier from: {p_task}")
                task_clf = joblib.load(str(p_task))
                print(f"[DEBUG] Successfully loaded task classifier from: {p_task}")
            except Exception as e:
                print(f"[ERROR] Failed to load task classifier: {e}")
                task_clf = None
        else:
            print(f"[WARN] Task classifier path does not exist: {p_task}")

        # ----------------- Load TF-IDF classifier (optional) -----------------
        tfidf_clf = None
        p_tfidf = Path(tfidf_clf_path) if tfidf_clf_path else None
        if p_tfidf and p_tfidf.exists():
            try:
                print(f"[DEBUG] Attempting to load TF-IDF classifier from: {p_tfidf}")
                tfidf_clf = joblib.load(str(p_tfidf))
                print(f"[DEBUG] Successfully loaded TF-IDF classifier from: {p_tfidf}")
            except Exception as e:
                print(f"[ERROR] Failed to load TF-IDF classifier: {e}")
                tfidf_clf = None

        print("[DEBUG] Finished IntentService.load.")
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
            print("[DEBUG] Encoder not available or text is empty.")
            return None
        try:
            print(f"[DEBUG] Encoding text: {text}")
            vec = self.encoder.encode([text], normalize_embeddings=True)
            print(f"[DEBUG] Successfully encoded text. Shape: {vec.shape}")
            return np.asarray(vec, dtype=np.float32)
        except Exception as e:
            print(f"[ERROR] Failed to encode text: {e}")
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
        """
        text = (text or "").strip()
        print(f"[DEBUG] Starting prediction for text: {text}")
        if not self.available or not text:
            print("[DEBUG] Model unavailable or text is empty.")
            return IntentPrediction(self.ERROR_TAG, 0.0, {"reason": "model_unavailable_or_empty"})

        # ---- TAG PREDICTION ----
        tag_proba: Optional[np.ndarray] = None
        tag_classes: List[str] = []

        # Try embedding-based tag head
        if self.tag_clf is not None and self.encoder is not None:
            print("[DEBUG] Using embedding-based tag classifier.")
            emb = self._encode(text)
            if emb is not None:
                try:
                    tag_proba = self.tag_clf.predict_proba(emb)[0]
                    tag_classes = self._tag_classes or [str(c) for c in list(self.tag_clf.classes_)]
                    print(f"[DEBUG] Tag probabilities: {tag_proba}")
                except Exception as e:
                    print(f"[ERROR] Failed to predict tag using embedding-based classifier: {e}")
                    tag_proba = None

        # Fallback: TF-IDF tag head
        if tag_proba is None and self.tfidf_clf is not None:
            print("[DEBUG] Using TF-IDF tag classifier as fallback.")
            try:
                tag_proba = self.tfidf_clf.predict_proba([text])[0]
                tag_classes = [str(c) for c in list(self.tfidf_clf.classes_)]
                print(f"[DEBUG] TF-IDF tag probabilities: {tag_proba}")
            except Exception as e:
                print(f"[ERROR] Failed to predict tag using TF-IDF classifier: {e}")
                tag_proba = None

        if tag_proba is None:
            print("[DEBUG] No tag prediction available.")
            return IntentPrediction(self.ERROR_TAG, 0.0, {"reason": "no_tag_head_available"})

        # Decide acceptance (threshold + margin)
        top_idx, p1, p2, _ = self._top2(tag_proba)
        tag = tag_classes[top_idx]
        margin_ok = (p1 - p2) >= self.margin
        print(f"[DEBUG] Top tag: {tag}, Confidence: {p1}, Margin OK: {margin_ok}")
        if (p1 < self.threshold) or (not margin_ok):
            return IntentPrediction(
                self.ERROR_TAG,
                p1,
                meta={"tag": {"dist": tag_proba.tolist(), "classes": tag_classes}},
            )

        # ---- TASK PREDICTION ----
        task: Optional[str] = None
        task_conf: Optional[float] = None
        if self.task_clf is not None and self.encoder is not None:
            print("[DEBUG] Predicting task.")
            emb = self._encode(text)
            if emb is not None:
                try:
                    t_proba = self.task_clf.predict_proba(emb)[0]
                    t_classes = self._task_classes or [str(c) for c in list(self.task_clf.classes_)]
                    t_idx, t1, _, _ = self._top2(t_proba)
                    task = str(t_classes[t_idx])
                    task_conf = float(t1)
                    print(f"[DEBUG] Task: {task}, Confidence: {task_conf}")
                except Exception as e:
                    print(f"[ERROR] Failed to predict task: {e}")
                    task = None
                    task_conf = None

        return IntentPrediction(
            tag=str(tag),
            confidence=float(p1),
            meta={"tag": {"dist": tag_proba.tolist(), "classes": tag_classes}},
            task=task,
            task_confidence=task_conf,
        )
