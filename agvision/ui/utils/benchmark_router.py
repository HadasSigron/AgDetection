# ui/utils/benchmark_router.py
from __future__ import annotations
"""
Semantic benchmark router:
- Ranks candidate benchmarks for a given (task, tab) by similarity to user text.
- Compatible with config entries provided as dict *or* types.SimpleNamespace.
- Reuses the same sentence encoder id as the Intent service (if available).
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


def _gx(obj: Any, key: str, default: Any = None) -> Any:
    """
    Generic accessor that works for dict-like and SimpleNamespace-like items.
    """
    if obj is None:
        return default
    # dict
    if isinstance(obj, dict):
        return obj.get(key, default)
    # objects / SimpleNamespace
    return getattr(obj, key, default)


class BenchmarkRouter:
    """
    Rank benchmarks for (task, tab) by semantic similarity with user text.
    """

    def __init__(
        self,
        encoder_name_or_path: Optional[str],
        benchmarks_cfg: List[Any],  # list of dict or SimpleNamespace
    ) -> None:
        # Load encoder (optional)
        self.available = SentenceTransformer is not None and bool(encoder_name_or_path)
        self.encoder = None
        if self.available:
            try:
                self.encoder = SentenceTransformer(encoder_name_or_path)  # lazy enough
            except Exception:
                self.available = False
                self.encoder = None

        # Normalize items to a common list; keep raw objects but prepare blobs
        self.items: List[Any] = list(benchmarks_cfg or [])
        self._blobs: List[str] = []
        for b in self.items:
            desc = str(_gx(b, "description", "") or "").strip()
            kws = _gx(b, "keywords", []) or []
            if not isinstance(kws, list):
                # guard against a single string
                kws = [str(kws)]
            blob = (desc + " " + " ".join(map(str, kws))).strip()
            self._blobs.append(blob)

        self._embeds: Optional[np.ndarray] = None  # lazy

    # --------------------------------------------------------------

    def _ensure_embeds(self) -> None:
        if self._embeds is not None or not self.available:
            return
        if not self._blobs:
            self._embeds = np.zeros((0, 384), dtype=np.float32)
            return
        vecs = self.encoder.encode(self._blobs, normalize_embeddings=True)
        self._embeds = np.asarray(vecs, dtype=np.float32)

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
        return float(np.dot(a, b) / denom)

    # --------------------------------------------------------------

    def candidates(self, task: str, tab: str) -> List[int]:
        """
        Return indices of benchmarks matching Task+Tab exactly.
        """
        task = (task or "").strip()
        tab = (tab or "").strip()
        idxs: List[int] = []
        for i, b in enumerate(self.items):
            if _gx(b, "task", "") == task and _gx(b, "tab", "") == tab:
                idxs.append(i)
        return idxs

    def rank(self, text: str, task: str, tab: str) -> List[Tuple[str, float]]:
        """
        Rank candidates by (cosine similarity + small keyword boost).
        Returns list of (benchmark_id, score) in descending order.
        """
        cand = self.candidates(task, tab)
        if not cand:
            return []

        # Fallback: no encoder -> return in declaration order with score 0
        if not self.available or not text:
            return [(_gx(self.items[i], "id", f"bench_{i}"), 0.0) for i in cand]

        self._ensure_embeds()
        qv = self.encoder.encode([text], normalize_embeddings=True)
        q = np.asarray(qv[0], dtype=np.float32)

        text_low = text.lower()
        out: List[Tuple[str, float]] = []
        for i in cand:
            bench = self.items[i]
            bid = str(_gx(bench, "id", f"bench_{i}"))
            base = self._embeds[i]
            cos = self._cosine(q, base)

            # Keyword boost (max +0.20)
            kws = _gx(bench, "keywords", []) or []
            if not isinstance(kws, list):
                kws = [str(kws)]
            boost = 0.0
            for kw in kws:
                try:
                    if str(kw).lower() in text_low:
                        boost += 0.05
                except Exception:
                    pass
            boost = min(boost, 0.20)

            out.append((bid, cos + boost))

        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def choose_best(self, text: str, task: str, tab: str) -> Optional[str]:
        ranked = self.rank(text, task, tab)
        return ranked[0][0] if ranked else None
