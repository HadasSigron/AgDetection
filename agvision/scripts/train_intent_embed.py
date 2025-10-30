# scripts/train_intent_embed.py
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
import inspect

from sentence_transformers import SentenceTransformer


def load_jsonl(path: Path) -> List[Tuple[str, str]]:
    """Load a JSONL of rows: {"text": "...", "label": "..."} -> [(text, label), ...]."""
    rows: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append((str(obj["text"]), str(obj["label"])))
    return rows


def main() -> None:
    # --- paths ---
    repo_root = Path(__file__).resolve().parents[1]  # agvision/
    data_dir = repo_root / "data" / "nlp"
    data_dir.mkdir(parents=True, exist_ok=True)

    seed_path = data_dir / "intent_seed.jsonl"          # must exist
    out_joblib = data_dir / "intent_embed_lr.joblib"    # classifier artifact (no encoder)

    if not seed_path.exists():
        raise FileNotFoundError(f"Seed file not found: {seed_path.as_posix()}")

    # --- config ---
    encoder_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    random_state = 42

    # --- load data ---
    rows = load_jsonl(seed_path)
    if not rows:
        raise ValueError("Seed dataset is empty. Add examples to intent_seed.jsonl.")

    texts = [t for t, _ in rows]
    labels = [y for _, y in rows]
    label_counts = Counter(labels)
    unique_labels = sorted(label_counts.keys())
    min_count = min(label_counts.values())

    print("[Intent-Embed] Label counts:", dict(label_counts))

    # --- encode texts to sentence embeddings ---
    encoder = SentenceTransformer(encoder_name)
    X = encoder.encode(texts, normalize_embeddings=True)
    y = np.array(labels)

    # --- choose training strategy based on data size/imbalance ---
    can_stratify_split = (min_count >= 2 and len(unique_labels) >= 2 and len(rows) >= 5)
    do_split = can_stratify_split

    if do_split:
        # Safe stratified split
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=random_state, stratify=y
        )
        # Calibration folds cannot exceed the smallest class count
        cv_folds = min(3, min_count)
        use_calibration = cv_folds >= 2
    else:
        # Not enough samples to stratify -> train on all data; skip eval/calibration
        X_tr, y_tr = X, y
        X_te, y_te = None, None
        use_calibration = False
        cv_folds = 0

    # --- train (with or without calibration) ---
    # --- train (with or without calibration) ---


    base = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",  
        solver="lbfgs",
        multi_class="auto"
    )

    if use_calibration:
        print(f"[Intent-Embed] Using calibrated classifier (cv={cv_folds}).")
        # Support both sklearn<1.4 (base_estimator) and sklearn>=1.4 (estimator)
        sig = inspect.signature(CalibratedClassifierCV.__init__)
        if "base_estimator" in sig.parameters:
            clf = CalibratedClassifierCV(base_estimator=base, cv=cv_folds, method="sigmoid")
        else:
            clf = CalibratedClassifierCV(estimator=base, cv=cv_folds, method="sigmoid")
    else:
        print("[Intent-Embed] Using plain LogisticRegression (no calibration).")
        clf = base

    clf.fit(X_tr, y_tr)


    # --- evaluate if we have a test split ---
    if X_te is not None:
        y_proba = clf.predict_proba(X_te)
        y_pred = clf.classes_[np.argmax(y_proba, axis=1)]
        acc = accuracy_score(y_te, y_pred)
        print(f"[Intent-Embed] Accuracy: {acc:.4f}")
        print(classification_report(y_te, y_pred))
    else:
        print("[Intent-Embed] Skipping hold-out evaluation (insufficient samples per class).")
        print("Tip: add ≥2 examples per label to enable stratified split and calibration.")

    # --- persist only the classifier (encoder is loaded by name at runtime) ---
    joblib.dump(clf, out_joblib)
    print(f"[Intent-Embed] Saved classifier to: {out_joblib.as_posix()}")


if __name__ == "__main__":
    main()
