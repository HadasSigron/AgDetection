# nlp_intent.py
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
from dataclasses import dataclass

LABELS = ["WEED_DETECTION","PLANT_DISEASE","FRUIT","UAV_LOW_ALT","ERROR"]

@dataclass
class IntentResult:
    label: str
    confidence: float

class IntentClassifier:
    def __init__(self, model_path: str | Path = "intent_tfidf.joblib", threshold: float = 0.45):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Intent model not found at: {self.model_path}. "
                                    f"Train it with train_intent_tfidf.py")
        self.pipe = joblib.load(self.model_path)
        self.threshold = float(threshold)

    def classify(self, text: str) -> IntentResult:
        probs = self.pipe.predict_proba([text])[0]
        i = int(np.argmax(probs))
        conf = float(probs[i])
        label = LABELS[i] if conf >= self.threshold else "ERROR"
        return IntentResult(label=label, confidence=conf)
