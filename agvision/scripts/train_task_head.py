# scripts/train_task_head.py
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import numpy as np, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sentence_transformers import SentenceTransformer

def load_jsonl(p: Path):
    rows=[]
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            if "text" in obj and "task" in obj:
                rows.append((obj["text"], obj["task"]))
    return rows

def main():
    repo = Path(__file__).resolve().parents[1]
    data = repo / "data" / "nlp" / "intent_seed_task.jsonl"   # create this file
    out  = repo / "data" / "nlp" / "intent_task_lr.joblib"
    enc_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    rows = load_jsonl(data)
    assert rows, f"No data in {data} (need objects with 'text' and 'task')."

    X_txt = [t for t,_ in rows]
    y     = np.array([s for _,s in rows])
    print("Label counts:", Counter(y))

    enc = SentenceTransformer(enc_name)
    X = enc.encode(X_txt, normalize_embeddings=True)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    yhat = clf.predict(Xte)
    print("ACC:", accuracy_score(yte, yhat))
    print(classification_report(yte, yhat))
    joblib.dump(clf, out)
    print("Saved:", out.as_posix())

if __name__ == "__main__":
    main()
