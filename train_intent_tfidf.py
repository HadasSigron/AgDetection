from pathlib import Path
import json, argparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import joblib

LABELS = ["WEED_DETECTION","PLANT_DISEASE","FRUIT","UAV_LOW_ALT","ERROR"]
label2id = {l:i for i,l in enumerate(LABELS)}

def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="intent_data/intent_seed.jsonl")
    ap.add_argument("--out", default="intent_tfidf.joblib")
    args = ap.parse_args()

    items = load_jsonl(args.data)
    X = [it["text"] for it in items]
    y = [label2id[it["label"]] for it in items]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)




    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",     # <<< תווי n, לא מילים
            ngram_range=(3, 5),     # חלונות של 3–5 תווים
            min_df=1,
            max_df=0.95,
            lowercase=True
        )),
        ("clf", LogisticRegression(
            max_iter=4000,
            C=3.0,
            class_weight="balanced" # עוזר אם יש חוסר איזון
        ))
    ])


    pipe.fit(Xtr, ytr)
    ypred = pipe.predict(Xte)
    print(classification_report(yte, ypred, target_names=LABELS))

    joblib.dump(pipe, args.out)
    print(f"Saved model to {args.out}")

if __name__ == "__main__":
    main()
