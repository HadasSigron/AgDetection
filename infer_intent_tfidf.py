import joblib, argparse, numpy as np

LABELS = ["WEED_DETECTION","PLANT_DISEASE","FRUIT","UAV_LOW_ALT","ERROR"]

def classify(pipe, text: str, threshold: float = 0.45):
    proba = pipe.predict_proba([text])[0]
    idx = int(np.argmax(proba)); conf = float(proba[idx])
    if conf < threshold:
        return "ERROR", conf
    return LABELS[idx], conf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intent_tfidf.joblib")
    ap.add_argument("--text", required=True)
    ap.add_argument("--threshold", type=float, default=0.45)
    args = ap.parse_args()

    pipe = joblib.load(args.model)
    label, conf = classify(pipe, args.text, args.threshold)
    print(f"{label}\t{conf:.3f}")

if __name__ == "__main__":
    main()
