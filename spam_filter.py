"""
Spam Detection Filter - College ML Project
------------------------------------------
Trains a Naive Bayes + Logistic Regression classifier (TF-IDF features) on the
SMS Spam Collection dataset and lets you classify new messages.

Usage:
    python spam_filter.py train                  # train, evaluate, save model + charts
    python spam_filter.py predict "your text"    # classify one message
    python spam_filter.py interactive            # type messages one by one
"""
import sys
import re
from pathlib import Path

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "sms.tsv"
MODEL_PATH = BASE_DIR / "model" / "spam_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"


def clean_text(text: str) -> str:
    """Lowercase and normalise text (URLs, phone numbers, digits)."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\d{5,}", " longnumber ", text)
    text = re.sub(r"[^a-z0-9£$ ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        sys.exit(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"])
    df = df.dropna().drop_duplicates()
    df["target"] = (df["label"] == "spam").astype(int)  # spam=1, ham=0
    df["clean"] = df["message"].apply(clean_text)
    return df


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", classifier),
    ])


def train():
    df = load_data()
    print(f"Dataset: {len(df)} messages "
          f"({df['target'].sum()} spam, {(df['target'] == 0).sum()} ham)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["target"], test_size=0.2, random_state=42, stratify=df["target"])

    candidates = {
        "Naive Bayes": build_pipeline(MultinomialNB(alpha=0.1)),
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
    }

    results, best_name, best_f1, best_model = [], None, -1, None
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
        }
        results.append(row)
        if row["F1"] > best_f1:
            best_name, best_f1, best_model = name, row["F1"], model

    res_df = pd.DataFrame(results).round(4)
    print("\n=== Model comparison (20% unseen test data) ===")
    print(res_df.to_string(index=False))
    print(f"\nBest model (by F1): {best_name}")

    pred = best_model.predict(X_test)
    print("\n=== Detailed report for best model ===")
    print(classification_report(y_test, pred, target_names=["ham (not spam)", "spam"]))

    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    cm = confusion_matrix(y_test, pred)
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    res_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(
        kind="bar", ylim=(0.8, 1.0), rot=0)
    plt.title("Model Comparison")
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    res_df.to_csv(OUTPUT_DIR / "results.csv", index=False)

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Charts saved in: {OUTPUT_DIR}")


def load_model():
    if not MODEL_PATH.exists():
        sys.exit("No trained model found. Run:  python spam_filter.py train")
    return joblib.load(MODEL_PATH)


def classify(model, message: str):
    cleaned = clean_text(message)
    spam_prob = float(model.predict_proba([cleaned])[0][1])
    label = "SPAM" if spam_prob >= 0.5 else "NOT SPAM (ham)"
    return label, spam_prob


def predict(message: str):
    label, prob = classify(load_model(), message)
    print(f"Message : {message}\nResult  : {label}\nSpam probability: {prob:.2%}")


def interactive():
    model = load_model()
    print("Spam filter ready. Type a message (or 'quit' to exit).")
    while True:
        msg = input("\n> ").strip()
        if msg.lower() in {"quit", "exit", "q"}:
            break
        if not msg:
            continue
        label, prob = classify(model, msg)
        print(f"  -> {label}  (spam probability: {prob:.2%})")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1].lower()
    if cmd == "train":
        train()
    elif cmd == "predict" and len(sys.argv) >= 3:
        predict(" ".join(sys.argv[2:]))
    elif cmd == "interactive":
        interactive()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
