"""Baseline: TF-IDF + Logistic Regression, plus the leakage experiment.

    python -m fakenews.baseline                 # train on cleaned data, save model + report
    python -m fakenews.baseline --leakage-test  # also train on RAW text to show the "Reuters" shortcut
"""
from __future__ import annotations

import argparse
import json
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import load_dataset, prepare, split
from .evaluate import metrics, save_report


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, min_df=2, sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(max_iter=2000, C=4.0)),
    ])


def top_words(model: Pipeline, k: int = 15) -> dict:
    vocab = model.named_steps["tfidf"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    order = coef.argsort()
    return {"fake": [vocab[i] for i in order[::-1][:k]], "real": [vocab[i] for i in order[:k]]}


def train(df, clean: bool = True, seed: int = 42):
    data = prepare(df, clean=clean)
    tr, va, te = split(data, seed)
    model = build_pipeline()
    model.fit(tr["content"], tr["label"])
    return model, (tr, va, te)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--data", default=None, help="path to a single CSV with text,label")
    ap.add_argument("--out", default="models/baseline.joblib")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--leakage-test", action="store_true")
    a = ap.parse_args()

    df = load_dataset(a.data_dir, a.data)
    model, (tr, va, te) = train(df, clean=True)
    words = top_words(model)
    m = save_report("baseline", te, model.predict_proba(te["content"])[:, 1], a.reports,
                    extra={"model": "TF-IDF + Logistic Regression", "train": len(tr), "val": len(va), "top_words": words})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    joblib.dump(model, a.out)
    print(json.dumps({k: v for k, v in m.items() if k != "top_words"}, indent=2))
    print("Words that push towards FAKE:", ", ".join(words["fake"]))
    print("Words that push towards REAL:", ", ".join(words["real"]))

    if a.leakage_test:
        raw_model, (_, _, raw_te) = train(df, clean=False)
        raw = metrics(raw_te["label"], raw_model.predict_proba(raw_te["content"])[:, 1])
        result = {
            "raw_text": {"accuracy": raw["accuracy"], "f1_fake": raw["f1_fake"], "top_real_words": top_words(raw_model)["real"][:10]},
            "cleaned_text": {"accuracy": m["accuracy"], "f1_fake": m["f1_fake"], "top_real_words": words["real"][:10]},
        }
        with open(os.path.join(a.reports, "leakage_test.json"), "w") as f:
            json.dump(result, f, indent=2)
        print("\nLeakage test (raw vs cleaned):")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
