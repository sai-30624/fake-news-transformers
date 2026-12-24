"""Classify an article from the command line, with word-level explanation.

    python -m fakenews.predict "Article text ..."                  # uses the transformer if trained
    python -m fakenews.predict --model baseline "Article text ..."
"""
from __future__ import annotations

import argparse
import os

from .data import clean_text
from .explain import explain


def load_predictor(kind: str = "auto", transformer_dir: str = "models/distilbert-fakenews",
                   baseline_path: str = "models/baseline.joblib"):
    """Return (name, function list[str] -> P(fake))."""
    if kind in ("auto", "transformer") and os.path.isdir(transformer_dir):
        from .transformer import TransformerClassifier
        clf = TransformerClassifier(transformer_dir)
        return "distilbert", clf.predict_fake
    if kind == "transformer":
        raise FileNotFoundError(f"{transformer_dir} not found: run python -m fakenews.transformer first")
    import joblib
    model = joblib.load(baseline_path)
    return "baseline", lambda texts: model.predict_proba(list(texts))[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", choices=["auto", "transformer", "baseline"], default="auto")
    a = ap.parse_args()
    name, fn = load_predictor(a.model)
    r = explain(clean_text(a.text), fn)
    print(f"[{name}] {r['label']}  (P(fake) = {r['prob_fake']:.2%})")
    print("Words pushing towards FAKE:", ", ".join(w for w, _ in r["towards_fake"]) or "-")
    print("Words pushing towards REAL:", ", ".join(w for w, _ in r["towards_real"]) or "-")


if __name__ == "__main__":
    main()
