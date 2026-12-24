import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fakenews.baseline import build_pipeline, top_words, train  # noqa: E402
from fakenews.data import clean_text, load_dataset, prepare, split  # noqa: E402
from fakenews.evaluate import metrics  # noqa: E402
from fakenews.explain import explain, highlight_html  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(__file__), "fixtures", "sample_news.csv")


def test_clean_text_removes_source_leaks():
    t = clean_text("WASHINGTON (Reuters) - The bank said rates stay. Featured image via Getty. https://x.co @someone")
    assert "reuters" not in t.lower() and "http" not in t and "@" not in t
    assert t.startswith("The bank said rates stay.")


def test_prepare_dedupes_and_filters():
    df = pd.DataFrame({"title": ["A", "A", "B"], "text": ["same story about the budget today here",
                                                          "same story about the budget today here", "short"], "label": [0, 0, 1]})
    out = prepare(df)
    assert len(out) == 1 and list(out.columns) == ["content", "label"]


def test_split_is_stratified_and_disjoint():
    data = prepare(load_dataset(path=SAMPLE))
    tr, va, te = split(data)
    assert len(tr) + len(va) + len(te) == len(data)
    assert not set(tr.content) & set(te.content)
    assert te.label.nunique() == 2


def test_metrics_values():
    m = metrics([0, 0, 1, 1], [0.1, 0.6, 0.9, 0.4])
    assert m["accuracy"] == 0.5 and m["confusion_matrix"] == [[1, 1], [1, 1]]


def test_baseline_learns_and_cleaning_removes_reuters():
    df = load_dataset(path=SAMPLE)
    raw_model, _ = train(df, clean=False)
    assert "reuters" in top_words(raw_model, 5)["real"]
    model, (_, _, te) = train(df, clean=True)
    assert "reuters" not in model.named_steps["tfidf"].vocabulary_
    assert metrics(te.label, model.predict_proba(te.content)[:, 1])["accuracy"] >= 0.8


def test_explain_finds_driving_word():
    def fake_model(texts):
        return np.array([0.9 if "miracle" in t.lower() else 0.2 for t in texts])
    r = explain("Doctors found a miracle cure in the city", fake_model)
    assert r["label"] == "FAKE" and r["towards_fake"][0][0] == "miracle"
    assert "rgba(217,48,37" in highlight_html("a miracle cure", r)


def test_pipeline_has_bigrams():
    assert build_pipeline().named_steps["tfidf"].ngram_range == (1, 2)
