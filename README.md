# Fake News Detection with Transformers

Fine-tunes a **DistilBERT** transformer to classify news articles as **REAL** or **FAKE**, compares it with a
TF-IDF + Logistic Regression baseline, and shows **which words drove each decision**.

The project is built as an engineering system, not just a demo: it uses a clean, de-duplicated dataset, a fair
comparison on the same split, a test for data leakage, error analysis, an API and a web page.

## Why this project is different: the leakage test

Many fake-news projects online report 99% accuracy. On the popular ISOT dataset, almost every *real* article
starts with `WASHINGTON (Reuters) -`, so a model can learn "contains Reuters = real" and score very high
without understanding the news at all.

This project:
1. **Removes source give-aways** (`(Reuters)` datelines, "Featured image via…", photo credits, URLs, @handles).
2. **Removes duplicate articles** before splitting, so the same story can't appear in both train and test.
3. **Measures the leak**: `python -m fakenews.baseline --leakage-test` trains on raw vs. cleaned text and lists the top
   "real news" words in each. On raw text, `reuters` comes out as the number-one signal.

## Pipeline

| Stage | What happens | File |
| --- | --- | --- |
| 1. Data | Load ISOT / WELFake, join title + text | `src/fakenews/data.py` |
| 2. Cleaning | Remove leak patterns, short texts and duplicates | `data.py` → `clean_text`, `prepare` |
| 3. Split | Stratified 80 / 10 / 10, seed 42 (same for both models) | `data.py` → `split` |
| 4. Baseline | TF-IDF (1–2 grams, 50K features) + Logistic Regression | `src/fakenews/baseline.py` |
| 5. Transformer | Fine-tune `distilbert-base-uncased`, max 256 tokens, early stopping on F1 | `src/fakenews/transformer.py` |
| 6. Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, 50 most confident errors | `src/fakenews/evaluate.py` |
| 7. Explanation | Word occlusion: remove each word and measure the change in P(fake) | `src/fakenews/explain.py` |
| 8. Serving | FastAPI with a web page that highlights words red (fake) / green (real) | `api/main.py` |

## Results

Run the Colab notebook, then fill this table from `reports/*_metrics.json`:

| Model | Accuracy | F1 (fake) | Macro F1 | ROC-AUC | Latency per article |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | | | | | |
| DistilBERT (fine-tuned) | | | | | |

| Leakage test (baseline) | Accuracy | Top "real" word |
| --- | --- | --- |
| Raw text | | |
| Cleaned text | | |

## Run it

**Train (free GPU):** open `notebooks/train_on_colab.ipynb` in Google Colab, select a T4 GPU and run all cells.

**Locally:**
```bash
pip install -r requirements.txt
export PYTHONPATH=src                         # Windows PowerShell: $env:PYTHONPATH="src"
# put Fake.csv + True.csv in data/  (see data/README.md)

python -m fakenews.baseline --leakage-test    # baseline + leakage test (CPU, ~1 min)
python -m fakenews.transformer --epochs 2     # fine-tune DistilBERT (GPU recommended)
python -m fakenews.predict "Paste an article here"
uvicorn api.main:app --reload                 # web page at http://127.0.0.1:8000
python -m pytest -q
```

### API

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "BREAKING!!! Insiders reveal the ministry is hiding a miracle cure. Share before it is deleted!"}'
```
Returns `label`, `prob_fake`, `towards_fake` / `towards_real` words, `highlighted_html` and `latency_ms`.

## Project structure

```
src/fakenews/   data.py · baseline.py · transformer.py · evaluate.py · explain.py · predict.py
api/main.py     FastAPI service + web page
notebooks/      train_on_colab.ipynb
tests/          pytest suite (uses a small synthetic sample in tests/fixtures)
reports/        metrics JSON, confusion matrices, error CSVs (created by training)
```

## Limitations

- The model learns the *style* of fake news in its training data. It does not check facts against other sources, so
  it can be fooled by well-written false articles.
- ISOT and WELFake are mostly US political news from 2015–2018; performance on Indian or recent news will be lower.
- Next steps: test on a second dataset it has never seen (train on ISOT, test on WELFake), add Indian news, and
  add claim retrieval (RAG) to check facts against trusted sources.

## Author

K Sri Sai Ram Reddy · [GitHub @sai-30624](https://github.com/sai-30624)
