"""Fine-tune DistilBERT for fake-news classification (run on a GPU, e.g. free Google Colab).

    python -m fakenews.transformer --epochs 2 --batch 16
    python -m fakenews.transformer --model roberta-base      # try a larger model

Uses the same cleaned data and the same 80/10/10 split (seed 42) as the
baseline, so the two models are compared fairly.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

from .data import load_dataset, prepare, split
from .evaluate import metrics, save_report


def to_hf(df, tokenizer, max_len):
    ds = Dataset.from_pandas(df.rename(columns={"label": "labels"}))
    return ds.map(lambda b: tokenizer(b["content"], truncation=True, max_length=max_len), batched=True, remove_columns=["content"])


def softmax_fake(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True))[:, 1]


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    m = metrics(labels, softmax_fake(logits))
    return {"accuracy": m["accuracy"], "f1_fake": m["f1_fake"], "macro_f1": m["macro_f1"]}


class TransformerClassifier:
    """Load a fine-tuned model directory and predict P(fake) for a list of texts."""

    def __init__(self, model_dir: str, max_len: int = 256, device: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_len = max_len

    @torch.no_grad()
    def predict_fake(self, texts, batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(list(texts[i:i + batch_size]), truncation=True, max_length=self.max_len,
                                 padding=True, return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**enc).logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--sample", type=int, default=0, help="use only N training rows (quick test)")
    ap.add_argument("--out", default="models/distilbert-fakenews")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    tr, va, te = split(prepare(load_dataset(a.data_dir, a.data)))
    if a.sample:
        tr = tr.sample(min(a.sample, len(tr)), random_state=42)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, id2label={0: "REAL", 1: "FAKE"}, label2id={"REAL": 0, "FAKE": 1})

    args = TrainingArguments(
        output_dir=os.path.join(a.out, "checkpoints"),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch * 2,
        learning_rate=a.lr,
        weight_decay=0.01,
        warmup_ratio=0.06,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_fake",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=to_hf(tr, tok, a.max_len), eval_dataset=to_hf(va, tok, a.max_len),
        data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    t0 = time.time()
    trainer.train()
    train_minutes = round((time.time() - t0) / 60, 1)
    trainer.save_model(a.out)
    tok.save_pretrained(a.out)

    pred = trainer.predict(to_hf(te, tok, a.max_len))
    prob = softmax_fake(pred.predictions)
    clf = TransformerClassifier(a.out, a.max_len)
    sample = te["content"].head(64).tolist()
    t0 = time.time()
    clf.predict_fake(sample, batch_size=1)
    latency_ms = (time.time() - t0) / len(sample) * 1000
    m = save_report("distilbert", te, prob, a.reports, extra={
        "model": a.model, "train": len(tr), "val": len(va), "epochs": a.epochs, "max_len": a.max_len,
        "train_minutes": train_minutes, "latency_ms_per_article": round(latency_ms, 1),
        "device": clf.device,
    })
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
