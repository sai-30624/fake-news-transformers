"""Shared evaluation: metrics, confusion matrix plot and error analysis."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

LABELS = ["Real", "Fake"]


def metrics(y_true, prob_fake, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    prob_fake = np.asarray(prob_fake)
    y_pred = (prob_fake >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_fake": round(float(p), 4),
        "recall_fake": round(float(r), 4),
        "f1_fake": round(float(f1), 4),
        "macro_f1": round(float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "n": int(len(y_true)),
    }
    if len(set(y_true.tolist())) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, prob_fake)), 4)
    return out


def plot_confusion(cm, title: str, path: str) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_report(name: str, test_df: pd.DataFrame, prob_fake, report_dir: str = "reports", extra: dict | None = None) -> dict:
    """Write metrics JSON, confusion matrix PNG and the 50 most confident mistakes."""
    os.makedirs(report_dir, exist_ok=True)
    m = metrics(test_df["label"], prob_fake)
    if extra:
        m.update(extra)
    with open(os.path.join(report_dir, f"{name}_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    plot_confusion(m["confusion_matrix"], f"{name}: test set", os.path.join(report_dir, f"{name}_confusion.png"))
    err = test_df.assign(prob_fake=np.asarray(prob_fake))
    err["pred"] = (err["prob_fake"] >= 0.5).astype(int)
    err = err[err["pred"] != err["label"]].copy()
    err["confidence"] = np.where(err["pred"] == 1, err["prob_fake"], 1 - err["prob_fake"])
    err.sort_values("confidence", ascending=False).head(50).assign(
        content=lambda d: d["content"].str.slice(0, 300)
    ).to_csv(os.path.join(report_dir, f"{name}_errors.csv"), index=False)
    return m
