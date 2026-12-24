"""Load, clean and split fake-news datasets.

Supported Kaggle datasets (download them into data/):
  * ISOT Fake News:  data/Fake.csv + data/True.csv
  * WELFake:         data/WELFake_Dataset.csv
  * Any CSV with columns  text, label  (optional: title)   label 1 = fake, 0 = real

Why cleaning matters: in ISOT, almost every real article starts with
"WASHINGTON (Reuters) -". A model can score ~99% just by spotting the word
"Reuters" without understanding anything. `clean_text` removes such
source "give-aways" so the model has to learn from the content.
"""
from __future__ import annotations

import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

LEAK_PATTERNS = [
    r"^[^\n]{0,80}?\((?:reuters|ap|afp)\)\s*[-–—]\s*",  # "WASHINGTON (Reuters) - "
    r"\breuters\b",
    r"21st century wire",
    r"featured image (?:via|from)[^\n]*",
    r"photo by[^\n]*",
    r"getty images",
    r"https?://\S+|www\.\S+",
    r"pic\.twitter\.com/\S+",
    r"@\w+",
]
_LEAK_RE = [re.compile(p, re.IGNORECASE) for p in LEAK_PATTERNS]
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = "" if pd.isna(text) else str(text)
    for rx in _LEAK_RE:
        text = rx.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def load_dataset(data_dir: str = "data", path: str | None = None) -> pd.DataFrame:
    """Return a DataFrame with columns: title, text, label (1 = fake, 0 = real)."""
    if path:
        df = pd.read_csv(path)
    elif os.path.exists(os.path.join(data_dir, "Fake.csv")):
        fake = pd.read_csv(os.path.join(data_dir, "Fake.csv")).assign(label=1)
        real = pd.read_csv(os.path.join(data_dir, "True.csv")).assign(label=0)
        df = pd.concat([fake, real], ignore_index=True)
    elif os.path.exists(os.path.join(data_dir, "WELFake_Dataset.csv")):
        df = pd.read_csv(os.path.join(data_dir, "WELFake_Dataset.csv"))
        # WELFake uses 1 = real, 0 = fake; flip to 1 = fake
        df["label"] = 1 - df["label"]
    else:
        raise FileNotFoundError("No dataset found. See data/README.md for download steps.")
    if "title" not in df:
        df["title"] = ""
    df = df[["title", "text", "label"]].copy()
    df["label"] = df["label"].astype(int)
    return df


def prepare(df: pd.DataFrame, clean: bool = True, max_chars: int = 4000) -> pd.DataFrame:
    """Combine title + text, remove leaks, drop empty rows and duplicates."""
    out = df.copy()
    title = out["title"].fillna("").astype(str)
    body = out["text"].fillna("").astype(str)
    out["content"] = (title + ". " + body).str.slice(0, max_chars)
    if clean:
        out["content"] = out["content"].map(clean_text)
    out = out[out["content"].str.split().str.len() >= 5]
    key = out["content"].str.lower().str.replace(r"\W+", "", regex=True)
    out = out[~key.duplicated()]  # duplicates across splits would inflate the score
    return out[["content", "label"]].reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 80 / 10 / 10 split."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
