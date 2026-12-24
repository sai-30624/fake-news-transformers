"""Model-agnostic word importance by occlusion.

Remove one word at a time and measure how much the "fake" probability
changes. Works the same for the baseline and the transformer, because it
only needs a function: list[str] -> array of P(fake).
"""
from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

_WORD = re.compile(r"\w+(?:'\w+)?")


def explain(text: str, predict_fake: Callable[[Sequence[str]], np.ndarray], top_k: int = 8, max_words: int = 120) -> dict:
    """Return P(fake) and the words that pushed most towards fake / real."""
    matches = list(_WORD.finditer(text))[:max_words]
    variants = [text[: m.start()] + text[m.end():] for m in matches]
    probs = np.asarray(predict_fake([text] + variants), dtype=float)
    base = float(probs[0])
    scores: dict[str, float] = {}
    for m, p in zip(matches, probs[1:]):
        w = m.group(0).lower()
        delta = base - float(p)  # > 0: the word made it look more fake
        if abs(delta) > abs(scores.get(w, 0.0)):
            scores[w] = delta
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "prob_fake": round(base, 4),
        "label": "FAKE" if base >= 0.5 else "REAL",
        "towards_fake": [(w, round(s, 4)) for w, s in ranked[:top_k] if s > 0],
        "towards_real": [(w, round(s, 4)) for w, s in ranked[::-1][:top_k] if s < 0],
    }


def highlight_html(text: str, result: dict) -> str:
    """Colour words red (towards fake) or green (towards real) for a web page."""
    fake = dict(result["towards_fake"])
    real = dict(result["towards_real"])
    top = max([abs(v) for v in list(fake.values()) + list(real.values())] or [1.0])

    def repl(m):
        w = m.group(0)
        key = w.lower()
        if key in fake:
            a = 0.15 + 0.6 * fake[key] / top
            return f'<span style="background:rgba(217,48,37,{a:.2f})">{w}</span>'
        if key in real:
            a = 0.15 + 0.6 * abs(real[key]) / top
            return f'<span style="background:rgba(30,142,62,{a:.2f})">{w}</span>'
        return w

    return _WORD.sub(repl, text)
