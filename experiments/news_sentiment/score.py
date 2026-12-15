"""Score article text with FinBERT (ProsusAI/finbert).

FinBERT was fine-tuned on Financial PhraseBank, i.e. single sentences from financial
news, so we score sentences (and the headline) one by one and average them, rather
than feeding a whole article. Label order in the model config is
positive / negative / neutral; we always read labels by name.

Model card: https://huggingface.co/ProsusAI/finbert  (weights: CC BY-NC-SA 4.0)
"""
from __future__ import annotations

import re

import numpy as np

MODEL = "ProsusAI/finbert"
LABELS = ("positive", "negative", "neutral")
MAX_FULL_SENTENCES = 40      # cap for full-article text (boilerplate grows after that)

_pipe = None
_cache: dict[str, np.ndarray] = {}


def _pipeline():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import pipeline
        device = "mps" if torch.backends.mps.is_available() else -1
        _pipe = pipeline("text-classification", model=MODEL, top_k=None, device=device)
    return _pipe


def score_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Return an (n, 3) array of [P(positive), P(negative), P(neutral)]."""
    todo = [t for t in dict.fromkeys(texts) if t not in _cache]
    if todo:
        out = _pipeline()(todo, batch_size=batch_size, truncation=True, max_length=512)
        for t, res in zip(todo, out):
            d = {r["label"].lower(): r["score"] for r in res}
            _cache[t] = np.array([d[l] for l in LABELS])
    return np.array([_cache[t] for t in texts]) if texts else np.zeros((0, 3))


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])")


def sentences(text: str) -> list[str]:
    """Split on sentence ends and Tavily's ' [...] ' chunk separators; keep real sentences."""
    text = re.sub(r"\s+", " ", text.replace("[...]", ". "))
    parts = [p.strip(" .") for p in _SENT.split(text)]
    return [p for p in parts if 30 <= len(p) <= 400 and len(p.split()) >= 5]


def article_units(a: dict, variant: str) -> list[str]:
    """Pieces of text scored for one article under each experiment variant."""
    title = [a["title"]] if a["title"] else []
    if variant == "title":
        return title
    if variant == "snippet":
        return title + sentences(a["content"])
    if variant == "full":
        body = sentences(a["raw_content"])[:MAX_FULL_SENTENCES] or sentences(a["content"])
        return title + body
    raise ValueError(variant)


def score_articles(articles: list[dict], variants=("title", "snippet", "full")) -> None:
    """Add per-variant probabilities to each article in place.

    Article probabilities = mean over its units; score = P(pos) - P(neg) in [-1, 1].
    """
    for v in variants:
        units = [article_units(a, v) for a in articles]
        flat = [u for us in units for u in us]
        probs = score_texts(flat)
        i = 0
        for a, us in zip(articles, units):
            p = probs[i:i + len(us)].mean(axis=0) if us else np.array([0, 0, 1.0])
            i += len(us)
            a[f"{v}_pos"], a[f"{v}_neg"], a[f"{v}_neu"] = map(float, p)
            a[f"{v}_score"] = float(p[0] - p[1])
            a[f"{v}_label"] = LABELS[int(p.argmax())]
            a[f"{v}_units"] = len(us)
