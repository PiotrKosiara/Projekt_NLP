"""A small add-one-smoothed bigram language model for coursework analysis."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .tokenize import tokenize


class AddOneBigramModel:
    def __init__(self):
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[tuple[str, str]] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, texts: list[str]) -> "AddOneBigramModel":
        for text in texts:
            words = ["<s>", *tokenize(text), "</s>"]
            self.unigrams.update(words[:-1])
            self.bigrams.update(zip(words[:-1], words[1:]))
            self.vocabulary.update(words)
        self.vocabulary.add("<unk>")
        return self

    def perplexity(self, texts: list[str]) -> float:
        if not self.vocabulary:
            return 0.0
        vocab_size = len(self.vocabulary)
        log_probability = 0.0
        predicted_tokens = 0
        for text in texts:
            words = ["<s>", *tokenize(text), "</s>"]
            for previous, word in zip(words[:-1], words[1:]):
                previous = previous if previous in self.vocabulary else "<unk>"
                word = word if word in self.vocabulary else "<unk>"
                count = self.bigrams[(previous, word)]
                denominator = self.unigrams[previous] + vocab_size
                probability = (count + 1) / denominator
                log_probability += math.log(probability)
                predicted_tokens += 1
        return math.exp(-log_probability / predicted_tokens) if predicted_tokens else 0.0


def evaluate_bigram_model(rows: list[dict[str, Any]], test_fraction: float = 0.25) -> dict[str, Any]:
    labeled_runs = sorted({str(row.get("run_id", "")) for row in rows if row.get("message", "").strip()})
    if len(labeled_runs) < 2:
        return {"error": "Model bigramowy wymaga wiadomości z co najmniej dwóch przebiegów, aby oddzielić trening od testu."}
    test_count = max(1, min(len(labeled_runs) - 1, math.ceil(len(labeled_runs) * test_fraction)))
    test_runs = set(labeled_runs[-test_count:])
    train_rows = [row for row in rows if str(row.get("run_id", "")) not in test_runs and row.get("message", "").strip()]
    test_rows = [row for row in rows if str(row.get("run_id", "")) in test_runs and row.get("message", "").strip()]
    model = AddOneBigramModel().fit([str(row["message"]) for row in train_rows])
    by_mode: dict[str, dict[str, float | int]] = {}
    for mode in sorted({str(row.get("communication_mode", "")) for row in test_rows}):
        texts = [str(row["message"]) for row in test_rows if str(row.get("communication_mode", "")) == mode]
        by_mode[mode] = {"messages": len(texts), "perplexity": model.perplexity(texts)}
    return {
        "smoothing": "Laplace/add-one",
        "train_runs": sorted({str(row.get("run_id", "")) for row in train_rows}),
        "test_runs": sorted(test_runs),
        "vocabulary_size": len(model.vocabulary),
        "perplexity_by_mode": by_mode,
        "interpretation": "Niższa perplexity oznacza, że bigramy modelu lepiej przewidują tekst testowy; porównuj tylko przy podobnym rozmiarze i stylu korpusu.",
    }
