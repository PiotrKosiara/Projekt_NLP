"""Dialogue-act baselines and evaluation helpers."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .tokenize import tokenize


INTENTS = ("offer", "request", "inform", "question", "accept", "reject", "other")
LABEL_RE = {
    "offer": re.compile(r"\b(offer|oferuj|oferuję|sprzedam|proponuję|proponuje|deal:|mogę oddać)\b", re.I),
    "request": re.compile(r"\b(please|proszę|prosze|czy możesz|czy mozesz|daj|potrzebuję|potrzebuje|could you)\b", re.I),
    "accept": re.compile(r"\b(accept|accepted|zgoda|akceptuję|akceptuje|biorę|biore|deal|sure|tak,?)\b", re.I),
    "reject": re.compile(r"\b(reject|odrzucam|nie zgadzam|nie przyjmuję|nie przyjmuje|nie przyjmę|nie przyjme|no,?|cannot|nie mogę|nie moge)\b", re.I),
    "question": re.compile(r"\?|\b(czy|ile|how much|do you|would you|czy masz)\b", re.I),
    "inform": re.compile(r"\b(mam|posiadam|właścicielem|właścicielką|owned|own|jestem na|mam gotówki|mam gotowki)\b", re.I),
}


def classify_regex(text: str) -> str:
    """Readable rule baseline; ordered rules resolve overlapping cues."""
    for label in ("reject", "offer", "accept", "request", "question", "inform"):
        if LABEL_RE[label].search(text):
            return label
    return "other"


class TfidfNaiveBayes:
    """Multinomial Naive Bayes with TF-IDF-weighted document features."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.labels: tuple[str, ...] = ()
        self.idf: dict[str, float] = {}
        self.log_prior: dict[str, float] = {}
        self.log_likelihood: dict[str, dict[str, float]] = {}

    def fit(self, examples: list[tuple[str, str]]) -> "TfidfNaiveBayes":
        examples = [(text, label) for text, label in examples if label in INTENTS]
        if not examples:
            raise ValueError("Brak ręcznie oznaczonych przykładów do uczenia.")
        labels = sorted({label for _, label in examples})
        docs = [Counter(tokenize(text)) for text, _ in examples]
        document_frequency: Counter[str] = Counter()
        for doc in docs:
            document_frequency.update(doc.keys())
        n_docs = len(docs)
        self.idf = {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in document_frequency.items()
        }
        class_weights: dict[str, Counter[str]] = {label: Counter() for label in labels}
        class_totals: Counter[str] = Counter()
        class_docs: Counter[str] = Counter()
        for (text, label), counts in zip(examples, docs):
            class_docs[label] += 1
            for term, count in counts.items():
                weight = (1 + math.log(count)) * self.idf.get(term, 0.0)
                class_weights[label][term] += weight
                class_totals[label] += weight
        vocabulary_size = max(1, len(self.idf))
        self.labels = tuple(labels)
        self.log_prior = {
            label: math.log(class_docs[label] / n_docs)
            for label in labels
        }
        self.log_likelihood = {}
        for label in labels:
            denominator = class_totals[label] + self.alpha * vocabulary_size
            self.log_likelihood[label] = {
                term: math.log((class_weights[label][term] + self.alpha) / denominator)
                for term in self.idf
            }
        return self

    def predict(self, text: str) -> str:
        if not self.labels:
            raise ValueError("Klasyfikator nie został nauczony.")
        counts = Counter(tokenize(text))
        if not counts:
            return max(self.labels, key=lambda label: self.log_prior[label])
        scores: dict[str, float] = {}
        for label in self.labels:
            score = self.log_prior[label]
            for term, count in counts.items():
                idf = self.idf.get(term)
                likelihood = self.log_likelihood[label].get(term)
                if idf is not None and likelihood is not None:
                    tf = 1 + math.log(count)
                    score += tf * idf * likelihood
            scores[label] = score
        return max(scores, key=scores.get)


def classification_metrics(gold: list[str], predicted: list[str]) -> dict[str, Any]:
    if len(gold) != len(predicted):
        raise ValueError("Liczba etykiet wzorcowych i przewidzianych musi być taka sama.")
    labels = sorted(set(gold) | set(predicted))
    confusion = {actual: {guess: 0 for guess in labels} for actual in labels}
    for actual, guess in zip(gold, predicted):
        confusion[actual][guess] += 1
    per_class: dict[str, dict[str, float]] = {}
    f1_values = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": float(tp + fn)}
        f1_values.append(f1)
    total = len(gold)
    accuracy = sum(a == b for a, b in zip(gold, predicted)) / total if total else 0.0
    return {
        "count": total,
        "accuracy": accuracy,
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def evaluate_grouped(examples: list[dict[str, str]], test_fraction: float = 0.25) -> dict[str, Any]:
    """Keep whole runs together so messages from the same game cannot leak across splits."""
    labeled = [row for row in examples if row.get("gold_intent") in INTENTS and row.get("message", "").strip()]
    runs = sorted({row.get("run_id", "") for row in labeled})
    if len(runs) < 2:
        return {"error": "Do oceny potrzebne są ręcznie oznaczone wiadomości z co najmniej dwóch różnych przebiegów."}
    test_count = max(1, min(len(runs) - 1, math.ceil(len(runs) * test_fraction)))
    test_runs = set(runs[-test_count:])
    train = [row for row in labeled if row.get("run_id", "") not in test_runs]
    test = [row for row in labeled if row.get("run_id", "") in test_runs]
    if not train or not test:
        return {"error": "Podział według przebiegów nie utworzył zbioru uczącego i testowego."}
    nb = TfidfNaiveBayes().fit([(row["message"], row["gold_intent"]) for row in train])
    gold = [row["gold_intent"] for row in test]
    regex_pred = [classify_regex(row["message"]) for row in test]
    nb_pred = [nb.predict(row["message"]) for row in test]
    return {
        "train_runs": sorted({row.get("run_id", "") for row in train}),
        "test_runs": sorted(test_runs),
        "regex": classification_metrics(gold, regex_pred),
        "tfidf_naive_bayes": classification_metrics(gold, nb_pred),
    }


def read_annotations(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def export_annotations(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = (
        "message_id", "run_id", "round", "turn", "sender_id", "receiver_id",
        "communication_mode", "message", "offer_status", "explicit_amount", "gold_intent",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            output = {key: row.get(key, "") for key in columns}
            output["gold_intent"] = ""
            writer.writerow(output)
