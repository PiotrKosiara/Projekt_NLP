"""Exploratory lexical-alignment analysis for natural-language game replays."""

from __future__ import annotations

import csv
import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from ..board import BOARD
from .tokenize import tokenize


STOPWORDS = {
    # English
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "of", "to", "in", "on",
    "at", "by", "for", "from", "with", "as", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "have", "has", "had", "will", "would", "can", "could",
    "should", "it", "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "me", "my", "your", "his", "her", "our", "their", "them", "there", "here",
    # Polish. Negation words are deliberately retained because they can change an utterance's intent.
    "a", "i", "oraz", "lub", "ale", "że", "to", "ten", "ta", "te", "tego", "tej", "tym",
    "w", "we", "na", "do", "od", "z", "ze", "za", "pod", "nad", "przy", "dla", "o", "po",
    "jest", "są", "był", "była", "było", "będzie", "być", "mam", "masz", "ma", "mamy", "mają",
    "się", "ja", "ty", "on", "ona", "ono", "my", "wy", "oni", "one", "mnie", "cię", "ciebie",
    "mój", "moja", "moje", "twój", "twoja", "twoje", "jego", "jej", "nasz", "nasza", "nasze",
    "ich", "mi", "ci", "mu", "jej", "nam", "wam", "który", "która", "które", "jak", "czy",
}
NUMBER_TOKEN = re.compile(r"^\d+(?:[.,]\d+)?$")
CURRENCY_TOKENS = {"usd", "dollar", "dollars", "pln", "zł", "zl", "bucks", "cash"}


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"true", "1", "yes", "tak"}


def _turn_number(row: dict[str, Any]) -> int:
    try:
        return int(row.get("turn", 0))
    except (TypeError, ValueError):
        return 0


def _natural_message(row: dict[str, Any]) -> bool:
    return (
        str(row.get("communication_mode", "")) == "natural"
        and not _is_true(row.get("fallback_text", False))
        and bool(str(row.get("message", "")).strip())
        and bool(row.get("sender_id"))
        and bool(row.get("receiver_id"))
    )


def pair_direct_replies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair A→B with the first later B→A message before another A→B message."""
    by_run: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        if _natural_message(row):
            by_run[str(row.get("run_id", ""))].append((index, row))

    pairs: list[dict[str, Any]] = []
    for run_id, indexed_rows in by_run.items():
        ordered = sorted(indexed_rows, key=lambda item: (_turn_number(item[1]), item[0]))
        messages = [row for _, row in ordered]
        used_replies: set[str] = set()
        for i, incoming in enumerate(messages):
            sender = str(incoming["sender_id"])
            responder = str(incoming["receiver_id"])
            incoming_id = str(incoming.get("message_id", f"{run_id}:{i}"))
            reply = None
            for candidate in messages[i + 1 :]:
                candidate_id = str(candidate.get("message_id", ""))
                if candidate["sender_id"] == sender and candidate["receiver_id"] == responder:
                    # A newer message supersedes this one as the most recent direct prompt.
                    break
                if candidate["sender_id"] == responder and candidate["receiver_id"] == sender:
                    if candidate_id not in used_replies:
                        reply = candidate
                        used_replies.add(candidate_id)
                    break
            if reply is None:
                continue
            pairs.append(
                {
                    "run_id": run_id,
                    "incoming_id": incoming_id,
                    "reply_id": str(reply.get("message_id", "")),
                    "sender_id": sender,
                    "responder_id": responder,
                    "incoming_turn": _turn_number(incoming),
                    "reply_turn": _turn_number(reply),
                    "incoming_text": str(incoming.get("message", "")),
                    "reply_text": str(reply.get("message", "")),
                    "incoming_offer_id": incoming.get("offer_id", "") or "",
                    "incoming_offer_status": incoming.get("offer_status", "") or "",
                    "incoming_offer_property": incoming.get("offer_property_name", "") or "",
                    "incoming_offer_price": incoming.get("offer_price", "") or "",
                    "reply_offer_id": reply.get("offer_id", "") or "",
                    "reply_offer_status": reply.get("offer_status", "") or "",
                }
            )
    return pairs


def _property_tokens() -> set[str]:
    values: set[str] = set()
    for space in BOARD:
        if space.kind not in {"property", "station", "utility"}:
            continue
        values.update(tokenize(space.name))
        values.update(tokenize(space.space_id.replace("_", " ")))
    return values


PROPERTY_TOKENS = _property_tokens()


def _tokens(text: str, mask_game_terms: bool) -> list[str]:
    result = []
    for token in tokenize(text):
        if token in STOPWORDS:
            continue
        if mask_game_terms and (
            token in PROPERTY_TOKENS
            or token in CURRENCY_TOKENS
            or NUMBER_TOKEN.fullmatch(token)
        ):
            continue
        result.append(token)
    return result


def _tfidf_vectors(documents: list[list[str]]) -> list[dict[str, float]]:
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    count_documents = len(documents)
    vectors: list[dict[str, float]] = []
    for document in documents:
        frequencies = Counter(document)
        vector = {
            term: (1.0 + math.log(count))
            * (math.log((1.0 + count_documents) / (1.0 + document_frequency[term])) + 1.0)
            for term, count in frequencies.items()
        }
        vectors.append(vector)
    return vectors


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(weight * right.get(term, 0.0) for term, weight in left.items())
    left_norm = math.sqrt(sum(weight * weight for weight in left.values()))
    right_norm = math.sqrt(sum(weight * weight for weight in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def _median_or_none(values: list[float]) -> float | None:
    return float(median(values)) if values else None


def analyze_lexical_alignment(
    rows: list[dict[str, Any]],
    permutations: int = 1000,
) -> dict[str, Any]:
    """Score real direct replies and compare them with within-responder shuffles."""
    natural_rows = [row for row in rows if _natural_message(row)]
    if not natural_rows:
        return {
            "error": "Ten przebieg nie zawiera wiadomości w języku naturalnym bez tekstów zastępczych.",
            "pair_count": 0,
            "pairs": [],
        }
    run_ids = {str(row.get("run_id", "")) for row in natural_rows}
    if len(run_ids) > 1:
        return {
            "error": "Analizuj jeden przebieg naraz, aby nie łączyć wiadomości z różnych symulacji.",
            "natural_message_count": len(natural_rows),
            "pair_count": 0,
            "pairs": [],
        }

    pairs = pair_direct_replies(natural_rows)
    if not pairs:
        return {
            "error": "Nie znaleziono jednoznacznych par A→B i późniejszej odpowiedzi B→A.",
            "natural_message_count": len(natural_rows),
            "pair_count": 0,
            "pairs": [],
        }

    run_id = str(pairs[0].get("run_id", ""))
    row_by_id = {str(row.get("message_id", "")): row for row in natural_rows}
    texts = [str(row.get("message", "")) for row in natural_rows]
    full_vectors = _tfidf_vectors([_tokens(text, mask_game_terms=False) for text in texts])
    masked_vectors = _tfidf_vectors([_tokens(text, mask_game_terms=True) for text in texts])
    vector_by_id: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    for row, full, masked in zip(natural_rows, full_vectors, masked_vectors):
        message_id = str(row.get("message_id", ""))
        vector_by_id[message_id] = (full, masked)

    for pair in pairs:
        incoming_full, incoming_masked = vector_by_id[pair["incoming_id"]]
        reply_full, reply_masked = vector_by_id[pair["reply_id"]]
        pair["similarity_full"] = _cosine(incoming_full, reply_full)
        pair["similarity_masked"] = _cosine(incoming_masked, reply_masked)
        pair["incoming_model_generated"] = _is_true(row_by_id[pair["incoming_id"]].get("generated_by_model", False))
        pair["reply_model_generated"] = _is_true(row_by_id[pair["reply_id"]].get("generated_by_model", False))

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        groups[pair["responder_id"]].append(pair)
    eligible_groups = {agent: group for agent, group in groups.items() if len(group) >= 2}
    eligible_pairs = [pair for group in eligible_groups.values() for pair in group]

    iterations = max(0, int(permutations)) if eligible_groups else 0
    seed = int.from_bytes(hashlib.sha256(run_id.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    null_full: list[float] = []
    null_masked: list[float] = []
    per_agent_null: dict[str, dict[str, list[float]]] = {
        agent: {"full": [], "masked": []} for agent in eligible_groups
    }
    for _ in range(iterations):
        shuffled_full: list[float] = []
        shuffled_masked: list[float] = []
        for agent, group in eligible_groups.items():
            shuffled_replies = list(group)
            rng.shuffle(shuffled_replies)
            agent_full: list[float] = []
            agent_masked: list[float] = []
            for incoming_pair, reply_pair in zip(group, shuffled_replies):
                input_vectors = vector_by_id[incoming_pair["incoming_id"]]
                reply_vectors = vector_by_id[reply_pair["reply_id"]]
                agent_full.append(_cosine(input_vectors[0], reply_vectors[0]))
                agent_masked.append(_cosine(input_vectors[1], reply_vectors[1]))
            shuffled_full.extend(agent_full)
            shuffled_masked.extend(agent_masked)
            per_agent_null[agent]["full"].append(float(median(agent_full)))
            per_agent_null[agent]["masked"].append(float(median(agent_masked)))
        if shuffled_full:
            null_full.append(float(median(shuffled_full)))
            null_masked.append(float(median(shuffled_masked)))

    actual_full = [float(pair["similarity_full"]) for pair in pairs]
    actual_masked = [float(pair["similarity_masked"]) for pair in pairs]
    eligible_full = [float(pair["similarity_full"]) for pair in eligible_pairs]
    eligible_masked = [float(pair["similarity_masked"]) for pair in eligible_pairs]
    full_null_median = _median_or_none(null_full)
    masked_null_median = _median_or_none(null_masked)
    summary = {
        "run_id": run_id,
        "natural_message_count": len(natural_rows),
        "pair_count": len(pairs),
        "shuffle_eligible_pair_count": len(eligible_pairs),
        "shuffle_eligible_responder_count": len(eligible_groups),
        "permutation_count": iterations,
        "permutation_seed": seed,
        "full_text": {
            "actual_median_all_pairs": _median_or_none(actual_full),
            "actual_median_eligible_pairs": _median_or_none(eligible_full),
            "shuffled_median": full_null_median,
            "difference": (
                _median_or_none(eligible_full) - full_null_median
                if eligible_full and full_null_median is not None
                else None
            ),
        },
        "masked_game_terms": {
            "actual_median_all_pairs": _median_or_none(actual_masked),
            "actual_median_eligible_pairs": _median_or_none(eligible_masked),
            "shuffled_median": masked_null_median,
            "difference": (
                _median_or_none(eligible_masked) - masked_null_median
                if eligible_masked and masked_null_median is not None
                else None
            ),
        },
    }

    agents = []
    for agent, group in sorted(groups.items()):
        agent_full = [float(pair["similarity_full"]) for pair in group]
        agent_masked = [float(pair["similarity_masked"]) for pair in group]
        if agent in per_agent_null:
            nulls = per_agent_null[agent]
            shuffled_agent_full = _median_or_none(nulls["full"])
            shuffled_agent_masked = _median_or_none(nulls["masked"])
        else:
            shuffled_agent_full = None
            shuffled_agent_masked = None
        agents.append(
            {
                "responder_id": agent,
                "pair_count": len(group),
                "shuffle_eligible": len(group) >= 2,
                "actual_median_full": _median_or_none(agent_full),
                "actual_median_masked": _median_or_none(agent_masked),
                "shuffled_median_full": shuffled_agent_full,
                "shuffled_median_masked": shuffled_agent_masked,
            }
        )

    ordered = sorted(pairs, key=lambda pair: (pair["similarity_masked"], pair["similarity_full"]))
    low = ordered[: min(3, len(ordered))]
    high = list(reversed(ordered))[: min(3, len(ordered))]
    return {
        "summary": summary,
        "agents": agents,
        "pairs": pairs,
        "examples_low": low,
        "examples_high": high,
    }


def export_alignment_pairs_csv(path: Path, pairs: list[dict[str, Any]]) -> None:
    columns = (
        "run_id", "incoming_id", "reply_id", "sender_id", "responder_id",
        "incoming_turn", "reply_turn", "incoming_text", "reply_text",
        "similarity_full", "similarity_masked", "incoming_offer_id", "incoming_offer_status",
        "incoming_offer_property", "incoming_offer_price", "reply_offer_id", "reply_offer_status",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for pair in pairs:
            writer.writerow({key: pair.get(key, "") for key in columns})
