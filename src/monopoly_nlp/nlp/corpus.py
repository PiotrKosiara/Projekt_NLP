"""Replay-to-corpus conversion with message metadata and outcome labels."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..board import SPACE_BY_ID
from ..persistence.replays import ReplayStore
from .tokenize import extract_numbers, extract_property_mentions, has_explicit_amount, tokenize


def rows_from_run(path: Path) -> list[dict[str, Any]]:
    payload = ReplayStore(path.parent).load(path)
    final_state = payload.get("final_state", {})
    offers = {item["offer_id"]: item for item in final_state.get("offers", [])}
    response_turns: dict[str, int] = {}
    for frame in payload.get("frames", []):
        for event in frame.get("events", []):
            if event.get("type") in {"offer_accepted", "offer_rejected", "offer_rejected_invalid"}:
                offer_id = event.get("detail", {}).get("offer_id")
                if offer_id:
                    response_turns[offer_id] = int(event.get("turn", 0))
    messages = final_state.get("messages", [])
    rows = []
    for message in messages:
        offer = offers.get(message.get("offer_id")) if message.get("offer_id") else None
        prop = SPACE_BY_ID.get(offer.get("property_id", "")) if offer else None
        context = message.get("context", {})
        text = message.get("text", "")
        numbers = extract_numbers(text)
        property_mentions = extract_property_mentions(text)
        price_text = str(offer.get("price", "")) if offer else ""
        property_match = bool(offer and offer.get("property_id") in property_mentions)
        price_match = bool(offer and price_text in numbers)
        rows.append(
            {
                "message_id": message.get("message_id", ""),
                "run_id": message.get("run_id", final_state.get("run_id", "")),
                "round": message.get("round", ""),
                "turn": message.get("turn", ""),
                "sender_id": message.get("sender_id", ""),
                "receiver_id": message.get("receiver_id", ""),
                "communication_mode": message.get("mode", ""),
                "message": text,
                "act_hint": message.get("act_hint", "unknown"),
                "offer_id": offer.get("offer_id", "") if offer else "",
                "offer_property_id": offer.get("property_id", "") if offer else "",
                "offer_property_name": prop.name if prop else "",
                "offer_price": offer.get("price", "") if offer else "",
                "offer_status": offer.get("status", "") if offer else "",
                "offer_response_source": offer.get("response_source", "") if offer else "",
                "accepted": offer.get("status") == "accepted" if offer else "",
                "response_delay_turns": (
                    max(0, response_turns[offer.get("offer_id", "")] - int(offer.get("created_turn", 0)))
                    if offer and offer.get("offer_id") in response_turns
                    else ""
                ),
                "explicit_amount": price_match if offer else has_explicit_amount(text),
                "numbers_in_text": "|".join(numbers),
                "property_mentions_in_text": "|".join(property_mentions),
                "offer_property_mentioned": property_match if offer else "",
                "offer_price_mentioned": price_match if offer else "",
                "offer_terms_both_mentioned": property_match and price_match if offer else "",
                "token_count": len(tokenize(text)),
                "sender_cash_at_send": context.get("sender_cash", ""),
                "receiver_cash_at_send": context.get("receiver_cash", ""),
                "sender_properties_at_send": "|".join(context.get("sender_properties", [])),
                "receiver_properties_at_send": "|".join(context.get("receiver_properties", [])),
                "landing_space_id": context.get("landing_space_id", ""),
                "generated_by_model": message.get("generated_by_model", False),
                "fallback_text": message.get("fallback_text", False),
                "gold_intent": "",
            }
        )
    return rows


def all_corpus_rows(run_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in run_paths:
        try:
            rows.extend(rows_from_run(path))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return rows


def export_corpus_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(rows[0].keys()) if rows else [
        "message_id", "run_id", "round", "turn", "sender_id", "receiver_id",
        "communication_mode", "message", "offer_status", "accepted", "explicit_amount", "gold_intent",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def corpus_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tokens: Counter[str] = Counter()
    bigrams: Counter[tuple[str, str]] = Counter()
    for row in rows:
        words = tokenize(str(row.get("message", "")))
        tokens.update(words)
        bigrams.update(zip(words, words[1:]))
    token_total = sum(tokens.values())
    bigram_total = sum(bigrams.values())
    collocations = []
    for pair, count in bigrams.items():
        if count < 2 or not token_total:
            continue
        p_xy = count / max(1, bigram_total)
        p_x = tokens[pair[0]] / token_total
        p_y = tokens[pair[1]] / token_total
        if p_x and p_y and p_xy:
            import math
            pmi = math.log2(p_xy / (p_x * p_y))
            collocations.append({"bigram": " ".join(pair), "count": count, "pmi": pmi})
    offers = [row for row in rows if row.get("offer_id")]
    resolved = [row for row in offers if row.get("offer_status") in {"accepted", "rejected", "expired"}]
    accepted = [row for row in resolved if row.get("offer_status") == "accepted"]
    explicit = [row for row in resolved if row.get("explicit_amount")]
    explicit_accepted = [row for row in explicit if row.get("offer_status") == "accepted"]
    without_amount = [row for row in resolved if not row.get("explicit_amount")]
    without_amount_accepted = [row for row in without_amount if row.get("offer_status") == "accepted"]
    amount_rate = len(explicit_accepted) / len(explicit) if explicit else 0.0
    no_amount_rate = len(without_amount_accepted) / len(without_amount) if without_amount else 0.0
    offers_with_text = [row for row in rows if row.get("offer_id")]
    property_mentions = sum(bool(row.get("offer_property_mentioned")) for row in offers_with_text)
    price_mentions = sum(bool(row.get("offer_price_mentioned")) for row in offers_with_text)
    both_mentions = sum(bool(row.get("offer_terms_both_mentioned")) for row in offers_with_text)
    by_mode: dict[str, dict[str, int | float]] = {}
    for mode in sorted({str(row.get("communication_mode", "")) for row in rows}):
        subset = [row for row in rows if row.get("communication_mode") == mode]
        subset_offers = [row for row in subset if row.get("offer_id") and row.get("offer_status") in {"accepted", "rejected", "expired"}]
        subset_accepted = sum(row.get("offer_status") == "accepted" for row in subset_offers)
        by_mode[mode] = {
            "messages": len(subset),
            "offers": len(subset_offers),
            "accepted_offers": subset_accepted,
            "acceptance_rate": subset_accepted / len(subset_offers) if subset_offers else 0.0,
        }
    return {
        "messages": len(rows),
        "tokens": token_total,
        "unique_tokens": len(tokens),
        "unigrams": tokens.most_common(30),
        "bigrams": [(" ".join(pair), count) for pair, count in bigrams.most_common(30)],
        "collocations_pmi": sorted(collocations, key=lambda item: (item["pmi"], item["count"]), reverse=True)[:30],
        "offers_resolved": len(resolved),
        "accepted_offers": len(accepted),
        "acceptance_rate": len(accepted) / len(resolved) if resolved else 0.0,
        "explicit_amount_offers": len(explicit),
        "p_accept_given_explicit_amount": amount_rate,
        "offers_without_explicit_amount": len(without_amount),
        "p_accept_given_no_explicit_amount": no_amount_rate,
        "acceptance_rate_difference_explicit_amount": amount_rate - no_amount_rate,
        "offers_with_text": len(offers_with_text),
        "offer_property_mention_rate": property_mentions / len(offers_with_text) if offers_with_text else 0.0,
        "offer_price_mention_rate": price_mentions / len(offers_with_text) if offers_with_text else 0.0,
        "offer_terms_mention_rate": both_mentions / len(offers_with_text) if offers_with_text else 0.0,
        "by_mode": by_mode,
    }


def game_outcome_statistics(run_paths: list[Path]) -> dict[str, Any]:
    """Secondary game measures, including a zero-communication baseline."""
    runs: list[dict[str, Any]] = []
    for path in run_paths:
        try:
            payload = ReplayStore(path.parent).load(path)
            state = payload.get("final_state", {})
            metadata = payload.get("metadata", {})
            players = state.get("players", [])
            offers = state.get("offers", [])
            accepted = sum(offer.get("status") == "accepted" for offer in offers)
            net_worths = [
                player.get("cash", 0) + sum(SPACE_BY_ID[prop].price for prop in player.get("properties", []) if prop in SPACE_BY_ID)
                for player in players
            ]
            turns = int(state.get("turn_count", 0))
            runs.append({
                "run_id": state.get("run_id", path.stem),
                "mode": metadata.get("communication_mode", state.get("communication_mode", "unknown")),
                "turns": turns,
                "messages": len(state.get("messages", [])),
                "offers": len(offers),
                "accepted_offers": accepted,
                "survivors": sum(bool(player.get("active", True)) for player in players),
                "players": len(players),
                "mean_net_worth": sum(net_worths) / len(net_worths) if net_worths else 0.0,
            })
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(str(run["mode"]), []).append(run)
    by_mode = {}
    for mode, subset in grouped.items():
        total_turns = sum(run["turns"] for run in subset)
        total_accepted = sum(run["accepted_offers"] for run in subset)
        by_mode[mode] = {
            "runs": len(subset),
            "messages": sum(run["messages"] for run in subset),
            "offers": sum(run["offers"] for run in subset),
            "accepted_offers": total_accepted,
            "accepted_offers_per_100_turns": total_accepted * 100 / total_turns if total_turns else 0.0,
            "mean_turns": total_turns / len(subset),
            "mean_survivors": sum(run["survivors"] for run in subset) / len(subset),
            "mean_net_worth": sum(run["mean_net_worth"] for run in subset) / len(subset),
        }
    return {"runs": runs, "by_mode": by_mode}
