"""Extract the replay fields needed for lexical-alignment analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..board import SPACE_BY_ID
from ..persistence.replays import ReplayStore


def rows_from_run(path: Path) -> list[dict[str, Any]]:
    payload = ReplayStore(path.parent).load(path)
    final_state = payload.get("final_state", {})
    run_id = final_state.get("run_id", payload.get("metadata", {}).get("run_id", path.stem))
    offers = {
        str(offer.get("offer_id", "")): offer
        for offer in final_state.get("offers", [])
        if offer.get("offer_id")
    }
    rows = []
    for message in final_state.get("messages", []):
        offer_id = message.get("offer_id") or ""
        offer = offers.get(str(offer_id)) if offer_id else None
        property_space = SPACE_BY_ID.get(str(offer.get("property_id", ""))) if offer else None
        rows.append(
            {
                "message_id": str(message.get("message_id", "")),
                "run_id": str(message.get("run_id", run_id)),
                "turn": message.get("turn", 0),
                "sender_id": str(message.get("sender_id", "")),
                "receiver_id": str(message.get("receiver_id", "")),
                "communication_mode": str(message.get("mode", "")),
                "message": str(message.get("text", "")),
                "offer_id": offer_id,
                "offer_status": str(offer.get("status", "")) if offer else "",
                "offer_property_name": property_space.name if property_space else "",
                "offer_price": offer.get("price", "") if offer else "",
                "generated_by_model": bool(message.get("generated_by_model", False)),
                "fallback_text": bool(message.get("fallback_text", False)),
            }
        )
    return rows
