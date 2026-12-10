"""Shared domain objects. Game rules, UI, NLP, and persistence depend on these."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Player:
    player_id: str
    name: str
    color: str
    position: int = 0
    cash: int = 900
    properties: set[str] = field(default_factory=set)
    active: bool = True
    persona_role: str = "Gracz"
    persona_trait: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "name": self.name,
            "color": self.color,
            "position": self.position,
            "cash": self.cash,
            "properties": sorted(self.properties),
            "active": self.active,
            "persona_role": self.persona_role,
            "persona_trait": self.persona_trait,
        }


@dataclass
class Message:
    message_id: str
    run_id: str
    round_no: int
    turn_no: int
    sender_id: str
    receiver_id: str
    text: str
    mode: str
    act_hint: str = "unknown"
    offer_id: str | None = None
    generated_by_model: bool = False
    fallback_text: bool = False
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "run_id": self.run_id,
            "round": self.round_no,
            "turn": self.turn_no,
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "text": self.text,
            "mode": self.mode,
            "act_hint": self.act_hint,
            "offer_id": self.offer_id,
            "generated_by_model": self.generated_by_model,
            "fallback_text": self.fallback_text,
            "context": self.context,
        }


@dataclass
class Offer:
    offer_id: str
    sender_id: str
    receiver_id: str
    property_id: str
    price: int
    created_turn: int
    expires_turn: int
    status: str = "pending"
    message_id: str | None = None
    response_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "sender_id": self.sender_id,
            "receiver_id": self.receiver_id,
            "property_id": self.property_id,
            "price": self.price,
            "created_turn": self.created_turn,
            "expires_turn": self.expires_turn,
            "status": self.status,
            "message_id": self.message_id,
            "response_source": self.response_source,
        }


@dataclass
class GameState:
    run_id: str
    seed: int
    communication_mode: str
    max_rounds: int
    players: list[Player]
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    round_no: int = 1
    turn_count: int = 0
    active_player_index: int = 0
    owner_by_property: dict[str, str] = field(default_factory=dict)
    offers: list[Offer] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    status: str = "running"
    winner_id: str | None = None
    model_name: str = "heuristic"
    local_endpoint: str = ""
    last_roll: list[int] | None = None
    decision_fallbacks: int = 0
    buildings_by_property: dict[str, int] = field(default_factory=dict)

    @property
    def current_player(self) -> Player:
        return self.players[self.active_player_index]

    def player(self, player_id: str) -> Player:
        return next(player for player in self.players if player.player_id == player_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "communication_mode": self.communication_mode,
            "max_rounds": self.max_rounds,
            "started_at": self.started_at,
            "round": self.round_no,
            "turn_count": self.turn_count,
            "active_player_index": self.active_player_index,
            "players": [player.to_dict() for player in self.players],
            "owner_by_property": dict(self.owner_by_property),
            "buildings_by_property": dict(self.buildings_by_property),
            "offers": [offer.to_dict() for offer in self.offers],
            "messages": [message.to_dict() for message in self.messages],
            "status": self.status,
            "winner_id": self.winner_id,
            "model_name": self.model_name,
            "local_endpoint": self.local_endpoint,
            "last_roll": self.last_roll,
            "decision_fallbacks": self.decision_fallbacks,
        }


def message_from_dict(value: dict[str, Any]) -> Message:
    return Message(
        message_id=value["message_id"],
        run_id=value["run_id"],
        round_no=int(value["round"]),
        turn_no=int(value["turn"]),
        sender_id=value["sender_id"],
        receiver_id=value["receiver_id"],
        text=value["text"],
        mode=value["mode"],
        act_hint=value.get("act_hint", "unknown"),
        offer_id=value.get("offer_id"),
        generated_by_model=bool(value.get("generated_by_model", False)),
        fallback_text=bool(value.get("fallback_text", False)),
        context=value.get("context", {}),
    )


def offer_from_dict(value: dict[str, Any]) -> Offer:
    return Offer(
        offer_id=value["offer_id"],
        sender_id=value["sender_id"],
        receiver_id=value["receiver_id"],
        property_id=value["property_id"],
        price=int(value["price"]),
        created_turn=int(value["created_turn"]),
        expires_turn=int(value["expires_turn"]),
        status=value.get("status", "pending"),
        message_id=value.get("message_id"),
        response_source=value.get("response_source", ""),
    )
