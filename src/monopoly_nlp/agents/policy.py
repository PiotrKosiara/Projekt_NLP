"""One-shot turn policies. Every local model call receives current state only."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..board import (
    BOARD,
    SPACE_BY_ID,
    available_build_actions,
    building_cost,
    group_property_ids,
)
from ..domain import GameState, Message, Offer, Player
from ..settings import load_settings
from .local_client import LocalOpenAIClient


@dataclass
class Decision:
    buy_property: bool | None = None
    offer_responses: list[dict[str, str]] = field(default_factory=list)
    message: dict[str, Any] | None = None
    raw_output: str = ""
    source: str = "heuristic"
    fallback_reason: str = ""
    build_action: dict[str, str] | None = None


class TurnPolicy(Protocol):
    def decide(
        self,
        state: GameState,
        player: Player,
        landing_space_id: str,
        incoming_offers: list[Offer],
        recent_messages: list[Message],
    ) -> Decision: ...


class HeuristicPolicy:
    """Transparent offline fallback, useful for checking the game without a model."""

    def __init__(self, fallback_settings: dict[str, Any] | None = None):
        self.fallback_settings = {**load_settings()["fallback"], **(fallback_settings or {})}

    def decide(self, state, player, landing_space_id, incoming_offers, recent_messages) -> Decision:
        fallback = self.fallback_settings
        space = SPACE_BY_ID[landing_space_id]
        buy: bool | None = None
        if space.space_id in {s.space_id for s in BOARD if s.kind in {"property", "station", "utility"}}:
            owner = state.owner_by_property.get(space.space_id)
            if owner is None:
                group_ids = group_property_ids(space.group)
                completes_group = bool(group_ids) and all(
                    state.owner_by_property.get(pid) in (None, player.player_id) for pid in group_ids
                )
                reserve = (
                    fallback["buy_reserve_full_group"] if completes_group
                    else fallback["buy_reserve_other"]
                )
                buy = player.cash - space.price >= reserve
        responses = []
        for offer in incoming_offers:
            prop = SPACE_BY_ID[offer.property_id]
            acceptable = (
                offer.price <= int(prop.price * fallback["offer_price_factor"])
                and player.cash >= offer.price + fallback["offer_cash_reserve"]
            )
            responses.append({"offer_id": offer.offer_id, "decision": "accept" if acceptable else "reject"})
        build_options = available_build_actions(
            player.player_id, state.owner_by_property, state.buildings_by_property
        )
        affordable = [
            option for option in build_options
            if player.cash - int(option["cost"]) >= fallback["build_cash_reserve"]
        ]
        build_action = None
        if affordable:
            selected = max(
                affordable,
                key=lambda option: (
                    (int(option["new_rent"]) - int(option["current_rent"])) / int(option["cost"]),
                    int(option["new_rent"]) - int(option["current_rent"]),
                ),
            )
            build_action = {
                "property_id": str(selected["property_id"]),
                "building": str(selected["building"]),
            }
        return Decision(buy_property=buy, offer_responses=responses, build_action=build_action, source="heuristic")


SYSTEM_PROMPT = (
    "Jesteś graczem w uproszczonym Monopoly. Wybierz rozsądną decyzję na podstawie podanego stanu. "
    "Profil ma wpływać na strategię i ton wiadomości; traktuj go jako skłonność, a nie bezwzględny nakaz. "
    "Przejście przez START daje 50$. Jeśli nie możesz zapłacić należności, bankrutujesz: saldo spada do 0, "
    "kończysz swój udział w grze i nie wykonujesz już tur. Pełna grupa koloru pozwala budować domki i hotele. "
    "Domki trzeba stawiać równomiernie. Cztery domki na każdej działce grupy pozwalają zamienić cztery domki "
    "na hotel. Czynsz względem bazowego wynosi: komplet 2x, 1 domek 3x, 2 domki 4x, 3 domki 6x, "
    "4 domki 8x, hotel 12x. Budowa kosztuje kwotę podaną dla grupy; hotel kosztuje tyle samo co domek. "
    "Porównaj koszt budowy z podanym wzrostem czynszu i wybieraj inwestycję tylko, gdy uznasz ją za opłacalną. "
    "Nie wymyślaj graczy, pieniędzy ani pól. Wybieraj tylko dozwolone opcje budowy. Zwróć wyłącznie jeden obiekt JSON."
)


def make_observation(
    state: GameState,
    player: Player,
    landing_space_id: str,
    incoming_offers: list[Offer],
    recent_messages: list[Message],
    recent_message_limit: int | None = None,
) -> dict[str, Any]:
    if recent_message_limit is None:
        recent_message_limit = load_settings()["agent"]["recent_message_limit"]
    if isinstance(recent_message_limit, bool) or not isinstance(recent_message_limit, int) or recent_message_limit < 0:
        raise ValueError("Limit odebranych wiadomości musi być nieujemną liczbą całkowitą.")
    landing = SPACE_BY_ID[landing_space_id]
    received_messages = [
        {"from": msg.sender_id, "text": msg.text, "round": msg.round_no}
        for msg in recent_messages
        if msg.receiver_id == player.player_id
    ]
    visible_messages = received_messages[-recent_message_limit:] if recent_message_limit else []
    legal_buy: bool | None = None
    if landing.kind in {"property", "station", "utility"} and state.owner_by_property.get(landing.space_id) is None:
        legal_buy = player.cash >= landing.price
    color_sets = []
    for group in sorted({space.group for space in BOARD if space.kind == "property"}):
        property_ids = group_property_ids(group)
        owned_ids = [property_id for property_id in property_ids if state.owner_by_property.get(property_id) == player.player_id]
        color_sets.append({
            "group": group,
            "property_ids": list(property_ids),
            "owned_count": len(owned_ids),
            "complete": len(owned_ids) == len(property_ids),
            "building_cost": building_cost(group),
            "buildings": {property_id: state.buildings_by_property.get(property_id, 0) for property_id in property_ids},
        })
    return {
        "your_id": player.player_id,
        "round": state.round_no,
        "communication_mode": state.communication_mode,
        "persona": {"role": player.persona_role, "trait": player.persona_trait},
        "you": {
            "cash": player.cash,
            "position": player.position,
            "properties": sorted(player.properties),
        },
        "other_players": [
            {
                "id": other.player_id,
                "position": other.position,
                "cash": other.cash,
                "properties": sorted(other.properties),
                "active": other.active,
            }
            for other in state.players
            if other.player_id != player.player_id
        ],
        "build_options": [
            {**option, "affordable": player.cash >= int(option["cost"])}
            for option in available_build_actions(
                player.player_id, state.owner_by_property, state.buildings_by_property
            )
        ],
        "color_sets": color_sets,
        "landing": {
            "id": landing.space_id,
            "name": landing.name,
            "kind": landing.kind,
            "price": landing.price,
            "rent": landing.rent,
            "owner_id": state.owner_by_property.get(landing.space_id),
            "buy_decision_is_legal": legal_buy,
        },
        "incoming_offers": [
            {
                "offer_id": offer.offer_id,
                "from": offer.sender_id,
                "message": next((m.text for m in state.messages if m.message_id == offer.message_id), ""),
            }
            for offer in incoming_offers
        ],
        "recent_received_messages": visible_messages,
    }


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("Model nie zwrócił obiektu JSON.")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Odpowiedź modelu nie jest obiektem JSON.")
    return value


def probe_local_model(client: LocalOpenAIClient) -> str:
    """Verify local chat completion and that the model can return the required JSON."""
    raw = client.chat_json(
        "Zwróć dokładnie jeden obiekt JSON.",
        "Zwróć dokładnie: {\"local_model_ready\": true}",
    )
    value = _extract_json(raw)
    if value.get("local_model_ready") is not True:
        raise ValueError("Model odpowiedział, ale nie zwrócił poprawnego wyniku testu JSON.")
    return raw


class LocalLLMPolicy:
    """One stateless request per player's turn; remote hosts are rejected by the client."""

    def __init__(self, client: LocalOpenAIClient, agent_settings: dict[str, Any] | None = None):
        self.client = client
        self.agent_settings = {**load_settings()["agent"], **(agent_settings or {})}

    def decide(self, state, player, landing_space_id, incoming_offers, recent_messages) -> Decision:
        observation = make_observation(
            state, player, landing_space_id, incoming_offers, recent_messages,
            recent_message_limit=self.agent_settings["recent_message_limit"],
        )
        communication_instruction = (
            "Wariant kontrolny: nie możesz wysyłać wiadomości ani składać ofert. Ustaw message na null. "
            if state.communication_mode == "none"
            else "Możesz opcjonalnie wysłać jedną wiadomość i złożyć z nią ofertę. "
        )
        user_prompt = (
            "Wybierz kupno, najwyżej jedną legalną budowę oraz odpowiedzi na aktualne oferty. "
            + communication_instruction
            + "Oferta ma wskazywać pole, które posiadasz, "
            "oraz cenę całkowitą w gotówce. Budowę wybierz wyłącznie z build_options oznaczonych affordable=true. Odpowiedź: "
            "{\"buy_property\":true|false|null,\"offer_responses\":[{\"offer_id\":\"...\",\"decision\":\"accept|reject|ignore\"}],"
            "\"build_action\":null|{\"property_id\":\"cedar\",\"building\":\"house|hotel\"},"
            "\"message\":null|{\"to\":\"A2\",\"text\":\"...\","
            "\"offer\":null|{\"property_id\":\"cedar\",\"price\":100}}}.\n"
            + json.dumps(observation, ensure_ascii=False)
        )
        raw = self.client.chat_json(SYSTEM_PROMPT, user_prompt)
        value = _extract_json(raw)
        buy = value.get("buy_property")
        if not isinstance(buy, bool):
            buy = None
        responses = value.get("offer_responses", [])
        if not isinstance(responses, list):
            responses = []
        normalized_responses = [
            {"offer_id": str(item.get("offer_id", "")), "decision": str(item.get("decision", "ignore")).lower()}
            for item in responses
            if isinstance(item, dict)
        ]
        raw_build_action = value.get("build_action")
        build_action = None
        if isinstance(raw_build_action, dict):
            property_id = str(raw_build_action.get("property_id", ""))
            building = str(raw_build_action.get("building", "")).lower()
            if property_id in {space.space_id for space in BOARD if space.kind == "property"} and building in {"house", "hotel"}:
                build_action = {"property_id": property_id, "building": building}
        message = value.get("message") if isinstance(value.get("message"), dict) else None
        if message is not None:
            text = str(message.get("text", "")).strip()[:self.agent_settings["message_max_chars"]]
            message = {
                "to": str(message.get("to", "")),
                "text": text,
                "offer": message.get("offer") if isinstance(message.get("offer"), dict) else None,
            }
        return Decision(
            buy_property=buy,
            offer_responses=normalized_responses,
            build_action=build_action,
            message=message,
            raw_output=raw,
            source="local_llm_one_shot",
        )


class SafeLocalPolicy:
    """Uses the configured local model and records every transparent heuristic fallback."""

    def __init__(self, llm_policy: LocalLLMPolicy | None, fallback: HeuristicPolicy | None = None):
        self.llm_policy = llm_policy
        self.fallback = fallback if fallback is not None else HeuristicPolicy()
        self.last_error = ""

    def decide(self, state, player, landing_space_id, incoming_offers, recent_messages) -> Decision:
        if self.llm_policy is None:
            return self.fallback.decide(state, player, landing_space_id, incoming_offers, recent_messages)
        try:
            self.last_error = ""
            return self.llm_policy.decide(state, player, landing_space_id, incoming_offers, recent_messages)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            decision = self.fallback.decide(state, player, landing_space_id, incoming_offers, recent_messages)
            decision.source = "heuristic_fallback"
            decision.fallback_reason = self.last_error
            return decision
