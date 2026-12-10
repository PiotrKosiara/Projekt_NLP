"""Turn-based game engine. No UI or NLP logic is embedded in the rules."""

from __future__ import annotations

import random
import uuid
from datetime import datetime
from typing import Any

from ..agents.policy import Decision, HeuristicPolicy, TurnPolicy
from ..agents.personas import choose_personas
from ..board import (
    BOARD,
    GO_BONUS,
    HOTEL_LEVEL,
    PROPERTY_IDS,
    SPACE_BY_ID,
    available_build_actions,
    building_cost,
    group_property_ids,
    rent_for,
)
from ..domain import GameState, Message, Offer, Player
from ..persistence.replays import ReplayStore


PLAYER_COLORS = ("#e76f51", "#457b9d", "#8a5fbf", "#2a9d8f")
PLAYER_NAMES = ("Ada", "Borys", "Celia", "Dawid")

CHANCE_CARDS = (
    {"kind": "gain", "amount": 70, "text": "Premia za dobrą inwestycję: otrzymujesz 70."},
    {"kind": "pay", "amount": 45, "text": "Naprawa miasta: płacisz 45."},
    {"kind": "move_to_start", "amount": 0, "text": "Wracasz na START i odbierasz premię."},
    {"kind": "pay_per_property", "amount": 12, "text": "Płacisz 12 za każdą posiadaną nieruchomość."},
)

COMMUNITY_CARDS = (
    {"kind": "gain", "amount": 45, "text": "Otrzymujesz zwrot 45."},
    {"kind": "pay", "amount": 30, "text": "Płacisz opłatę wspólnotową 30."},
    {"kind": "gain_per_property", "amount": 8, "text": "Otrzymujesz 8 za każdą nieruchomość."},
    {"kind": "move_to_start", "amount": 0, "text": "Jedziesz na START i odbierasz premię."},
)


class GameEngine:
    def __init__(
        self,
        policy: TurnPolicy | None = None,
        communication_mode: str = "natural",
        seed: int = 1,
        max_rounds: int = 80,
        player_count: int = 4,
        store: ReplayStore | None = None,
        model_name: str = "heuristic",
        local_endpoint: str = "",
    ):
        if communication_mode not in {"none", "structured", "natural"}:
            raise ValueError("Nieznany tryb komunikacji.")
        if player_count < 2 or player_count > 4:
            raise ValueError("Gra obsługuje od 2 do 4 agentów.")
        if max_rounds < 1:
            raise ValueError("Gra musi mieć co najmniej jedną rundę.")
        self.policy = policy or HeuristicPolicy()
        self.rng = random.Random(seed)
        self.store = store or ReplayStore()
        self.frames: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self._turn_events: list[dict[str, Any]] = []
        self._current_turn_no = 0
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        personas = choose_personas(seed, player_count)
        players = [
            Player(
                f"A{index + 1}",
                PLAYER_NAMES[index],
                PLAYER_COLORS[index],
                persona_role=personas[index].role,
                persona_trait=personas[index].trait,
            )
            for index in range(player_count)
        ]
        self.state = GameState(
            run_id=run_id,
            seed=seed,
            communication_mode=communication_mode,
            max_rounds=max_rounds,
            players=players,
            model_name=model_name,
            local_endpoint=local_endpoint,
        )
        self._emit("game_started", None, {"board_spaces": len(BOARD), "players": player_count})
        self._append_frame()
        self._save()

    def step(self) -> list[dict[str, Any]]:
        """Advance one complete player turn and persist it immediately."""
        if self.state.status != "running":
            return []
        event_offset = len(self.events)
        self._turn_events = []
        player = self.state.current_player
        turn_no = self.state.turn_count + 1
        self._current_turn_no = turn_no
        self._expire_offers(turn_no)
        old_position = player.position
        die_a = self.rng.randint(1, 6)
        die_b = self.rng.randint(1, 6)
        dice_total = die_a + die_b
        player.position = (player.position + dice_total) % len(BOARD)
        if player.position < old_position:
            player.cash += GO_BONUS
            self._emit("passed_start", player.player_id, {"bonus": GO_BONUS, "cash": player.cash})
        self.state.last_roll = [die_a, die_b]
        landing = BOARD[player.position]
        self._emit(
            "rolled",
            player.player_id,
            {"dice": [die_a, die_b], "total": dice_total, "space_id": landing.space_id, "space": landing.name},
        )

        if landing.kind == "tax":
            self._charge(player, landing.rent, None, "tax", f"Płaci podatek {landing.rent}.")
        elif landing.kind in {"property", "station", "utility"}:
            owner_id = self.state.owner_by_property.get(landing.space_id)
            if owner_id and owner_id != player.player_id:
                owned_in_group = sum(
                    1
                    for property_id, holder in self.state.owner_by_property.items()
                    if holder == owner_id and SPACE_BY_ID[property_id].group == landing.group
                )
                rent = rent_for(
                    landing,
                    dice_total,
                    owned_in_group,
                    self.state.buildings_by_property.get(landing.space_id, 0),
                )
                self._charge(player, rent, self.state.player(owner_id), "rent", f"Czynsz za {landing.name}: {rent}.")
            elif owner_id == player.player_id:
                self._emit("landed_on_own_property", player.player_id, {"property_id": landing.space_id})
        elif landing.kind in {"chance", "community"}:
            cards = CHANCE_CARDS if landing.kind == "chance" else COMMUNITY_CARDS
            card = self.rng.choice(cards)
            self._apply_card(player, card)

        if player.active:
            decision_space_id = BOARD[player.position].space_id
            incoming = [
                offer
                for offer in self.state.offers
                if offer.receiver_id == player.player_id
                and offer.status == "pending"
                and offer.expires_turn >= turn_no
            ]
            recent = [message for message in self.state.messages if message.receiver_id == player.player_id]
            decision = self.policy.decide(self.state, player, decision_space_id, incoming, recent)
            self._emit(
                "decision_made",
                player.player_id,
                {
                    "source": decision.source,
                    "buy_property": decision.buy_property,
                    "build_action": decision.build_action,
                    "offer_responses": decision.offer_responses,
                    "message_requested": decision.message is not None,
                    "raw_output": decision.raw_output[:2000],
                },
            )
            self._apply_decision(player, decision_space_id, decision, incoming, turn_no)
        else:
            self._emit("turn_skipped_after_bankruptcy", player.player_id, {})

        self.state.turn_count = turn_no
        self._emit("turn_ended", player.player_id, {"cash": player.cash, "active": player.active})
        self._advance_player()
        if self.state.status == "running" and self.state.round_no > self.state.max_rounds:
            self.state.round_no = self.state.max_rounds
            self._finish_game("round_limit")
        self._append_frame()
        self._save()
        return self.events[event_offset:]

    def run_to_end(self, stop_requested=None, max_new_turns: int | None = None) -> int:
        completed = 0
        while self.state.status == "running":
            if stop_requested is not None and stop_requested():
                break
            if max_new_turns is not None and completed >= max_new_turns:
                break
            self.step()
            completed += 1
        return completed

    def _apply_decision(self, player: Player, landing_space_id: str, decision: Decision, incoming: list[Offer], turn_no: int) -> None:
        if decision.source == "heuristic_fallback":
            self.state.decision_fallbacks += 1
            self._emit("model_fallback", player.player_id, {"reason": decision.fallback_reason})
        self._resolve_offer_responses(player, decision.offer_responses, incoming, decision.source)
        landing = SPACE_BY_ID[landing_space_id]
        if (
            decision.buy_property is True
            and landing.space_id in PROPERTY_IDS
            and self.state.owner_by_property.get(landing.space_id) is None
            and player.cash >= landing.price
        ):
            player.cash -= landing.price
            player.properties.add(landing.space_id)
            self.state.owner_by_property[landing.space_id] = player.player_id
            self._emit("property_bought", player.player_id, {"property_id": landing.space_id, "price": landing.price})
        elif decision.buy_property is False and landing.space_id in PROPERTY_IDS and self.state.owner_by_property.get(landing.space_id) is None:
            self._emit("property_declined", player.player_id, {"property_id": landing.space_id})
        if player.active and decision.build_action:
            self._apply_building_action(player, decision.build_action)
        if decision.message and self.state.communication_mode != "none":
            self._send_message(player, decision.message, decision.source, turn_no)

    def _apply_building_action(self, player: Player, action: dict[str, str]) -> None:
        property_id = str(action.get("property_id", ""))
        building = str(action.get("building", "")).lower()
        selected = next(
            (
                option
                for option in available_build_actions(
                    player.player_id,
                    self.state.owner_by_property,
                    self.state.buildings_by_property,
                )
                if option["property_id"] == property_id and option["building"] == building
            ),
            None,
        )
        if selected is None:
            return
        cost = building_cost(SPACE_BY_ID[property_id].group)
        if player.cash < cost:
            return

        space = SPACE_BY_ID[property_id]
        group_size = len(group_property_ids(space.group))
        previous_level = self.state.buildings_by_property.get(property_id, 0)
        new_level = HOTEL_LEVEL if building == "hotel" else previous_level + 1
        rent_before = rent_for(space, 0, group_size, previous_level)
        rent_after = rent_for(space, 0, group_size, new_level)
        player.cash -= cost
        self.state.buildings_by_property[property_id] = new_level
        self._emit(
            "building_constructed",
            player.player_id,
            {
                "property_id": property_id,
                "building": building,
                "level": new_level,
                "cost": cost,
                "rent_before": rent_before,
                "rent_after": rent_after,
            },
        )

    def _resolve_offer_responses(self, player: Player, responses: list[dict[str, str]], incoming: list[Offer], source: str) -> None:
        by_id = {offer.offer_id: offer for offer in incoming}
        for response in responses:
            offer = by_id.get(response.get("offer_id", ""))
            if offer is None or offer.status != "pending":
                continue
            action = response.get("decision", "ignore").lower()
            if action == "accept":
                owner = self.state.owner_by_property.get(offer.property_id)
                if owner != offer.sender_id or player.cash < offer.price or not player.active:
                    offer.status = "rejected"
                    offer.response_source = source
                    self._emit("offer_rejected_invalid", player.player_id, {"offer_id": offer.offer_id})
                    continue
                seller = self.state.player(offer.sender_id)
                player.cash -= offer.price
                seller.cash += offer.price
                player.properties.add(offer.property_id)
                seller.properties.discard(offer.property_id)
                self.state.owner_by_property[offer.property_id] = player.player_id
                offer.status = "accepted"
                offer.response_source = source
                self._emit(
                    "offer_accepted",
                    player.player_id,
                    {"offer_id": offer.offer_id, "property_id": offer.property_id, "price": offer.price},
                )
            elif action == "reject":
                offer.status = "rejected"
                offer.response_source = source
                self._emit("offer_rejected", player.player_id, {"offer_id": offer.offer_id})

    def _send_message(self, player: Player, value: dict[str, Any], source: str, turn_no: int) -> None:
        receiver_id = str(value.get("to", ""))
        recipient = next((p for p in self.state.players if p.player_id == receiver_id and p.active), None)
        if recipient is None or recipient.player_id == player.player_id:
            return
        act = str(value.get("act", "other")).lower()
        offer_data = value.get("offer") if isinstance(value.get("offer"), dict) else None
        offer: Offer | None = None
        if offer_data:
            property_id = str(offer_data.get("property_id", ""))
            try:
                price = int(offer_data.get("price", 0))
            except (TypeError, ValueError):
                price = 0
            if (
                property_id not in player.properties
                or property_id not in PROPERTY_IDS
                or price < 1
                or price > 10000
            ):
                offer_data = None
            else:
                offer = Offer(
                    offer_id=uuid.uuid4().hex[:10],
                    sender_id=player.player_id,
                    receiver_id=recipient.player_id,
                    property_id=property_id,
                    price=price,
                    created_turn=turn_no,
                    expires_turn=turn_no + len(self.state.players),
                )
                self.state.offers.append(offer)
        if self.state.communication_mode == "structured":
            if offer is not None:
                act = "offer"
                text = f"OFFER|PROPERTY={offer.property_id}|PRICE={offer.price}|FROM={player.player_id}|TO={recipient.player_id}"
            else:
                if act not in {"request", "inform", "question", "accept", "reject", "other"}:
                    return
                raw_fields = value.get("fields", {})
                if not isinstance(raw_fields, dict):
                    raw_fields = {}
                encoded_fields = []
                for key, field_value in raw_fields.items():
                    safe_key = "".join(char for char in str(key).upper() if char.isalnum() or char == "_")[:30]
                    safe_value = str(field_value).replace("|", " ").replace("=", " ").replace("\n", " ")[:80]
                    if safe_key:
                        encoded_fields.append(f"{safe_key}={safe_value}")
                suffix = "|" + "|".join(encoded_fields) if encoded_fields else ""
                text = f"{act.upper()}|TO={recipient.player_id}{suffix}"
            fallback_text = False
        else:
            text = str(value.get("text", "")).strip()[:400]
            fallback_text = False
            if not text and offer is not None:
                text = f"Oferuję {SPACE_BY_ID[offer.property_id].name} za {offer.price}."
                fallback_text = True
            if not text:
                if offer is not None:
                    offer.status = "rejected"
                return
        message_id = uuid.uuid4().hex[:12]
        message = Message(
            message_id=message_id,
            run_id=self.state.run_id,
            round_no=self.state.round_no,
            turn_no=turn_no,
            sender_id=player.player_id,
            receiver_id=recipient.player_id,
            text=text,
            mode=self.state.communication_mode,
            act_hint=act,
            offer_id=offer.offer_id if offer else None,
            generated_by_model=source == "local_llm_one_shot",
            fallback_text=fallback_text,
            context={
                "sender_cash": player.cash,
                "receiver_cash": recipient.cash,
                "sender_properties": sorted(player.properties),
                "receiver_properties": sorted(recipient.properties),
                "landing_space_id": BOARD[player.position].space_id,
            },
        )
        if offer is not None:
            offer.message_id = message_id
        self.state.messages.append(message)
        if offer is not None:
            self._emit("offer_created", player.player_id, offer.to_dict())
        self._emit("message_sent", player.player_id, message.to_dict())

    def _charge(self, payer: Player, amount: int, recipient: Player | None, reason: str, text: str) -> None:
        if not payer.active:
            return
        amount = max(0, int(amount))
        paid = min(max(0, payer.cash), amount)
        payer.cash = max(0, payer.cash - paid)
        if recipient is not None:
            recipient.cash = max(0, recipient.cash) + paid
        self._emit("payment", payer.player_id, {"amount": paid, "due": amount, "reason": reason, "text": text})
        if paid < amount:
            payer.active = False
            payer.cash = 0
            for offer in self.state.offers:
                if offer.status == "pending" and payer.player_id in {offer.sender_id, offer.receiver_id}:
                    offer.status = "cancelled_bankruptcy"
                    offer.response_source = "bankruptcy"
                    self._emit("offer_cancelled", payer.player_id, {"offer_id": offer.offer_id})
            for property_id in list(payer.properties):
                payer.properties.discard(property_id)
                if recipient is not None:
                    recipient.properties.add(property_id)
                    self.state.owner_by_property[property_id] = recipient.player_id
                else:
                    self.state.owner_by_property.pop(property_id, None)
                    self.state.buildings_by_property.pop(property_id, None)
            self._emit(
                "bankruptcy",
                payer.player_id,
                {
                    "creditor_id": recipient.player_id if recipient else None,
                    "reason": reason,
                    "unpaid": amount - paid,
                    "cash": 0,
                },
            )

    def _apply_card(self, player: Player, card: dict[str, Any]) -> None:
        kind = card["kind"]
        amount = int(card["amount"])
        if kind == "gain":
            player.cash += amount
        elif kind == "pay":
            self._charge(player, amount, None, "card", card["text"])
        elif kind == "gain_per_property":
            player.cash += amount * len(player.properties)
        elif kind == "pay_per_property":
            self._charge(player, amount * len(player.properties), None, "card", card["text"])
        elif kind == "move_to_start":
            if player.position != 0:
                player.position = 0
                player.cash += GO_BONUS
                self._emit("passed_start", player.player_id, {"bonus": GO_BONUS, "cash": player.cash, "source": "card"})
        self._emit("card_drawn", player.player_id, {"text": card["text"], "kind": kind, "amount": amount})

    def _expire_offers(self, turn_no: int) -> None:
        for offer in self.state.offers:
            if offer.status == "pending" and offer.expires_turn < turn_no:
                offer.status = "expired"
                offer.response_source = "system_expired"
                self._emit("offer_expired", offer.receiver_id, {"offer_id": offer.offer_id})

    def _advance_player(self) -> None:
        alive = [player for player in self.state.players if player.active]
        if not alive:
            self._finish_game("all_players_bankrupt")
            return
        if len(alive) == 1:
            self._finish_game("last_player_standing")
            return
        next_index = self.state.active_player_index
        for _ in range(len(self.state.players)):
            next_index = (next_index + 1) % len(self.state.players)
            if next_index == 0:
                self.state.round_no += 1
            if self.state.players[next_index].active:
                self.state.active_player_index = next_index
                return

    def _finish_game(self, reason: str) -> None:
        if self.state.status != "running":
            return
        def net_worth(player: Player) -> int:
            property_value = sum(SPACE_BY_ID[property_id].price for property_id in player.properties)
            building_value = sum(
                level * building_cost(SPACE_BY_ID[property_id].group)
                for property_id, level in self.state.buildings_by_property.items()
                if self.state.owner_by_property.get(property_id) == player.player_id
            )
            return max(0, player.cash) + property_value + building_value
        active_players = [player for player in self.state.players if player.active]
        winner = max(active_players, key=net_worth) if active_players else None
        self.state.winner_id = winner.player_id if winner else None
        self.state.status = "complete"
        self._emit(
            "game_finished",
            winner.player_id if winner else None,
            {
                "reason": reason,
                "winner": winner.player_id if winner else None,
                "net_worth": net_worth(winner) if winner else 0,
            },
        )

    def _emit(self, event_type: str, actor_id: str | None, detail: dict[str, Any]) -> None:
        event = {
            "event_id": len(self.events) + 1,
            "round": self.state.round_no,
            "turn": self._current_turn_no,
            "type": event_type,
            "actor_id": actor_id,
            "detail": detail,
        }
        self.events.append(event)
        self._turn_events.append(event)

    def _append_frame(self) -> None:
        snapshot = self.state.to_dict()
        # Full conversation and offer history is stored once in final_state; replay frames
        # keep only the current board state and this turn's events to avoid quadratic files.
        snapshot.pop("messages", None)
        snapshot.pop("offers", None)
        self.frames.append({
            "turn": self.state.turn_count,
            "events": list(self._turn_events),
            "snapshot": snapshot,
        })

    def _save(self) -> None:
        self.store.save(self.state.to_dict(), self.frames)
