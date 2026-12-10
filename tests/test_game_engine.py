import tempfile
import unittest
from pathlib import Path

from monopoly_nlp.agents.policy import Decision, HeuristicPolicy
from monopoly_nlp.domain import Offer
from monopoly_nlp.game.engine import GameEngine
from monopoly_nlp.persistence.replays import ReplayStore


class CountingPolicy:
    def __init__(self, decision=None):
        self.calls = []
        self.decision = decision or Decision(source="test")

    def decide(self, state, player, landing_space_id, incoming_offers, recent_messages):
        self.calls.append((player.player_id, landing_space_id, list(incoming_offers), list(recent_messages)))
        return self.decision


class GameEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ReplayStore(Path(self.temp.name))
        self.engine = GameEngine(
            policy=HeuristicPolicy(),
            communication_mode="natural",
            seed=17,
            max_rounds=3,
            player_count=2,
            store=self.store,
        )

    def tearDown(self):
        self.temp.cleanup()

    def make_engine(self, **kwargs):
        values = {
            "policy": HeuristicPolicy(),
            "communication_mode": "natural",
            "seed": 17,
            "max_rounds": 3,
            "player_count": 2,
            "store": self.store,
        }
        values.update(kwargs)
        return GameEngine(**values)

    def test_rejects_unknown_communication_mode(self):
        with self.assertRaises(ValueError):
            self.make_engine(communication_mode="broadcast")

    def test_rejects_too_few_or_too_many_players(self):
        for count in (1, 5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.make_engine(player_count=count)

    def test_rejects_nonpositive_round_limit(self):
        with self.assertRaisesRegex(ValueError, "co najmniej jedną"):
            self.make_engine(max_rounds=0)

    def test_initial_state_has_requested_players_and_start_frame(self):
        self.assertEqual(len(self.engine.state.players), 2)
        self.assertEqual(self.engine.state.players[0].player_id, "A1")
        self.assertEqual(len(self.engine.frames), 1)
        self.assertEqual(self.engine.frames[0]["events"][0]["type"], "game_started")

    def test_step_advances_one_turn_and_persists_snapshot(self):
        events = self.engine.step()
        self.assertEqual(self.engine.state.turn_count, 1)
        self.assertEqual(len(self.engine.frames), 2)
        self.assertIn("rolled", {event["type"] for event in events})
        self.assertIn("decision_made", {event["type"] for event in events})
        saved = self.store.load(self.store.path_for(self.engine.state.run_id))
        self.assertEqual(saved["final_state"]["turn_count"], 1)
        self.assertEqual(len(saved["frames"]), 2)

    def test_step_calls_policy_once_per_active_turn(self):
        policy = CountingPolicy()
        engine = self.make_engine(policy=policy)
        engine.step()
        self.assertEqual(len(policy.calls), 1)
        self.assertEqual(policy.calls[0][0], "A1")

    def test_frame_does_not_duplicate_full_message_or_offer_history(self):
        self.engine.step()
        snapshot = self.engine.frames[-1]["snapshot"]
        self.assertNotIn("messages", snapshot)
        self.assertNotIn("offers", snapshot)
        state = self.store.load(self.store.path_for(self.engine.state.run_id))["final_state"]
        self.assertIn("messages", state)
        self.assertIn("offers", state)

    def test_same_seed_produces_same_first_roll(self):
        other = self.make_engine(seed=17)
        first = self.engine.step()
        second = other.step()
        roll_a = next(e["detail"] for e in first if e["type"] == "rolled")
        roll_b = next(e["detail"] for e in second if e["type"] == "rolled")
        self.assertEqual(roll_a, roll_b)

    def test_run_to_end_stops_at_round_limit(self):
        engine = self.make_engine(max_rounds=1, player_count=2)
        turns = engine.run_to_end()
        self.assertEqual(turns, 2)
        self.assertEqual(engine.state.turn_count, 2)
        self.assertEqual(engine.state.status, "complete")
        self.assertEqual(engine.state.round_no, 1)

    def test_run_to_end_honors_new_turn_limit(self):
        engine = self.make_engine(max_rounds=5)
        turns = engine.run_to_end(max_new_turns=3)
        self.assertEqual(turns, 3)
        self.assertEqual(engine.state.turn_count, 3)
        self.assertEqual(engine.state.status, "running")

    def test_run_to_end_honors_stop_callback(self):
        engine = self.make_engine()
        self.assertEqual(engine.run_to_end(stop_requested=lambda: True), 0)
        self.assertEqual(engine.state.turn_count, 0)

    def test_completed_game_does_not_advance_again(self):
        engine = self.make_engine(max_rounds=1)
        engine.run_to_end()
        before = engine.state.turn_count
        self.assertEqual(engine.step(), [])
        self.assertEqual(engine.state.turn_count, before)

    def test_buying_an_unowned_property_updates_both_ledgers(self):
        player = self.engine.state.players[0]
        self.engine._apply_decision(
            player, "cedar", Decision(buy_property=True, source="test"), [], 1
        )
        self.assertEqual(player.cash, 840)
        self.assertIn("cedar", player.properties)
        self.assertEqual(self.engine.state.owner_by_property["cedar"], player.player_id)

    def test_cannot_buy_property_without_enough_cash(self):
        player = self.engine.state.players[0]
        player.cash = 20
        self.engine._apply_decision(
            player, "cedar", Decision(buy_property=True, source="test"), [], 1
        )
        self.assertNotIn("cedar", player.properties)
        self.assertNotIn("cedar", self.engine.state.owner_by_property)

    def test_cannot_buy_an_already_owned_property(self):
        buyer, owner = self.engine.state.players
        owner.properties.add("cedar")
        self.engine.state.owner_by_property["cedar"] = owner.player_id
        self.engine._apply_decision(
            buyer, "cedar", Decision(buy_property=True, source="test"), [], 1
        )
        self.assertNotIn("cedar", buyer.properties)
        self.assertEqual(self.engine.state.owner_by_property["cedar"], owner.player_id)

    def test_declining_an_unowned_property_emits_event(self):
        player = self.engine.state.players[0]
        self.engine._apply_decision(
            player, "cedar", Decision(buy_property=False, source="test"), [], 1
        )
        self.assertIn("property_declined", [event["type"] for event in self.engine.events])

    def test_payment_transfers_rent_and_survives_exact_payment(self):
        payer, owner = self.engine.state.players
        payer.cash = 10
        owner.cash = 50
        self.engine._charge(payer, 10, owner, "rent", "rent")
        self.assertEqual(payer.cash, 0)
        self.assertEqual(owner.cash, 60)
        self.assertTrue(payer.active)

    def test_bankruptcy_transfers_property_to_creditor(self):
        payer, creditor = self.engine.state.players
        payer.cash = 4
        payer.properties.add("cedar")
        self.engine.state.owner_by_property["cedar"] = payer.player_id
        self.engine._charge(payer, 10, creditor, "rent", "rent")
        self.assertFalse(payer.active)
        self.assertEqual(payer.cash, 0)
        self.assertEqual(creditor.cash, 904)
        self.assertNotIn("cedar", payer.properties)
        self.assertIn("cedar", creditor.properties)
        self.assertEqual(self.engine.state.owner_by_property["cedar"], creditor.player_id)

    def test_bankruptcy_to_bank_releases_properties(self):
        payer = self.engine.state.players[0]
        payer.cash = 0
        payer.properties.add("lake")
        self.engine.state.owner_by_property["lake"] = payer.player_id
        self.engine._charge(payer, 1, None, "tax", "tax")
        self.assertFalse(payer.active)
        self.assertNotIn("lake", payer.properties)
        self.assertNotIn("lake", self.engine.state.owner_by_property)

    def test_offer_acceptance_transfers_cash_and_ownership(self):
        seller, buyer = self.engine.state.players
        seller.properties.add("cedar")
        self.engine.state.owner_by_property["cedar"] = seller.player_id
        offer = Offer("o1", seller.player_id, buyer.player_id, "cedar", 75, 1, 4)
        self.engine.state.offers.append(offer)
        self.engine._resolve_offer_responses(
            buyer, [{"offer_id": "o1", "decision": "accept"}], [offer], "test"
        )
        self.assertEqual(offer.status, "accepted")
        self.assertEqual(seller.cash, 975)
        self.assertEqual(buyer.cash, 825)
        self.assertIn("cedar", buyer.properties)
        self.assertNotIn("cedar", seller.properties)

    def test_cannot_accept_offer_with_insufficient_cash(self):
        seller, buyer = self.engine.state.players
        seller.properties.add("cedar")
        self.engine.state.owner_by_property["cedar"] = seller.player_id
        buyer.cash = 20
        offer = Offer("o1", seller.player_id, buyer.player_id, "cedar", 75, 1, 4)
        self.engine._resolve_offer_responses(
            buyer, [{"offer_id": "o1", "decision": "accept"}], [offer], "test"
        )
        self.assertEqual(offer.status, "rejected")
        self.assertNotIn("cedar", buyer.properties)

    def test_offer_response_ignores_unknown_ids_and_pending_ignore(self):
        seller, buyer = self.engine.state.players
        offer = Offer("o1", seller.player_id, buyer.player_id, "cedar", 75, 1, 4)
        self.engine._resolve_offer_responses(
            buyer,
            [{"offer_id": "missing", "decision": "accept"}, {"offer_id": "o1", "decision": "ignore"}],
            [offer],
            "test",
        )
        self.assertEqual(offer.status, "pending")

    def test_offer_expires_after_its_deadline(self):
        offer = Offer("o1", "A1", "A2", "cedar", 75, 1, 3)
        self.engine.state.offers.append(offer)
        self.engine._expire_offers(4)
        self.assertEqual(offer.status, "expired")
        self.assertIn("offer_expired", [event["type"] for event in self.engine.events])

    def test_natural_offer_creates_linked_private_message(self):
        seller, buyer = self.engine.state.players
        seller.properties.add("cedar")
        self.engine._send_message(
            seller,
            {
                "to": buyer.player_id,
                "act": "offer",
                "text": "Cedar Street for 75.",
                "offer": {"property_id": "cedar", "price": 75},
            },
            "local_llm_one_shot",
            1,
        )
        offer = self.engine.state.offers[0]
        message = self.engine.state.messages[0]
        self.assertEqual(message.receiver_id, buyer.player_id)
        self.assertEqual(message.offer_id, offer.offer_id)
        self.assertEqual(offer.message_id, message.message_id)
        self.assertTrue(message.generated_by_model)

    def test_invalid_offer_terms_do_not_create_trade(self):
        seller, buyer = self.engine.state.players
        self.engine._send_message(
            seller,
            {
                "to": buyer.player_id,
                "act": "inform",
                "text": "Hello.",
                "offer": {"property_id": "cedar", "price": 0},
            },
            "test",
            1,
        )
        self.assertEqual(self.engine.state.offers, [])
        self.assertEqual(self.engine.state.messages[0].text, "Hello.")

    def test_message_to_unknown_or_self_is_discarded(self):
        sender = self.engine.state.players[0]
        for recipient in ("missing", sender.player_id):
            self.engine._send_message(
                sender, {"to": recipient, "text": "Hello.", "act": "inform"}, "test", 1
            )
        self.assertEqual(self.engine.state.messages, [])

    def test_structured_message_sanitizes_delimiters(self):
        self.engine.state.communication_mode = "structured"
        sender, receiver = self.engine.state.players
        self.engine._send_message(
            sender,
            {
                "to": receiver.player_id,
                "act": "inform",
                "fields": {"note": "a|b=c\nnext"},
            },
            "test",
            1,
        )
        self.assertEqual(self.engine.state.messages[0].text, "INFORM|TO=A2|NOTE=a b c next")

    def test_none_mode_suppresses_requested_messages(self):
        self.engine.state.communication_mode = "none"
        sender, receiver = self.engine.state.players
        self.engine._apply_decision(
            sender,
            "go",
            Decision(message={"to": receiver.player_id, "text": "Hi", "act": "inform"}),
            [],
            1,
        )
        self.assertEqual(self.engine.state.messages, [])

    def test_move_to_start_card_awards_bonus_when_moving(self):
        player = self.engine.state.players[0]
        player.position = 8
        before = player.cash
        self.engine._apply_card(
            player, {"kind": "move_to_start", "amount": 0, "text": "START"}
        )
        self.assertEqual(player.position, 0)
        self.assertEqual(player.cash, before + 50)

    def test_many_seeded_runs_preserve_cash_and_ownership_invariants(self):
        for seed in range(8):
            engine = self.make_engine(seed=seed, max_rounds=3, player_count=4)
            while engine.state.status == "running":
                engine.step()
                state = engine.state
                self.assertTrue(all(player.cash >= 0 for player in state.players))
                for property_id, owner_id in state.owner_by_property.items():
                    self.assertIn(property_id, state.player(owner_id).properties)
                for player in state.players:
                    for property_id in player.properties:
                        self.assertEqual(state.owner_by_property.get(property_id), player.player_id)


if __name__ == "__main__":
    unittest.main()
