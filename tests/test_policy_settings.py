"""Check that analysis and agent policy use injected experiment parameters."""

import json
import unittest

from monopoly_nlp.agents.policy import HeuristicPolicy, LocalLLMPolicy, make_observation
from monopoly_nlp.domain import Message
from monopoly_nlp.nlp.alignment import analyze_lexical_alignment
from tests.helpers import make_state


class CapturingClient:
    def __init__(self):
        self.user_prompt = ""

    def chat_json(self, _system_prompt, user_prompt):
        self.user_prompt = user_prompt
        return '{"buy_property": null, "offer_responses": [], "message": null}'


class PolicySettingsTests(unittest.TestCase):
    def test_recent_message_limit_reaches_model_observation(self):
        state = make_state()
        player = state.players[0]
        messages = [
            Message(
                message_id=f"m{index}", run_id=state.run_id, round_no=index,
                turn_no=index, sender_id="A2", receiver_id="A1", text=f"text {index}",
                mode="natural",
            )
            for index in range(4)
        ]
        client = CapturingClient()
        policy = LocalLLMPolicy(client, agent_settings={"recent_message_limit": 2})

        policy.decide(state, player, "go", [], messages)

        observation = json.loads(client.user_prompt.rsplit("\n", 1)[-1])
        self.assertEqual(
            [message["text"] for message in observation["recent_received_messages"]],
            ["text 2", "text 3"],
        )
        self.assertEqual(
            make_observation(state, player, "go", [], messages, recent_message_limit=0)[
                "recent_received_messages"
            ],
            [],
        )

    def test_fallback_buy_reserve_is_configurable(self):
        state = make_state()
        player = state.players[0]
        player.cash = 150
        settings = {
            "buy_reserve_full_group": 100,
            "buy_reserve_other": 100,
            "build_cash_reserve": 0,
        }

        self.assertFalse(HeuristicPolicy(fallback_settings=settings).decide(
            state, player, "cedar", [], []
        ).buy_property)
        settings["buy_reserve_full_group"] = 90
        self.assertTrue(HeuristicPolicy(fallback_settings=settings).decide(
            state, player, "cedar", [], []
        ).buy_property)


class AlignmentSettingsTests(unittest.TestCase):
    def test_custom_permutation_and_example_counts_are_used(self):
        messages = (
            ("A1", "A2", "alpha apple"),
            ("A2", "A1", "alpha apple"),
            ("A1", "A2", "beta cherry"),
            ("A2", "A1", "beta cherry"),
        )
        rows = [
            {
                "run_id": "settings-test", "message_id": f"m{turn}", "turn": turn,
                "sender_id": sender, "receiver_id": receiver,
                "message": text, "communication_mode": "natural", "fallback_text": False,
            }
            for turn, (sender, receiver, text) in enumerate(messages, start=1)
        ]

        result = analyze_lexical_alignment(rows, permutations=7, example_count=1)

        self.assertEqual(result["summary"]["permutation_count"], 7)
        self.assertEqual(result["summary"]["shuffle_eligible_responder_count"], 1)
        self.assertEqual(len(result["examples_low"]), 1)
        self.assertEqual(len(result["examples_high"]), 1)
        self.assertEqual(
            analyze_lexical_alignment(rows, permutations=0, example_count=0)["summary"][
                "permutation_count"
            ],
            0,
        )
        with self.assertRaises(ValueError):
            analyze_lexical_alignment(rows, permutations=-1, example_count=1)


if __name__ == "__main__":
    unittest.main()
