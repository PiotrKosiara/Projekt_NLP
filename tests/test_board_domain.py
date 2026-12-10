import unittest

from monopoly_nlp.board import BOARD, PROPERTY_IDS, SPACE_BY_ID, group_property_ids, rent_for
from monopoly_nlp.domain import Message, Offer, Player


class BoardTests(unittest.TestCase):
    def test_board_has_twenty_unique_spaces(self):
        self.assertEqual(len(BOARD), 20)
        self.assertEqual(len({space.space_id for space in BOARD}), 20)
        self.assertEqual(set(SPACE_BY_ID), {space.space_id for space in BOARD})

    def test_property_ids_include_properties_stations_and_utilities(self):
        expected = {
            space.space_id for space in BOARD
            if space.kind in {"property", "station", "utility"}
        }
        self.assertEqual(set(PROPERTY_IDS), expected)

    def test_property_group_lookup(self):
        self.assertEqual(set(group_property_ids("brown")), {"cedar", "lake"})
        self.assertEqual(group_property_ids("not-a-group"), ())

    def test_normal_property_rent(self):
        self.assertEqual(rent_for(SPACE_BY_ID["cedar"], 8, 1), 10)

    def test_monopoly_group_doubles_property_rent(self):
        self.assertEqual(rent_for(SPACE_BY_ID["cedar"], 8, 2), 20)

    def test_station_rent_scales_with_station_count(self):
        station = SPACE_BY_ID["station_n"]
        self.assertEqual(rent_for(station, 8, 1), 22)
        self.assertEqual(rent_for(station, 8, 2), 44)

    def test_utility_rent_uses_dice_and_never_zero(self):
        utility = SPACE_BY_ID["waterworks"]
        self.assertEqual(rent_for(utility, 9, 1), 36)
        self.assertEqual(rent_for(utility, 0, 0), 1)


class DomainSerializationTests(unittest.TestCase):
    def test_player_serialization_sorts_properties(self):
        player = Player("A1", "Ada", "#ffffff", properties={"lake", "cedar"})
        self.assertEqual(player.to_dict()["properties"], ["cedar", "lake"])

    def test_message_serialization_preserves_unicode_and_metadata(self):
        message = Message(
            "m1", "r1", 2, 5, "A1", "A2", "Oferuję Cedar Street za 75 zł.",
            "natural", offer_id="o1",
            generated_by_model=True, context={"sender_cash": 600},
        )
        saved = message.to_dict()
        self.assertEqual(saved["text"], "Oferuję Cedar Street za 75 zł.")
        self.assertEqual(saved["offer_id"], "o1")
        self.assertEqual(saved["context"], {"sender_cash": 600})
        self.assertNotIn("act_hint", saved)

    def test_offer_serialization_preserves_status_and_turns(self):
        offer = Offer(
            "o1", "A1", "A2", "cedar", 75, 4, 8,
            status="accepted", message_id="m1", response_source="local_llm_one_shot",
        )
        saved = offer.to_dict()
        self.assertEqual(saved["status"], "accepted")
        self.assertEqual(saved["created_turn"], 4)
        self.assertEqual(saved["expires_turn"], 8)
        self.assertEqual(saved["response_source"], "local_llm_one_shot")


if __name__ == "__main__":
    unittest.main()
