import json
import tempfile
import unittest
from pathlib import Path

from monopoly_nlp.nlp.alignment import _tokens
from monopoly_nlp.nlp.corpus import rows_from_run
from monopoly_nlp.nlp.tokenize import tokenize


class TokenizationTests(unittest.TestCase):
    def test_tokenize_preserves_polish_letters_and_casefolds(self):
        self.assertEqual(tokenize("CENA: Żółć, Łódź!"), ["cena", "żółć", "łódź"])

    def test_external_lexicon_masks_game_terms_but_keeps_negation(self):
        tokens = _tokens("Nie zapłacę 100 USD za Cedar Street.", mask_game_terms=True)
        self.assertIn("nie", tokens)
        self.assertIn("zapłacę", tokens)
        self.assertNotIn("100", tokens)
        self.assertNotIn("usd", tokens)
        self.assertNotIn("cedar", tokens)


class ReplayExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_run(self, run_id="r1", text="Oferuję Cedar Street za 100."):
        path = self.root / f"{run_id}.json"
        payload = {
            "metadata": {"run_id": run_id},
            "final_state": {
                "run_id": run_id,
                "offers": [{
                    "offer_id": "o1",
                    "property_id": "cedar",
                    "price": 100,
                    "status": "accepted",
                }],
                "messages": [{
                    "message_id": "m1",
                    "run_id": run_id,
                    "turn": 2,
                    "sender_id": "A1",
                    "receiver_id": "A2",
                    "text": text,
                    "mode": "natural",
                    "offer_id": "o1",
                    "generated_by_model": True,
                    "fallback_text": False,
                }],
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_run_extraction_returns_alignment_and_offer_fields(self):
        row = rows_from_run(self.write_run())[0]
        self.assertEqual(row["run_id"], "r1")
        self.assertEqual(row["turn"], 2)
        self.assertEqual(row["sender_id"], "A1")
        self.assertEqual(row["receiver_id"], "A2")
        self.assertEqual(row["offer_property_name"], "Cedar Street")
        self.assertEqual(row["offer_price"], 100)
        self.assertEqual(row["offer_status"], "accepted")
        self.assertTrue(row["generated_by_model"])
        self.assertFalse(row["fallback_text"])


if __name__ == "__main__":
    unittest.main()
