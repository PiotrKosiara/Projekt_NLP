import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from monopoly_nlp.nlp.corpus import (
    all_corpus_rows,
    corpus_statistics,
    export_corpus_csv,
    game_outcome_statistics,
    rows_from_run,
)
from monopoly_nlp.nlp.intents import (
    INTENTS,
    TfidfNaiveBayes,
    classification_metrics,
    classify_regex,
    evaluate_grouped,
    export_annotations,
    read_annotations,
)
from monopoly_nlp.nlp.language_model import AddOneBigramModel, evaluate_bigram_model
from monopoly_nlp.nlp.tokenize import (
    extract_numbers,
    extract_property_mentions,
    has_explicit_amount,
    normalized_surface,
    tokenize,
)


class TokenizationTests(unittest.TestCase):
    def test_tokenize_preserves_polish_letters_and_casefolds(self):
        self.assertEqual(tokenize("CENA: Żółć, Łódź!"), ["cena", "żółć", "łódź"])

    def test_number_extraction_handles_decimal_separators(self):
        self.assertEqual(extract_numbers("Cena 125,5 albo 130.25 zł"), ["125,5", "130.25"])

    def test_number_extraction_does_not_match_digits_inside_words(self):
        self.assertEqual(extract_numbers("A2 i pole7, ale 42 zł"), ["42"])

    def test_explicit_amount_detects_and_rejects_numbers(self):
        self.assertTrue(has_explicit_amount("Proponuję 80 zł."))
        self.assertFalse(has_explicit_amount("Mam tę nieruchomość."))

    def test_property_mentions_match_names_and_ids(self):
        self.assertEqual(extract_property_mentions("Kupię CEDAR STREET i old town"), ["cedar", "old_town"])

    def test_property_mentions_use_word_boundaries(self):
        self.assertEqual(extract_property_mentions("cedars are green"), [])

    def test_surface_normalization_keeps_words_but_normalizes_spacing(self):
        self.assertEqual(normalized_surface("  CENA\n   80  "), "cena 80")


class IntentClassifierTests(unittest.TestCase):
    def test_regex_baseline_classifies_each_supported_intent(self):
        examples = {
            "offer": "Oferuję Cedar Street za 80.",
            "request": "Proszę, oddaj mi to pole.",
            "inform": "Posiadam Lake Road.",
            "question": "Czy masz Cedar Street?",
            "accept": "Zgoda, biorę.",
            "reject": "Nie zgadzam się.",
            "other": "Dobra pogoda.",
        }
        for expected, text in examples.items():
            with self.subTest(expected=expected):
                self.assertEqual(classify_regex(text), expected)

    def test_regex_prefers_rejection_when_message_contains_offer_cue(self):
        self.assertEqual(classify_regex("Nie przyjmuję tej oferty."), "reject")

    def test_naive_bayes_learns_simple_examples(self):
        model = TfidfNaiveBayes().fit([
            ("Oferuję Cedar Street za 80", "offer"),
            ("Sprzedam Lake Road", "offer"),
            ("Czy kupisz Cedar Street?", "question"),
            ("Ile zapłacisz za pole?", "question"),
            ("Nie zgadzam się", "reject"),
            ("Odrzucam tę ofertę", "reject"),
        ])
        self.assertEqual(model.predict("Oferuję Lake Road za 90"), "offer")
        self.assertEqual(model.predict("Czy kupisz tę nieruchomość?"), "question")

    def test_naive_bayes_handles_unseen_words_and_empty_text(self):
        model = TfidfNaiveBayes().fit([
            ("Oferuję pole", "offer"),
            ("Czy kupisz", "question"),
            ("Odrzucam", "reject"),
        ])
        self.assertIn(model.predict("niespotykany token"), INTENTS)
        self.assertIn(model.predict(""), {"offer", "question", "reject"})

    def test_naive_bayes_ignores_unknown_labels(self):
        model = TfidfNaiveBayes().fit([("propozycja", "offer"), ("x", "invalid")])
        self.assertEqual(model.labels, ("offer",))

    def test_naive_bayes_rejects_empty_training_data(self):
        with self.assertRaises(ValueError):
            TfidfNaiveBayes().fit([("x", "not-an-intent")])

    def test_classification_metrics_include_confusion_matrix(self):
        result = classification_metrics(["offer", "reject"], ["offer", "accept"])
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["confusion_matrix"]["reject"]["accept"], 1)
        self.assertGreaterEqual(result["macro_f1"], 0.0)
        self.assertLessEqual(result["macro_f1"], 1.0)

    def test_classification_metrics_empty_input_is_defined(self):
        result = classification_metrics([], [])
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["macro_f1"], 0.0)

    def test_classification_metrics_reject_length_mismatch(self):
        with self.assertRaisesRegex(ValueError, "musi być taka sama"):
            classification_metrics(["offer", "reject"], ["offer"])

    def test_grouped_evaluation_never_splits_a_run(self):
        rows = [
            {"run_id": "run-a", "message": "Oferuję pole", "gold_intent": "offer"},
            {"run_id": "run-b", "message": "Czy kupisz?", "gold_intent": "question"},
            {"run_id": "run-c", "message": "Zgoda", "gold_intent": "accept"},
            {"run_id": "run-d", "message": "Odrzucam", "gold_intent": "reject"},
        ]
        result = evaluate_grouped(rows, test_fraction=0.25)
        self.assertNotIn("error", result)
        self.assertFalse(set(result["train_runs"]) & set(result["test_runs"]))
        self.assertEqual(result["test_runs"], ["run-d"])

    def test_grouped_evaluation_requires_two_runs(self):
        result = evaluate_grouped([
            {"run_id": "only", "message": "Oferuję pole", "gold_intent": "offer"}
        ])
        self.assertIn("error", result)


class BigramLanguageModelTests(unittest.TestCase):
    def test_fit_counts_tokens_and_adds_boundaries(self):
        model = AddOneBigramModel().fit(["a b", "a b"])
        self.assertEqual(model.unigrams["<s>"], 2)
        self.assertEqual(model.bigrams[("<s>", "a")], 2)
        self.assertEqual(model.bigrams[("b", "</s>")], 2)
        self.assertIn("<unk>", model.vocabulary)

    def test_add_one_perplexity_is_finite_for_seen_and_unseen_text(self):
        model = AddOneBigramModel().fit(["a b", "a b"])
        seen = model.perplexity(["a b"])
        unseen = model.perplexity(["b a"])
        self.assertTrue(math.isfinite(seen))
        self.assertTrue(math.isfinite(unseen))
        self.assertGreaterEqual(seen, 1.0)
        self.assertGreater(unseen, seen)

    def test_empty_model_and_empty_evaluation_are_safe(self):
        self.assertEqual(AddOneBigramModel().perplexity([""]), 0.0)
        model = AddOneBigramModel().fit([""])
        self.assertEqual(model.perplexity([""]), 2.0)

    def test_evaluator_splits_whole_runs(self):
        rows = [
            {"run_id": "a", "communication_mode": "natural", "message": "a b"},
            {"run_id": "b", "communication_mode": "structured", "message": "a c"},
            {"run_id": "c", "communication_mode": "natural", "message": "b c"},
            {"run_id": "d", "communication_mode": "structured", "message": "c d"},
        ]
        result = evaluate_bigram_model(rows, test_fraction=0.25)
        self.assertNotIn("error", result)
        self.assertFalse(set(result["train_runs"]) & set(result["test_runs"]))
        self.assertEqual(result["test_runs"], ["d"])
        self.assertTrue(all(v["perplexity"] >= 1 for v in result["perplexity_by_mode"].values()))

    def test_evaluator_requires_two_nonempty_runs(self):
        result = evaluate_bigram_model([{"run_id": "a", "message": "one"}])
        self.assertIn("error", result)


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_run(self, run_id="r1", text="Oferuję Cedar Street za 100."):
        path = self.root / f"{run_id}.json"
        payload = {
            "metadata": {
                "run_id": run_id, "seed": 1, "communication_mode": "natural",
                "max_rounds": 5, "started_at": "now", "model_name": "fake",
                "local_endpoint": "", "status": "complete", "winner_id": "A1",
                "decision_fallbacks": 0,
            },
            "final_state": {
                "run_id": run_id,
                "turn_count": 8,
                "players": [
                    {"player_id": "A1", "active": True, "cash": 800, "properties": ["cedar"]},
                    {"player_id": "A2", "active": True, "cash": 700, "properties": []},
                ],
                "offers": [{
                    "offer_id": "o1", "sender_id": "A1", "receiver_id": "A2",
                    "property_id": "cedar", "price": 100, "created_turn": 2,
                    "expires_turn": 6, "status": "accepted", "message_id": "m1",
                    "response_source": "local_llm_one_shot",
                }],
                "messages": [{
                    "message_id": "m1", "run_id": run_id, "round": 1, "turn": 2,
                    "sender_id": "A1", "receiver_id": "A2", "text": text,
                    "mode": "natural", "act_hint": "offer", "offer_id": "o1",
                    "generated_by_model": True, "fallback_text": False,
                    "context": {"sender_cash": 900, "receiver_cash": 900,
                                "sender_properties": ["cedar"], "receiver_properties": [],
                                "landing_space_id": "cedar"},
                }],
            },
            "frames": [{
                "events": [{
                    "type": "offer_accepted", "turn": 5, "detail": {"offer_id": "o1"}
                }],
            }],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_run_to_corpus_extracts_offer_terms_and_response_delay(self):
        row = rows_from_run(self.write_run())[0]
        self.assertEqual(row["offer_property_name"], "Cedar Street")
        self.assertTrue(row["offer_property_mentioned"])
        self.assertTrue(row["offer_price_mentioned"])
        self.assertTrue(row["offer_terms_both_mentioned"])
        self.assertTrue(row["explicit_amount"])
        self.assertEqual(row["response_delay_turns"], 3)
        self.assertEqual(row["sender_cash_at_send"], 900)

    def test_offer_price_metric_does_not_confuse_other_numbers_with_price(self):
        row = rows_from_run(self.write_run(text="7 is my lucky number."))[0]
        self.assertEqual(row["numbers_in_text"], "7")
        self.assertFalse(row["explicit_amount"])
        self.assertFalse(row["offer_price_mentioned"])

    def test_corpus_statistics_cover_acceptance_and_modes(self):
        rows = [
            {"message": "a b", "communication_mode": "natural", "offer_id": "1",
             "offer_status": "accepted", "explicit_amount": True,
             "offer_property_mentioned": True, "offer_price_mentioned": True,
             "offer_terms_both_mentioned": True},
            {"message": "a b", "communication_mode": "natural", "offer_id": "2",
             "offer_status": "rejected", "explicit_amount": False,
             "offer_property_mentioned": False, "offer_price_mentioned": False,
             "offer_terms_both_mentioned": False},
            {"message": "b c", "communication_mode": "structured", "offer_id": "",
             "offer_status": "", "explicit_amount": False},
        ]
        stats = corpus_statistics(rows)
        self.assertEqual(stats["messages"], 3)
        self.assertEqual(stats["offers_resolved"], 2)
        self.assertEqual(stats["acceptance_rate"], 0.5)
        self.assertEqual(stats["p_accept_given_explicit_amount"], 1.0)
        self.assertEqual(stats["by_mode"]["natural"]["offers"], 2)
        self.assertIn(("a b", 2), stats["bigrams"])
        self.assertTrue(stats["collocations_pmi"])

    def test_corpus_statistics_empty_data_has_zero_rates(self):
        stats = corpus_statistics([])
        self.assertEqual(stats["messages"], 0)
        self.assertEqual(stats["acceptance_rate"], 0.0)
        self.assertEqual(stats["by_mode"], {})

    def test_csv_export_is_utf8_bom_and_keeps_columns(self):
        destination = self.root / "reports" / "corpus.csv"
        rows = [{"message_id": "m1", "message": "Żółć", "gold_intent": ""}]
        export_corpus_csv(destination, rows)
        raw = destination.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            data = list(csv.DictReader(stream))
        self.assertEqual(data[0]["message"], "Żółć")

    def test_corrupt_run_is_skipped_during_bulk_read(self):
        valid = self.write_run()
        bad = self.root / "bad.json"
        bad.write_text("{", encoding="utf-8")
        self.assertEqual(len(all_corpus_rows([valid, bad])), 1)

    def test_game_outcomes_are_grouped_by_mode(self):
        path = self.write_run()
        results = game_outcome_statistics([path])
        natural = results["by_mode"]["natural"]
        self.assertEqual(natural["runs"], 1)
        self.assertEqual(natural["mean_survivors"], 2.0)
        self.assertEqual(natural["accepted_offers_per_100_turns"], 12.5)

    def test_annotation_template_starts_unlabeled_and_can_be_read(self):
        path = self.root / "annotation.csv"
        export_annotations(path, [{
            "message_id": "m1", "run_id": "r1", "message": "Żółć",
            "gold_intent": "offer",
        }])
        rows = read_annotations(path)
        self.assertEqual(rows[0]["message"], "Żółć")
        self.assertEqual(rows[0]["gold_intent"], "")


if __name__ == "__main__":
    unittest.main()
