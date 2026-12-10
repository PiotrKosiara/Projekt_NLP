import json
import tempfile
import unittest
from pathlib import Path

from monopoly_nlp.settings import load_settings, save_settings


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.user_path = Path(self.temp.name) / "app_settings.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_user_file_uses_tracked_defaults(self):
        settings = load_settings(user_path=self.user_path)
        self.assertEqual(settings["nlp"]["permutations"], 1000)
        self.assertEqual(settings["nlp"]["example_count"], 3)
        self.assertEqual(settings["generation"]["max_tokens"], 240)
        self.assertEqual(settings["runtime"]["models"]["qwen3-14b"]["context_size"], 4096)
        self.assertEqual(settings["communication_mode"], "natural")

    def test_legacy_flat_keys_and_nested_override_merge_without_dropping_defaults(self):
        self.user_path.write_text(json.dumps({
            "communication_mode": "none",
            "max_rounds": 87,
            "seed": 13,
            "model": "qwen3-32b-q3",
            "runtime": {"models": {"qwen3-32b-q3": {"gpu_layers": 24}}},
            "nlp": {"permutations": 250},
        }), encoding="utf-8")
        settings = load_settings(user_path=self.user_path)
        self.assertEqual(settings["communication_mode"], "none")
        self.assertEqual(settings["max_rounds"], 87)
        self.assertEqual(settings["seed"], 13)
        self.assertEqual(settings["nlp"]["permutations"], 250)
        self.assertEqual(settings["nlp"]["example_count"], 3)
        self.assertEqual(settings["runtime"]["models"]["qwen3-32b-q3"]["gpu_layers"], 24)
        self.assertEqual(settings["runtime"]["models"]["qwen3-32b-q3"]["context_size"], 3072)
        self.assertEqual(settings["runtime"]["models"]["qwen3-14b"]["context_size"], 4096)

    def test_save_round_trip_preserves_all_sections(self):
        settings = load_settings(user_path=self.user_path)
        settings["generation"]["temperature"] = 0.6
        settings["agent"]["recent_message_limit"] = 12
        save_settings(settings, user_path=self.user_path)
        saved = json.loads(self.user_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["generation"]["temperature"], 0.6)
        self.assertEqual(saved["agent"]["recent_message_limit"], 12)
        self.assertEqual(load_settings(user_path=self.user_path), saved)

    def test_invalid_value_does_not_replace_existing_file(self):
        settings = load_settings(user_path=self.user_path)
        save_settings(settings, user_path=self.user_path)
        original = self.user_path.read_bytes()
        settings["nlp"]["permutations"] = True
        with self.assertRaisesRegex(ValueError, "nlp.permutations"):
            save_settings(settings, user_path=self.user_path)
        self.assertEqual(self.user_path.read_bytes(), original)
        self.assertEqual(list(self.user_path.parent.glob(".*.tmp")), [])

    def test_remote_endpoint_is_rejected(self):
        self.user_path.write_text(json.dumps({"endpoint": "https://example.com/v1"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "endpoint"):
            load_settings(user_path=self.user_path)

if __name__ == "__main__":
    unittest.main()
