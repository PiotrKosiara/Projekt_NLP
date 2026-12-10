import json
import tempfile
import unittest
from pathlib import Path

from monopoly_nlp.persistence.replays import ReplayStore


class ReplayStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ReplayStore(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def sample_state(self, run_id="run-a"):
        return {
            "run_id": run_id,
            "seed": 42,
            "communication_mode": "natural",
            "max_rounds": 5,
            "started_at": "2026-12-09T12:00:00+00:00",
            "model_name": "local-test",
            "local_endpoint": "http://localhost:11435/v1/chat/completions",
            "status": "running",
            "winner_id": None,
            "decision_fallbacks": 0,
            "messages": [{"text": "Żółć"}],
            "offers": [],
        }

    def test_save_and_load_round_trip_unicode_and_metadata(self):
        state = self.sample_state()
        frames = [{"turn": 0, "events": [], "snapshot": {"players": []}}]
        path = self.store.save(state, frames)
        loaded = self.store.load(path)
        self.assertEqual(loaded["final_state"], state)
        self.assertEqual(loaded["frames"], frames)
        self.assertEqual(loaded["metadata"]["model_name"], "local-test")
        self.assertIn("saved_at", loaded)

    def test_replay_records_the_parameters_used_for_the_run(self):
        parameters = {"generation": {"temperature": 0.65, "max_tokens": 321}, "agent": {"recent_message_limit": 12}}
        path = self.store.save(self.sample_state(), [], experiment_settings=parameters)
        self.assertEqual(self.store.load(path)["metadata"]["experiment_settings"], parameters)

    def test_save_is_atomic_and_removes_temporary_file(self):
        path = self.store.save(self.sample_state(), [])
        self.assertTrue(path.exists())
        self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_save_overwrites_same_run_file(self):
        first = self.sample_state()
        path = self.store.save(first, [])
        second = self.sample_state()
        second["seed"] = 99
        self.store.save(second, [])
        self.assertEqual(self.store.load(path)["final_state"]["seed"], 99)

    def test_list_runs_returns_saved_json_files(self):
        first = self.store.save(self.sample_state("run-a"), [])
        second = self.store.save(self.sample_state("run-b"), [])
        listed = self.store.list_runs()
        self.assertEqual(set(listed), {first, second})

    def test_loader_surfaces_invalid_json(self):
        path = Path(self.temp.name) / "broken.json"
        path.write_text("{", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.store.load(path)


if __name__ == "__main__":
    unittest.main()
