import json
import threading
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from monopoly_nlp.agents.local_client import LocalOpenAIClient
from monopoly_nlp.agents.policy import LocalLLMPolicy, SafeLocalPolicy, make_observation, probe_local_model
from monopoly_nlp.domain import Message, Offer
from monopoly_nlp.game.engine import GameEngine
from monopoly_nlp.persistence.replays import ReplayStore
from tests.helpers import make_state


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        self.server.requests.append({
            "path": self.path,
            "headers": dict(self.headers.items()),
            "body": json.loads(raw.decode("utf-8")),
        })
        payload = self.server.response_body
        self.send_response(self.server.response_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, _format, *_args):
        pass


class LocalClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
        cls.server.requests = []
        cls.server.response_status = 200
        cls.server.response_body = b'{"choices":[{"message":{"content":"{\\"ok\\": true}"}}]}'
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        self.server.requests.clear()
        self.server.response_status = 200
        self.server.response_body = b'{"choices":[{"message":{"content":"{\\"ok\\": true}"}}]}'

    def client(self, model="test-model"):
        return LocalOpenAIClient(self.endpoint, model, timeout_seconds=2)

    def test_normalizes_local_server_root(self):
        self.assertEqual(
            LocalOpenAIClient._normalize_endpoint("http://localhost:11435"),
            "http://localhost:11435/v1/chat/completions",
        )

    def test_normalizes_v1_prefix(self):
        self.assertEqual(
            LocalOpenAIClient._normalize_endpoint("http://127.0.0.1:11435/v1/"),
            "http://127.0.0.1:11435/v1/chat/completions",
        )

    def test_keeps_explicit_chat_completions_path(self):
        url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions/"
        self.assertEqual(LocalOpenAIClient._normalize_endpoint(url), url.rstrip("/"))

    def test_strips_query_and_fragment(self):
        actual = LocalOpenAIClient._normalize_endpoint(
            "http://localhost:11435/v1?unused=1#fragment"
        )
        self.assertEqual(actual, "http://localhost:11435/v1/chat/completions")

    def test_rejects_remote_hosts(self):
        for endpoint in (
            "https://api.openai.com/v1",
            "http://192.168.1.20:11435",
            "http://127.0.0.2:11435",
        ):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValueError):
                    LocalOpenAIClient(endpoint, "model")

    def test_rejects_non_http_schemes(self):
        for endpoint in ("file://localhost/model", "ftp://localhost/model"):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValueError):
                    LocalOpenAIClient(endpoint, "model")

    def test_rejects_empty_model_name(self):
        with self.assertRaises(ValueError):
            LocalOpenAIClient(self.endpoint, "  ")

    def test_sends_openai_compatible_chat_request(self):
        self.assertEqual(self.client().chat_json("system", "user"), '{"ok": true}')
        self.assertEqual(len(self.server.requests), 1)
        request = self.server.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["body"]["model"], "test-model")
        self.assertEqual(request["body"]["temperature"], 0.2)
        self.assertEqual(request["body"]["max_tokens"], 240)
        self.assertEqual(
            request["body"]["messages"],
            [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
        )
        self.assertIn("application/json", request["headers"]["Content-Type"])

    def test_accepts_multimodal_style_text_content_parts(self):
        self.server.response_body = (
            b'{"choices":[{"message":{"content":[{"type":"text","text":"{\\"ok\\":"},'
            b'{"type":"text","text":" true}"}]}}]}'
        )
        self.assertEqual(self.client().chat_json("s", "u"), '{"ok": true}')

    def test_rejects_empty_model_response(self):
        self.server.response_body = b'{"choices":[{"message":{"content":"  "}}]}'
        with self.assertRaisesRegex(ValueError, "pust"):
            self.client().chat_json("s", "u")

    def test_surfaces_http_error_body(self):
        self.server.response_status = 404
        self.server.response_body = b'{"error":"model not found"}'
        with self.assertRaisesRegex(RuntimeError, "model not found"):
            self.client().chat_json("s", "u")

    def test_policy_performs_one_real_http_call_and_parses_action(self):
        content = json.dumps({
            "buy_property": False,
            "offer_responses": [],
            "message": None,
        })
        self.server.response_body = json.dumps({
            "choices": [{"message": {"content": content}}],
        }).encode("utf-8")
        state = make_state()
        decision = LocalLLMPolicy(self.client()).decide(
            state, state.players[0], "cedar", [], []
        )
        self.assertFalse(decision.buy_property)
        self.assertEqual(decision.source, "local_llm_one_shot")
        self.assertEqual(len(self.server.requests), 1)

    def test_probe_verifies_json_generation_not_only_http_reachability(self):
        self.server.response_body = (
            b'{"choices":[{"message":{"content":"{\\"local_model_ready\\": true}"}}]}'
        )
        reply = probe_local_model(self.client())
        self.assertIn("local_model_ready", reply)
        self.assertEqual(len(self.server.requests), 1)

    def test_probe_rejects_non_json_output(self):
        self.server.response_body = b'{"choices":[{"message":{"content":"I am ready"}}]}'
        with self.assertRaisesRegex(ValueError, "JSON"):
            probe_local_model(self.client())

    def test_probe_rejects_false_probe_value(self):
        self.server.response_body = (
            b'{"choices":[{"message":{"content":"{\\"local_model_ready\\": false}"}}]}'
        )
        with self.assertRaisesRegex(ValueError, "testu JSON"):
            probe_local_model(self.client())

    def test_one_shot_model_action_runs_through_game_and_is_saved(self):
        action = {
            "buy_property": False,
            "offer_responses": [],
            "message": {
                "to": "A2", "act": "inform", "text": "Hello from local model",
                "fields": {}, "offer": None,
            },
        }
        self.server.response_body = json.dumps({
            "choices": [{"message": {"content": json.dumps(action)}}],
        }).encode("utf-8")
        with tempfile.TemporaryDirectory() as temp:
            store = ReplayStore(Path(temp))
            engine = GameEngine(
                policy=SafeLocalPolicy(LocalLLMPolicy(self.client())),
                communication_mode="natural",
                seed=17,
                max_rounds=2,
                player_count=2,
                store=store,
                model_name="test-model",
            )
            engine.step()
            self.assertEqual(len(self.server.requests), 1)
            self.assertEqual(engine.state.messages[0].text, "Hello from local model")
            self.assertTrue(engine.state.messages[0].generated_by_model)
            saved = store.load(store.path_for(engine.state.run_id))
            self.assertEqual(saved["final_state"]["messages"][0]["text"], "Hello from local model")

    def test_missing_model_uses_visible_fallback_and_records_it(self):
        self.server.response_status = 404
        self.server.response_body = b'{"error":"model not found"}'
        with tempfile.TemporaryDirectory() as temp:
            store = ReplayStore(Path(temp))
            engine = GameEngine(
                policy=SafeLocalPolicy(LocalLLMPolicy(self.client())),
                communication_mode="natural",
                seed=17,
                max_rounds=2,
                player_count=2,
                store=store,
            )
            events = engine.step()
            self.assertEqual(engine.state.decision_fallbacks, 1)
            self.assertIn("model_fallback", {event["type"] for event in events})
            saved = store.load(store.path_for(engine.state.run_id))
            self.assertEqual(saved["metadata"]["decision_fallbacks"], 1)

    def test_observation_keeps_eight_latest_messages_for_this_agent(self):
        state = make_state()
        messages = [
            Message(f"m{i}", "r", 1, i, "A2", "A1", f"msg-{i}", "natural")
            for i in range(12)
        ]
        messages.extend([
            Message("other", "r", 1, 13, "A1", "A2", "not for A1", "natural")
        ])
        observation = make_observation(state, state.players[0], "cedar", [], messages)
        visible = observation["recent_received_messages"]
        self.assertEqual(len(visible), 8)
        self.assertEqual(visible[0]["text"], "msg-4")
        self.assertEqual(visible[-1]["text"], "msg-11")

    def test_structured_offer_observation_has_explicit_terms(self):
        state = make_state(mode="structured")
        offer = Offer("o1", "A2", "A1", "cedar", 75, 1, 4)
        observation = make_observation(state, state.players[0], "go", [offer], [])
        self.assertEqual(observation["incoming_offers"][0]["property"], "cedar")
        self.assertEqual(observation["incoming_offers"][0]["price"], 75)

    def test_natural_offer_observation_leaves_terms_in_message_text(self):
        state = make_state(mode="natural")
        state.messages.append(Message(
            "m1", state.run_id, 1, 1, "A2", "A1", "Cedar for 75", "natural",
        ))
        offer = Offer("o1", "A2", "A1", "cedar", 75, 1, 4, message_id="m1")
        observation = make_observation(state, state.players[0], "go", [offer], [])
        item = observation["incoming_offers"][0]
        self.assertEqual(item["message"], "Cedar for 75")
        self.assertNotIn("price", item)


if __name__ == "__main__":
    unittest.main()
