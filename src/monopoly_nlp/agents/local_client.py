"""Minimal OpenAI-compatible client restricted to loopback/local inference servers."""

from __future__ import annotations

import json
import urllib.error
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class LocalOpenAIClient:
    def __init__(self, endpoint: str, model: str, timeout_seconds: int = 45):
        self.endpoint = self._normalize_endpoint(endpoint)
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        if not self.model:
            raise ValueError("Wpisz nazwę lokalnego modelu.")

    @staticmethod
    def _normalize_endpoint(endpoint: str) -> str:
        parsed = urlparse(endpoint.strip())
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Adres modelu musi wskazywać localhost lub 127.0.0.1. Zdalne API jest wyłączone.")
        path = parsed.path.rstrip("/")
        if path.endswith("/chat/completions"):
            final_path = path
        elif path.endswith("/v1"):
            final_path = path + "/chat/completions"
        else:
            final_path = path + "/v1/chat/completions"
        return parsed._replace(path=final_path, params="", query="", fragment="").geturl()

    def chat_json(self, system_prompt: str, user_prompt: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.2,
                "max_tokens": 240,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            response_text = error.read().decode("utf-8", errors="replace").strip()
            try:
                error_data = json.loads(response_text)
                if isinstance(error_data, dict):
                    error_detail = error_data.get("error", error_data)
                    if isinstance(error_detail, dict):
                        response_text = str(error_detail.get("message", response_text))
                    elif isinstance(error_detail, str):
                        response_text = error_detail
            except json.JSONDecodeError:
                pass
            raise RuntimeError(
                f"Lokalny serwer llama.cpp zwrócił HTTP {error.code}: {response_text or error.reason}"
            ) from error
        content = result["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Lokalny model zwrócił pustą odpowiedź.")
        return content.strip()
