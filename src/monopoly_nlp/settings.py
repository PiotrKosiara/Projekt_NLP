"""Load experiment parameters from JSON files, never from Python defaults."""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "app_defaults.json"
USER_SETTINGS_PATH = PROJECT_ROOT / "app_settings.json"


def _read_object(path: Path, *, optional: bool) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if optional:
            return {}
        raise
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Nieprawidłowy plik ustawień {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Plik ustawień {path} musi zawierać obiekt JSON.")
    return value


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key not in result:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _section(settings: dict[str, Any], name: str) -> dict[str, Any]:
    section = settings.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Ustawienie {name} musi być obiektem JSON.")
    return section


def _integer(value: Any, name: str, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Ustawienie {name} musi być liczbą całkowitą od {minimum} do {maximum}.")


def _number(value: Any, name: str, minimum: float, maximum: float) -> None:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"Ustawienie {name} musi być liczbą od {minimum} do {maximum}.")


def _validate(settings: dict[str, Any]) -> None:
    if settings.get("communication_mode") not in {"natural", "none"}:
        raise ValueError("Tryb komunikacji musi być natural albo none.")
    _integer(settings.get("max_rounds"), "max_rounds", 1, 500)
    _integer(settings.get("seed"), "seed", -(2**63), 2**63 - 1)
    _integer(settings.get("player_count"), "player_count", 2, 4)
    if type(settings.get("use_local_model")) is not bool:
        raise ValueError("Ustawienie use_local_model musi być wartością logiczną.")
    endpoint = settings.get("endpoint")
    if not isinstance(endpoint, str):
        raise ValueError("Ustawienie endpoint musi być adresem lokalnego serwera.")
    try:
        parsed = urlparse(endpoint)
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Ustawienie endpoint jest nieprawidłowym adresem URL.") from exc
    if parsed.scheme != "http" or host not in {"localhost", "127.0.0.1", "::1"} or port is None:
        raise ValueError("Ustawienie endpoint musi wskazywać lokalny serwer HTTP z numerem portu.")

    nlp = _section(settings, "nlp")
    _integer(nlp.get("permutations"), "nlp.permutations", 1, 100000)
    _integer(nlp.get("example_count"), "nlp.example_count", 1, 100)

    generation = _section(settings, "generation")
    _number(generation.get("temperature"), "generation.temperature", 0.0, 2.0)
    _integer(generation.get("max_tokens"), "generation.max_tokens", 1, 8192)
    _integer(generation.get("timeout_seconds"), "generation.timeout_seconds", 1, 3600)

    runtime = _section(settings, "runtime")
    models = _section(runtime, "models")
    if not models:
        raise ValueError("Ustawienie runtime.models nie może być puste.")
    for alias, values in models.items():
        if not isinstance(alias, str) or not isinstance(values, dict):
            raise ValueError("Każdy model w runtime.models musi mieć nazwę i ustawienia.")
        _integer(values.get("gpu_layers"), f"runtime.models.{alias}.gpu_layers", 0, 1000)
        _integer(values.get("context_size"), f"runtime.models.{alias}.context_size", 512, 131072)
    if settings.get("model") not in models:
        raise ValueError("Wybrany model nie ma ustawień w runtime.models.")
    if generation["max_tokens"] >= models[settings["model"]]["context_size"]:
        raise ValueError("Limit tokenów odpowiedzi musi być mniejszy niż okno kontekstu wybranego modelu.")
    _integer(runtime.get("parallel"), "runtime.parallel", 1, 64)
    _integer(runtime.get("threads"), "runtime.threads", 0, 256)
    if runtime.get("reasoning") not in {"off", "on", "auto"}:
        raise ValueError("Ustawienie runtime.reasoning musi mieć wartość off, on albo auto.")
    _integer(runtime.get("startup_timeout_seconds"), "runtime.startup_timeout_seconds", 1, 3600)

    agent = _section(settings, "agent")
    _integer(agent.get("recent_message_limit"), "agent.recent_message_limit", 0, 1000)
    _integer(agent.get("message_max_chars"), "agent.message_max_chars", 1, 10000)

    fallback = _section(settings, "fallback")
    for key in (
        "buy_reserve_full_group",
        "buy_reserve_other",
        "offer_cash_reserve",
        "build_cash_reserve",
    ):
        _integer(fallback.get(key), f"fallback.{key}", 0, 1000000)
    _number(fallback.get("offer_price_factor"), "fallback.offer_price_factor", 0.01, 10.0)


def load_settings(
    default_path: Path | None = None,
    user_path: Path | None = None,
) -> dict[str, Any]:
    """Deep-merge optional user overrides over tracked defaults and validate them."""
    defaults = _read_object(Path(default_path) if default_path is not None else DEFAULT_SETTINGS_PATH, optional=False)
    overrides = _read_object(Path(user_path) if user_path is not None else USER_SETTINGS_PATH, optional=True)
    settings = _merge(defaults, overrides)
    _validate(settings)
    return settings


def save_settings(settings: dict[str, Any], user_path: Path | None = None) -> None:
    """Validate and atomically replace the user's local settings file."""
    if not isinstance(settings, dict):
        raise ValueError("Ustawienia muszą być obiektem JSON.")
    complete = _merge(_read_object(DEFAULT_SETTINGS_PATH, optional=False), settings)
    _validate(complete)
    destination = Path(user_path) if user_path is not None else USER_SETTINGS_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(complete, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
