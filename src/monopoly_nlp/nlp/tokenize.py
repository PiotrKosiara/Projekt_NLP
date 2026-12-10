"""Unicode-safe tokenization and small regular-expression features."""

from __future__ import annotations

import re

from ..board import BOARD


TOKEN_RE = re.compile(r"[\w]+(?:['’][\w]+)?", flags=re.UNICODE)
NUMBER_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def extract_numbers(text: str) -> list[str]:
    return NUMBER_RE.findall(text)


def has_explicit_amount(text: str) -> bool:
    return bool(NUMBER_RE.search(text))


def extract_property_mentions(text: str) -> list[str]:
    normalized = text.casefold()
    matches = []
    for space in BOARD:
        if space.kind not in {"property", "station", "utility"}:
            continue
        aliases = (space.name.casefold(), space.space_id.replace("_", " ").casefold())
        if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized) for alias in aliases):
            matches.append(space.space_id)
    return matches


def normalized_surface(text: str) -> str:
    """Normalize case and whitespace without erasing the original message."""
    return " ".join(text.casefold().split())
