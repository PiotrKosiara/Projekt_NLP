"""Unicode-safe tokenizer used by replay text analysis."""

from __future__ import annotations

import re


TOKEN_RE = re.compile(r"[\w]+(?:['’][\w]+)?", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]
