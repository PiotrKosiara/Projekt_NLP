"""Short, deterministic character profiles assigned to agents at game start."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentPersona:
    role: str
    trait: str


PERSONAS = (
    AgentPersona("Industrialista", "Zwykle szukasz dobrych okazji i twardo negocjujesz cenę."),
    AgentPersona("Ostrożny inwestor", "Pilnujesz rezerwy gotówki i unikasz słabych inwestycji."),
    AgentPersona("Kolekcjoner", "Najbardziej cenisz kompletowanie grup kolorów."),
    AgentPersona("Budowniczy", "Chętnie rozwijasz pełne grupy, jeśli wzrost czynszu uzasadnia koszt."),
    AgentPersona("Negocjator", "Szukasz wymian korzystnych dla obu stron."),
    AgentPersona("Ryzykant", "Chętnie podejmujesz odważne inwestycje, jeśli możliwy zysk jest duży."),
    AgentPersona("Łowca okazji", "Szybko wychwytujesz pola z dobrym stosunkiem ceny do czynszu."),
    AgentPersona("Dyplomata", "Budujesz zaufanie i składasz uprzejme, konkretne propozycje."),
    AgentPersona("Spekulant", "Wypatrujesz nieruchomości, które mogą dać przewagę w dalszej grze."),
    AgentPersona("Rentier", "Stawiasz na stabilny dochód i wysokie czynsze."),
    AgentPersona("Twardy gracz", "Nie akceptujesz słabych ofert i chronisz wartość swojego majątku."),
    AgentPersona("Przedsiębiorca", "Szybko wykorzystujesz okazje, ale porównujesz koszt z korzyścią."),
)


def choose_personas(seed: int, count: int) -> list[AgentPersona]:
    """Choose distinct profiles without changing the game's dice/card RNG sequence."""
    persona_rng = random.Random(seed ^ 0x5EED5EED)
    return persona_rng.sample(PERSONAS, k=count)
