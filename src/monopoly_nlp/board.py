"""A compact 20-space board with deterministic, intentionally simple rules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoardSpace:
    space_id: str
    name: str
    kind: str
    price: int = 0
    rent: int = 0
    group: str = ""
    color: str = "#d8dee8"


BOARD: tuple[BoardSpace, ...] = (
    BoardSpace("go", "START", "start", color="#e9f4e8"),
    BoardSpace("cedar", "Cedar Street", "property", 60, 10, "brown", "#8d5b3e"),
    BoardSpace("community_1", "Community", "community", color="#d9f0e9"),
    BoardSpace("lake", "Lake Road", "property", 80, 14, "brown", "#8d5b3e"),
    BoardSpace("tax_1", "City Tax", "tax", rent=45, color="#f7e1df"),
    BoardSpace("station_n", "North Station", "station", 110, 22, "station", "#64748b"),
    BoardSpace("market", "Market Street", "property", 100, 18, "blue", "#66a6d9"),
    BoardSpace("chance_1", "Chance", "chance", color="#fff0c2"),
    BoardSpace("old_town", "Old Town", "property", 120, 22, "blue", "#66a6d9"),
    BoardSpace("parking", "Free Parking", "parking", color="#e9edf6"),
    BoardSpace("garden", "Garden Avenue", "property", 140, 27, "pink", "#c779a7"),
    BoardSpace("waterworks", "Water Works", "utility", 130, 0, "utility", "#46a7a5"),
    BoardSpace("community_2", "Community", "community", color="#d9f0e9"),
    BoardSpace("university", "University Avenue", "property", 160, 32, "pink", "#c779a7"),
    BoardSpace("tax_2", "Income Tax", "tax", rent=65, color="#f7e1df"),
    BoardSpace("chance_2", "Chance", "chance", color="#fff0c2"),
    BoardSpace("harbor", "Harbor Street", "property", 180, 39, "orange", "#ed9756"),
    BoardSpace("station_s", "South Station", "station", 150, 30, "station", "#64748b"),
    BoardSpace("king", "King Street", "property", 200, 46, "orange", "#ed9756"),
    BoardSpace("city_hall", "City Hall", "property", 220, 55, "orange", "#ed9756"),
)

SPACE_BY_ID = {space.space_id: space for space in BOARD}
PROPERTY_IDS = tuple(space.space_id for space in BOARD if space.kind in {"property", "station", "utility"})
GO_BONUS = 50

MAX_HOUSES = 4
HOTEL_LEVEL = 5
BUILDING_COSTS = {
    "brown": 50,
    "blue": 50,
    "pink": 100,
    "orange": 100,
}
RENT_MULTIPLIERS = {0: 2, 1: 3, 2: 4, 3: 6, 4: 8, HOTEL_LEVEL: 12}


def rent_for(
    space: BoardSpace,
    dice_total: int,
    owner_count_in_group: int,
    building_level: int = 0,
) -> int:
    if space.kind == "utility":
        return max(1, dice_total * 4)
    if space.kind == "station":
        return space.rent * max(1, owner_count_in_group)
    if space.kind == "property":
        if building_level > 0:
            return space.rent * RENT_MULTIPLIERS[min(building_level, HOTEL_LEVEL)]
        group_size = len(group_property_ids(space.group))
        if owner_count_in_group >= group_size:
            return space.rent * RENT_MULTIPLIERS[0]
    return space.rent


def group_property_ids(group: str) -> tuple[str, ...]:
    return tuple(space.space_id for space in BOARD if space.group == group)


def color_property_ids(group: str) -> tuple[str, ...]:
    return tuple(space.space_id for space in BOARD if space.group == group and space.kind == "property")


def building_cost(group: str) -> int:
    return BUILDING_COSTS.get(group, 100)


def available_build_actions(
    player_id: str,
    owner_by_property: dict[str, str],
    buildings_by_property: dict[str, int],
) -> list[dict[str, int | str]]:
    """Return legal one-step house or hotel actions for the player's complete sets."""
    groups = sorted({space.group for space in BOARD if space.kind == "property"})
    actions: list[dict[str, int | str]] = []
    for group in groups:
        property_ids = color_property_ids(group)
        if not property_ids or any(owner_by_property.get(property_id) != player_id for property_id in property_ids):
            continue

        levels = {property_id: max(0, int(buildings_by_property.get(property_id, 0))) for property_id in property_ids}
        equivalent_houses = {
            property_id: (MAX_HOUSES if level >= HOTEL_LEVEL else level)
            for property_id, level in levels.items()
        }
        least_developed = min(equivalent_houses.values())
        cost = building_cost(group)
        for property_id in property_ids:
            level = levels[property_id]
            space = SPACE_BY_ID[property_id]
            if level < MAX_HOUSES and level + 1 <= least_developed + 1:
                actions.append({
                    "property_id": property_id,
                    "building": "house",
                    "cost": cost,
                    "current_rent": rent_for(space, 0, len(property_ids), level),
                    "new_rent": rent_for(space, 0, len(property_ids), level + 1),
                })
            elif level == MAX_HOUSES and least_developed == MAX_HOUSES:
                actions.append({
                    "property_id": property_id,
                    "building": "hotel",
                    "cost": cost,
                    "current_rent": rent_for(space, 0, len(property_ids), level),
                    "new_rent": rent_for(space, 0, len(property_ids), HOTEL_LEVEL),
                })
    return actions
