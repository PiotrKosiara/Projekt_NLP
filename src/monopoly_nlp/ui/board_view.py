"""Reusable Canvas renderer for live games and saved replays."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any

from ..board import BOARD, GO_BONUS, rent_for


class BoardView(ttk.Frame):
    TILE = 88
    MARGIN = 14

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, width=6 * self.TILE + 2 * self.MARGIN,
                                height=6 * self.TILE + 2 * self.MARGIN,
                                background="#eef2ed", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

    def show(self, state: dict[str, Any] | None) -> None:
        self.canvas.delete("all")
        self._draw_board()
        if not state:
            self._draw_center("Uproszczone Monopoly", "Rozpocznij grę albo wczytaj powtórkę")
            return
        owners = state.get("owner_by_property", {})
        buildings = state["buildings_by_property"]
        for index, space in enumerate(BOARD):
            self._draw_space(
                index,
                space,
                owners.get(space.space_id),
                owners,
                int(buildings.get(space.space_id, 0)),
            )
        for index, player in enumerate(state.get("players", [])):
            if player.get("active", True):
                self._draw_player(player, index)
        last_roll = state.get("last_roll")
        roll_text = "Rzut: " + (" + ".join(str(value) for value in last_roll) if last_roll else "—")
        mode = {"none": "bez komunikacji", "structured": "protokół strukturalny", "natural": "język naturalny"}.get(
            state.get("communication_mode", ""), state.get("communication_mode", "")
        )
        alive = sum(1 for player in state.get("players", []) if player.get("active", True))
        text = f"Runda {state.get('round', 1)} / {state.get('max_rounds', '?')}\n{roll_text}\nTryb: {mode}\nAktywni gracze: {alive}"
        if state.get("status") != "running":
            winner = state.get("winner_id") or "—"
            text += f"\nKoniec gry · zwycięzca: {winner}"
        self._draw_center("Monopoly NLP", text)

    def _coordinates(self, index: int) -> tuple[int, int]:
        if index <= 5:
            return index, 0
        if index <= 9:
            return 5, index - 5
        if index <= 15:
            return 15 - index, 5
        return 0, 20 - index

    def _draw_board(self) -> None:
        x0 = self.MARGIN
        y0 = self.MARGIN
        outer = 6 * self.TILE
        self.canvas.create_rectangle(x0, y0, x0 + outer, y0 + outer,
                                     fill="#f7f8f6", outline="#83918a", width=2)
        inner = self.TILE
        self.canvas.create_rectangle(x0 + inner, y0 + inner, x0 + outer - inner,
                                     y0 + outer - inner, fill="#f7f8f6", outline="#d9dfd9")

    def _draw_space(
        self,
        index: int,
        space,
        owner_id: str | None,
        owners: dict[str, str],
        building_level: int = 0,
    ) -> None:
        col, row = self._coordinates(index)
        x1 = self.MARGIN + col * self.TILE
        y1 = self.MARGIN + row * self.TILE
        x2, y2 = x1 + self.TILE - 3, y1 + self.TILE - 3
        border = "#738079"
        self.canvas.create_rectangle(x1, y1, x2, y2, fill="#ffffff", outline=border, width=1)
        if space.group:
            self.canvas.create_rectangle(x1 + 1, y1 + 1, x2 - 1, y1 + 11,
                                         fill=space.color, outline=space.color)
        if building_level:
            badge_x = x2 - 17
            badge_y = y1 + 1
            hotel = building_level >= 5
            badge_color = "#bd3c35" if hotel else "#32834a"
            self.canvas.create_polygon(
                badge_x, badge_y + 5,
                badge_x + 7, badge_y,
                badge_x + 14, badge_y + 5,
                fill=badge_color,
                outline=badge_color,
            )
            self.canvas.create_rectangle(
                badge_x + 2, badge_y + 5, badge_x + 12, badge_y + 11,
                fill=badge_color, outline=badge_color,
            )
            self.canvas.create_text(
                badge_x + 7, badge_y + 8,
                text="H" if hotel else str(building_level),
                font=("Segoe UI", 5, "bold"),
                fill="#ffffff",
            )
        if owner_id:
            self.canvas.create_rectangle(x1 + 3, y2 - 9, x2 - 3, y2 - 3,
                                         fill=self._player_color(owner_id), outline="")
        title = space.name.replace(" ", "\n", 1) if len(space.name) > 15 else space.name
        self.canvas.create_text((x1 + x2) / 2, y1 + 33, text=title, width=self.TILE - 8,
                                font=("Segoe UI", 7, "bold"), justify="center", fill="#24352d")
        if space.kind == "start":
            details = f"Bonus ${GO_BONUS}"
        elif space.kind == "utility":
            details = f"${space.price} · rent 4× dice"
        elif space.price:
            group_ids = {
                candidate.space_id
                for candidate in BOARD
                if candidate.group == space.group and candidate.kind in {"property", "station", "utility"}
            }
            owned_in_group = sum(1 for property_id in group_ids if owners.get(property_id) == owner_id) if owner_id else 0
            current_rent = rent_for(space, 0, owned_in_group, building_level)
            details = f"${space.price} · rent ${current_rent}"
        elif space.kind == "tax":
            details = f"Pay ${space.rent}"
        else:
            details = space.kind.capitalize()
        self.canvas.create_text((x1 + x2) / 2, y2 - 30, text=details,
                                font=("Segoe UI", 6), fill="#52625a")

    def _draw_player(self, player: dict[str, Any], player_index: int) -> None:
        position = int(player.get("position", 0)) % len(BOARD)
        col, row = self._coordinates(position)
        x1 = self.MARGIN + col * self.TILE
        y1 = self.MARGIN + row * self.TILE
        color = player.get("color") or self._player_color(player.get("player_id", ""))
        # A stable offset by player index prevents tokens on the same square from fully covering one another.
        offset_x = 15 + player_index * 17
        offset_y = 73
        radius = 6
        self.canvas.create_oval(x1 + offset_x - radius, y1 + offset_y - radius,
                                x1 + offset_x + radius, y1 + offset_y + radius,
                                fill=color, outline="#ffffff", width=2)
        self.canvas.create_text(x1 + offset_x, y1 + offset_y, text=player.get("player_id", "?")[-1:],
                                font=("Segoe UI", 7, "bold"), fill="#ffffff")

    def _draw_center(self, title: str, subtitle: str) -> None:
        x = self.MARGIN + 3 * self.TILE
        y = self.MARGIN + 3 * self.TILE
        self.canvas.create_text(x, y - 25, text=title, font=("Segoe UI", 18, "bold"), fill="#203c30")
        self.canvas.create_text(x, y + 20, text=subtitle, width=4 * self.TILE - 30,
                                font=("Segoe UI", 10), fill="#52625a", justify="center")

    @staticmethod
    def _player_color(player_id: str) -> str:
        colors = {"A1": "#e76f51", "A2": "#457b9d", "A3": "#8a5fbf", "A4": "#2a9d8f"}
        return colors.get(player_id, "#43524a")


class PlayerTable(ttk.Treeview):
    def __init__(self, master):
        super().__init__(master, columns=("player", "persona", "cash", "owned", "state"), show="headings", height=5)
        self.heading("player", text="Agent")
        self.heading("persona", text="Charakter")
        self.heading("cash", text="Gotówka")
        self.heading("owned", text="Pola")
        self.heading("state", text="Status")
        self.column("cash", width=70, anchor="center")
        self.column("owned", width=45, anchor="center")
        self.column("state", width=75, anchor="center")
        self.column("persona", width=125, anchor="w")
        self.column("player", width=95, anchor="w")

    def show_state(self, state: dict[str, Any]) -> None:
        self.delete(*self.get_children())
        for player in state.get("players", []):
            name = f"{player.get('player_id')} · {player.get('name')}"
            self.insert("", "end", iid=player.get("player_id"), values=(
                name,
                player["persona_role"],
                f"${player.get('cash', 0)}",
                len(player.get("properties", [])),
                "aktywny" if player.get("active", True) else "bankrut",
            ), tags=(player.get("player_id", ""),))
            self.tag_configure(player.get("player_id", ""), foreground=player.get("color", "#333333"))
