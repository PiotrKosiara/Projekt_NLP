"""Atomic replay persistence. Every frame stores a post-event state snapshot."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = PROJECT_ROOT / "runs"


class ReplayStore:
    def __init__(self, root: Path | None = None):
        self.root = root or RUNS_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, run_id: str) -> Path:
        return self.root / f"{run_id}.json"

    def save(
        self,
        state: dict[str, Any],
        frames: list[dict[str, Any]],
        experiment_settings: dict[str, Any] | None = None,
    ) -> Path:
        destination = self.path_for(state["run_id"])
        payload = {
            "format_version": 1,
            "saved_at": datetime.now().astimezone().isoformat(),
            "metadata": {
                "run_id": state["run_id"],
                "seed": state["seed"],
                "communication_mode": state["communication_mode"],
                "max_rounds": state["max_rounds"],
                "started_at": state["started_at"],
                "model_name": state["model_name"],
                "local_endpoint": state["local_endpoint"],
                "status": state["status"],
                "winner_id": state["winner_id"],
                "decision_fallbacks": state["decision_fallbacks"],
                "experiment_settings": experiment_settings or {},
            },
            "final_state": state,
            "frames": frames,
        }
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(destination)
        return destination

    def list_runs(self) -> list[Path]:
        return sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)

    def load(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))
