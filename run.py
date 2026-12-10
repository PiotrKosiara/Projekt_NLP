from __future__ import annotations

import sys
from pathlib import Path
import tkinter as tk


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from monopoly_nlp.main import main as launch_gui


def main() -> None:
    try:
        launch_gui()
    except tk.TclError as exc:
        if "init.tcl" in str(exc).lower():
            print(
                "Nie można uruchomić okna: ta instalacja Pythona nie ma działającego Tcl/Tk. "
                "Zainstaluj oficjalnego Pythona z komponentami Tcl/Tk i uruchom start.bat ponownie.",
                file=sys.stderr,
            )
            print(f"Szczegóły: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        raise


if __name__ == "__main__":
    main()
