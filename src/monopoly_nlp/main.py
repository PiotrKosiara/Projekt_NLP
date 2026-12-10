"""Desktop entry point."""

import tkinter as tk
from tkinter import messagebox

from .ui.main_window import MainWindow


def main() -> None:
    root = tk.Tk()
    try:
        MainWindow(root)
    except (OSError, ValueError, KeyError) as exc:
        root.withdraw()
        messagebox.showerror("Nieprawidłowe ustawienia", str(exc), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
