"""Single-window desktop application for games, replay playback, and NLP analysis."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

from ..agents.local_client import LocalOpenAIClient
from ..agents.local_runtime import LocalModelRuntime, MODEL_ALIAS, MODEL_ALIAS_32B, SERVER_URL
from ..agents.policy import LocalLLMPolicy, SafeLocalPolicy, probe_local_model
from ..game.engine import GameEngine
from ..nlp.corpus import all_corpus_rows, corpus_statistics, export_corpus_csv, game_outcome_statistics
from ..nlp.intents import evaluate_grouped, export_annotations, read_annotations
from ..nlp.language_model import evaluate_bigram_model
from ..persistence.replays import PROJECT_ROOT, ReplayStore
from .board_view import BoardView, PlayerTable


CONFIG_PATH = PROJECT_ROOT / "app_settings.json"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODE_LABELS = {
    "Brak komunikacji": "none",
    "Komunikaty strukturalne": "structured",
    "Język naturalny": "natural",
}
MODE_NAMES = {value: key for key, value in MODE_LABELS.items()}
MODEL_CHOICES = {
    "Qwen3 32B · ok. 16 GB · wolniejszy": MODEL_ALIAS_32B,
    "Qwen3 14B · ok. 9 GB · szybszy": MODEL_ALIAS,
}
MODEL_LABELS_BY_ALIAS = {alias: label for label, alias in MODEL_CHOICES.items()}


def _read_settings() -> dict[str, Any]:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_settings(value: dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _event_line(event: dict[str, Any]) -> str:
    actor = event.get("actor_id") or "Gra"
    detail = event.get("detail", {})
    kind = event.get("type", "event")
    if kind == "rolled":
        return f"{actor} rzuca {detail.get('dice')} i trafia na {detail.get('space')}."
    if kind == "passed_start":
        return f"{actor} mija START i otrzymuje ${detail.get('bonus')}."
    if kind == "property_bought":
        return f"{actor} kupuje {detail.get('property_id')} za ${detail.get('price')}."
    if kind == "property_declined":
        return f"{actor} rezygnuje z pola {detail.get('property_id')}."
    if kind == "building_constructed":
        building = "hotelem" if detail.get("building") == "hotel" else "domkiem"
        return (
            f"{actor} buduje {building} na {detail.get('property_id')} za ${detail.get('cost')}; "
            f"czynsz rośnie z ${detail.get('rent_before')} do ${detail.get('rent_after')}."
        )
    if kind == "payment":
        return f"{actor}: {detail.get('text')}"
    if kind == "card_drawn":
        return f"{actor}: {detail.get('text')}"
    if kind == "offer_created":
        return f"{actor} składa ofertę za {detail.get('property_id')} — ${detail.get('price')}."
    if kind == "offer_accepted":
        return f"{actor} przyjmuje ofertę za {detail.get('property_id')} — ${detail.get('price')}."
    if kind == "offer_rejected":
        return f"{actor} odrzuca ofertę {detail.get('offer_id')}."
    if kind == "offer_expired":
        return f"Oferta {detail.get('offer_id')} wygasa."
    if kind == "message_sent":
        return f"{actor} → {detail.get('receiver_id')}: {detail.get('text')}"
    if kind == "bankruptcy":
        return f"{actor} bankrutuje, kończy grę i ma saldo $0."
    if kind == "offer_cancelled":
        return f"Oferta {detail.get('offer_id')} zostaje zamknięta po bankructwie gracza."
    if kind == "model_fallback":
        return f"Lokalny model nie odpowiedział. Zastosowano regułę demonstracyjną: {detail.get('reason')}"
    if kind == "game_finished":
        return f"Koniec gry. Zwycięzca: {detail.get('winner')} ({detail.get('reason')})."
    return ""


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.store = ReplayStore()
        root.title("Monopoly NLP · lokalna symulacja i analiza")
        root.geometry("1240x840")
        root.minsize(1000, 720)
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook.Tab", padding=(13, 7))
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=10)
        self.game = GamePanel(self.tabs, self.store)
        self.replay = ReplayPanel(self.tabs, self.store)
        self.analysis = AnalysisPanel(self.tabs, self.store)
        self.tabs.add(self.game, text="Symulacja")
        self.tabs.add(self.replay, text="Powtórki")
        self.tabs.add(self.analysis, text="Wyniki NLP")
        self.game.on_run_changed = self._refresh_all
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        self.game.close()
        self.root.destroy()

    def _refresh_all(self) -> None:
        self.replay.refresh()
        self.analysis.refresh()


class GamePanel(ttk.Frame):
    def __init__(self, master, store: ReplayStore):
        super().__init__(master, padding=8)
        self.store = store
        self.engine: GameEngine | None = None
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.queue: queue.Queue = queue.Queue()
        self.on_run_changed: Callable[[], None] | None = None
        settings = _read_settings()
        self.mode_var = tk.StringVar(value=MODE_NAMES.get(settings.get("communication_mode", "natural"), "Język naturalny"))
        self.rounds_var = tk.StringVar(value=str(settings.get("max_rounds", 40)))
        self.seed_var = tk.StringVar(value=str(settings.get("seed", 42)))
        self.players_var = tk.StringVar(value=str(settings.get("player_count", 4)))
        self.endpoint_var = tk.StringVar(value=SERVER_URL + "/v1")
        model_alias = settings.get("model", MODEL_ALIAS)
        self.model_choice_var = tk.StringVar(value=MODEL_LABELS_BY_ALIAS.get(model_alias, MODEL_LABELS_BY_ALIAS[MODEL_ALIAS]))
        self.runtime = LocalModelRuntime(MODEL_CHOICES[self.model_choice_var.get()])
        self.use_model_var = tk.BooleanVar(value=bool(settings.get("use_local_model", True)))
        self.model_status_var = tk.StringVar(value=self._model_status_text())
        self.installing_model = False
        self.status_var = tk.StringVar(value="Gotowe · tryb demonstracyjny działa bez modelu.")
        self._build()
        self.root_after = self.winfo_toplevel().after(100, self._poll_queue)

    def _build(self) -> None:
        settings = ttk.LabelFrame(self, text="Ustawienia przebiegu", padding=(10, 7))
        settings.pack(fill="x", pady=(0, 8))
        ttk.Label(settings, text="Komunikacja").grid(row=0, column=0, sticky="w")
        ttk.Combobox(settings, textvariable=self.mode_var, values=list(MODE_LABELS), state="readonly", width=24).grid(row=0, column=1, padx=(5, 15), sticky="w")
        ttk.Label(settings, text="Rundy").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(settings, from_=1, to=500, textvariable=self.rounds_var, width=7).grid(row=0, column=3, padx=(5, 15), sticky="w")
        ttk.Label(settings, text="Agenci").grid(row=0, column=4, sticky="w")
        ttk.Spinbox(settings, from_=2, to=4, textvariable=self.players_var, width=5).grid(row=0, column=5, padx=(5, 15), sticky="w")
        ttk.Label(settings, text="Ziarno mapy").grid(row=0, column=6, sticky="w")
        ttk.Entry(settings, textvariable=self.seed_var, width=9).grid(row=0, column=7, padx=5, sticky="w")
        ttk.Checkbutton(settings, text="Użyj lokalnego modelu", variable=self.use_model_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(settings, text="Silnik lokalny").grid(row=1, column=2, sticky="w", pady=(8, 0))
        ttk.Entry(settings, textvariable=self.endpoint_var, width=40, state="readonly").grid(row=1, column=3, columnspan=3, padx=5, sticky="ew", pady=(8, 0))
        ttk.Label(settings, text="Model").grid(row=1, column=6, sticky="e", pady=(8, 0))
        self.model_combo = ttk.Combobox(settings, textvariable=self.model_choice_var, values=list(MODEL_CHOICES), state="readonly", width=34)
        self.model_combo.grid(row=1, column=7, padx=5, sticky="ew", pady=(8, 0))
        self.model_combo.bind("<<ComboboxSelected>>", self._model_choice_changed)
        ttk.Button(settings, text="Sprawdź model lokalny", command=self._test_model).grid(row=1, column=8, padx=(8, 0), pady=(8, 0))
        self.install_button = ttk.Button(settings, text=self._install_button_text(), command=self._install_model)
        self.install_button.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        if self.runtime.installed:
            self.install_button.configure(state="disabled")
        ttk.Label(settings, textvariable=self.model_status_var).grid(row=2, column=2, columnspan=7, sticky="w", padx=5, pady=(8, 0))
        settings.columnconfigure(3, weight=1)
        settings.columnconfigure(7, weight=1)

        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(0, 8))
        self.start_button = ttk.Button(controls, text="Nowa symulacja", command=self._start_game)
        self.start_button.pack(side="left")
        self.round_button = ttk.Button(controls, text="Wykonaj rundę", command=self._run_round, state="disabled")
        self.round_button.pack(side="left", padx=6)
        self.full_button = ttk.Button(controls, text="Graj do końca", command=self._run_full, state="disabled")
        self.full_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="Zatrzymaj", command=self._stop, state="disabled")
        self.stop_button.pack(side="left", padx=6)
        ttk.Label(controls, textvariable=self.status_var).pack(side="left", padx=14)

        split = ttk.Panedwindow(self, orient="horizontal")
        split.pack(fill="both", expand=True)
        board_frame = ttk.Frame(split)
        self.board = BoardView(board_frame)
        self.board.pack(fill="both", expand=True)
        split.add(board_frame, weight=3)
        side = ttk.Frame(split, padding=(8, 0, 0, 0))
        split.add(side, weight=2)
        ttk.Label(side, text="Stan agentów", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.players_table = PlayerTable(side)
        self.players_table.pack(fill="x", pady=(5, 10))
        ttk.Label(side, text="Dziennik zdarzeń", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        log_frame = ttk.Frame(side)
        log_frame.pack(fill="both", expand=True, pady=(5, 0))
        self.log = tk.Text(log_frame, height=20, wrap="word", state="disabled", font=("Segoe UI", 9),
                           background="#fbfcfa", relief="flat", padx=8, pady=6)
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _start_game(self) -> None:
        try:
            max_rounds = int(self.rounds_var.get())
            seed = int(self.seed_var.get())
            player_count = int(self.players_var.get())
            if not 1 <= max_rounds <= 500 or not 2 <= player_count <= 4:
                raise ValueError("Liczba rund musi wynosić 1–500, a agentów 2–4.")
            mode = MODE_LABELS[self.mode_var.get()]
            endpoint = self.endpoint_var.get().strip()
            model_name = self.runtime.spec.display_name if self.use_model_var.get() else "heurystyczny tryb demonstracyjny"
            if self.use_model_var.get() and not self.runtime.installed:
                messagebox.showinfo("Brak modelu", "Najpierw pobierz wybrany model przyciskiem poniżej.")
                return
            client = LocalOpenAIClient(endpoint, self.runtime.spec.alias, timeout_seconds=240) if self.use_model_var.get() else None
            policy = SafeLocalPolicy(LocalLLMPolicy(client) if client else None)
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Nieprawidłowe ustawienia", str(exc))
            return
        _write_settings({
            "communication_mode": mode,
            "max_rounds": max_rounds,
            "seed": seed,
            "player_count": player_count,
            "endpoint": endpoint,
            "model": self.runtime.spec.alias,
            "use_local_model": self.use_model_var.get(),
        })
        try:
            self.engine = GameEngine(
                policy=policy,
                communication_mode=mode,
                seed=seed,
                max_rounds=max_rounds,
                player_count=player_count,
                store=self.store,
                model_name=model_name,
                local_endpoint=client.endpoint if client else "",
            )
        except Exception as exc:
            messagebox.showerror("Nie udało się rozpocząć", str(exc))
            return
        self._clear_log()
        self._show_state(self.engine.state.to_dict())
        agent_mode = f"model lokalny: {model_name}" if client else "tryb regułowy · bez generowania wiadomości"
        self.status_var.set(f"Przebieg {self.engine.state.run_id} · {agent_mode} · zapis automatyczny włączony")
        self.round_button.configure(state="normal")
        self.full_button.configure(state="normal")
        self._log_lines([{"type": "game_started", "actor_id": None, "detail": {"board_spaces": 20}}])
        if self.on_run_changed:
            self.on_run_changed()
        if client:
            self.model_combo.configure(state="disabled")
            self.start_button.configure(state="disabled")
            self.round_button.configure(state="disabled")
            self.full_button.configure(state="disabled")
            self.status_var.set(f"Uruchamiam lokalny model {model_name}…")

            def start_runtime() -> None:
                try:
                    self.runtime.ensure_running()
                    self.queue.put(("model_ready", True, "Model lokalny gotowy. Możesz rozpocząć rundę."))
                except Exception as exc:
                    self.queue.put(("model_ready", False, str(exc)))

            threading.Thread(target=start_runtime, daemon=True).start()

    def _run_round(self) -> None:
        if self.engine:
            self._start_worker(max_new_turns=len(self.engine.state.players))

    def _run_full(self) -> None:
        if self.engine:
            self._start_worker(max_new_turns=None)

    def _start_worker(self, max_new_turns: int | None) -> None:
        if not self.engine or self.engine.state.status != "running":
            return
        if self.worker and self.worker.is_alive():
            return
        self.stop_event.clear()
        self._set_running(True)
        engine = self.engine

        def work() -> None:
            completed = 0
            try:
                while engine.state.status == "running" and not self.stop_event.is_set():
                    if max_new_turns is not None and completed >= max_new_turns:
                        break
                    events = engine.step()
                    completed += 1
                    self.queue.put(("state", engine.state.to_dict(), events))
                self.queue.put(("worker_done", engine.state.to_dict(), self.stop_event.is_set()))
            except Exception as exc:
                self.queue.put(("worker_error", str(exc)))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("Zatrzymywanie po bieżącej turze…")

    def _set_running(self, running: bool) -> None:
        self.start_button.configure(state="disabled" if running else "normal")
        self.round_button.configure(state="disabled" if running else ("normal" if self.engine and self.engine.state.status == "running" else "disabled"))
        self.full_button.configure(state="disabled" if running else ("normal" if self.engine and self.engine.state.status == "running" else "disabled"))
        self.stop_button.configure(state="normal" if running else "disabled")

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.queue.get_nowait()
                if item[0] == "state":
                    _, state, events = item
                    self._show_state(state)
                    self._log_lines(events)
                    self.status_var.set(f"Runda {state['round']} · tury {state['turn_count']} · {state['status']}")
                elif item[0] == "worker_done":
                    _, state, stopped = item
                    self._set_running(False)
                    if state.get("status") != "running":
                        self.model_combo.configure(state="readonly")
                    suffix = f" · fallbacki modelu: {state.get('decision_fallbacks', 0)}"
                    self.status_var.set("Przebieg zapisany · zatrzymano" + suffix if stopped else f"Przebieg zapisany · {state['status']}" + suffix)
                    if self.on_run_changed:
                        self.on_run_changed()
                elif item[0] == "worker_error":
                    _, error = item
                    self._set_running(False)
                    self.status_var.set("Błąd podczas symulacji · stan do tej chwili zapisano")
                    messagebox.showerror("Błąd symulacji", error)
                elif item[0] == "connection":
                    _, ok, text = item
                    if not (self.engine and self.engine.state.status == "running"):
                        self.model_combo.configure(state="readonly")
                    self.status_var.set("Gotowe")
                    if ok:
                        messagebox.showinfo("Model lokalny", text)
                    else:
                        messagebox.showerror("Model lokalny", text)
                elif item[0] == "install_progress":
                    _, label, done, total = item
                    if total:
                        percent = min(100, int(done * 100 / total))
                        self.model_status_var.set(f"{label}: {percent}% ({done / 1024**3:.1f}/{total / 1024**3:.1f} GB)")
                    else:
                        self.model_status_var.set(f"{label}: pobrano {done / 1024**3:.1f} GB")
                elif item[0] == "install_done":
                    _, ok, detail = item
                    self.installing_model = False
                    self.model_combo.configure(state="readonly")
                    self.install_button.configure(state="normal")
                    if ok:
                        self.use_model_var.set(True)
                        self.model_status_var.set(self._model_status_text())
                        self.install_button.configure(text=f"{self.runtime.spec.display_name} zainstalowany", state="disabled")
                        self.status_var.set(f"{self.runtime.spec.display_name} działa przez llama.cpp.")
                        messagebox.showinfo("Model gotowy", detail)
                    else:
                        self.model_status_var.set("Instalacja przerwana; możesz wznowić pobieranie.")
                        self.status_var.set("Nie udało się przygotować modelu lokalnego.")
                        messagebox.showerror("Instalacja modelu", detail)
                elif item[0] == "model_ready":
                    _, ok, detail = item
                    self.start_button.configure(state="normal")
                    if ok:
                        self.status_var.set(detail)
                        self.round_button.configure(state="normal")
                        self.full_button.configure(state="normal")
                    else:
                        self.model_combo.configure(state="readonly")
                        self.status_var.set("Nie udało się uruchomić modelu lokalnego.")
                        self.round_button.configure(state="disabled")
                        self.full_button.configure(state="disabled")
                        messagebox.showerror("Model lokalny", detail)
        except queue.Empty:
            pass
        self.root_after = self.winfo_toplevel().after(100, self._poll_queue)

    def _show_state(self, state: dict[str, Any]) -> None:
        self.board.show(state)
        self.players_table.show_state(state)

    def _log_lines(self, events: list[dict[str, Any]]) -> None:
        lines = [line for line in (_event_line(event) for event in events) if line]
        if not lines:
            return
        self.log.configure(state="normal")
        self.log.insert("end", "\n".join(lines) + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def _test_model(self) -> None:
        if not self.runtime.installed:
            messagebox.showinfo("Brak modelu", "Najpierw pobierz wybrany model przyciskiem poniżej.")
            return
        try:
            client = LocalOpenAIClient(self.endpoint_var.get(), self.runtime.spec.alias, timeout_seconds=240)
        except ValueError as exc:
            messagebox.showerror("Adres lokalny", str(exc))
            return
        self.status_var.set("Sprawdzam połączenie wyłącznie z lokalnym serwerem…")
        self.model_combo.configure(state="disabled")

        def work() -> None:
            try:
                self.runtime.ensure_running()
                reply = probe_local_model(client)
                self.queue.put(("connection", True, f"Model {client.model} odpowiedział lokalnie:\n{reply}"))
            except Exception as exc:
                self.queue.put(("connection", False, f"Nie udało się połączyć z lokalnym modelem: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _model_status_text(self) -> str:
        if self.runtime.installed:
            return f"Zainstalowany: {self.runtime.model_path.name} · llama.cpp gotowy"
        if self.runtime.model_installed:
            return f"Wagi pobrane: {self.runtime.spec.display_name} · przygotuj silnik CUDA"
        try:
            partial = self.runtime.model_path.with_name(self.runtime.model_path.name + ".part")
            if partial.exists():
                return f"Pobieranie można wznowić ({partial.stat().st_size / 1024**3:.1f} GB zapisane)"
        except OSError:
            pass
        return f"{self.runtime.spec.display_name} · wymagane jednorazowe pobranie z internetu"

    def _install_button_text(self) -> str:
        if self.runtime.installed:
            return f"{self.runtime.spec.display_name} gotowy"
        if self.runtime.model_installed:
            return f"Przygotuj silnik dla {self.runtime.spec.display_name}"
        sizes = {MODEL_ALIAS_32B: "~16 GB", MODEL_ALIAS: "~9 GB"}
        return f"Pobierz {self.runtime.spec.display_name} ({sizes[self.runtime.spec.alias]})"

    def _model_choice_changed(self, _event=None) -> None:
        if self.engine and self.engine.state.status == "running":
            previous = self.runtime.spec.alias
            self.model_choice_var.set(MODEL_LABELS_BY_ALIAS[previous])
            messagebox.showinfo("Model w użyciu", "Dokończ lub zatrzymaj bieżącą symulację, zanim zmienisz model.")
            return
        self.runtime.stop()
        alias = MODEL_CHOICES[self.model_choice_var.get()]
        self.runtime = LocalModelRuntime(alias)
        self.model_status_var.set(self._model_status_text())
        self.install_button.configure(text=self._install_button_text(), state="disabled" if self.runtime.installed else "normal")

    def _install_model(self) -> None:
        if self.installing_model:
            return
        self.installing_model = True
        self.model_combo.configure(state="disabled")
        self.install_button.configure(state="disabled", text=f"Pobieranie {self.runtime.spec.display_name}…")
        self.model_status_var.set("Przygotowuję lokalny silnik i model. Można to wznowić po przerwaniu.")
        self.status_var.set(f"Pobieranie {self.runtime.spec.display_name}…")

        def progress(label: str, done: int, total: int) -> None:
            self.queue.put(("install_progress", label, done, total))

        def work() -> None:
            try:
                self.runtime.install(progress)
                self.runtime.ensure_running()
                reply = probe_local_model(LocalOpenAIClient(SERVER_URL + "/v1", self.runtime.spec.alias, timeout_seconds=240))
                self.queue.put(("install_done", True, f"Pobrano i uruchomiono {self.runtime.spec.display_name}. Test JSON:\n{reply}"))
            except Exception as exc:
                self.queue.put(("install_done", False, str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def close(self) -> None:
        self.stop_event.set()
        self.runtime.stop()


class ReplayPanel(ttk.Frame):
    def __init__(self, master, store: ReplayStore):
        super().__init__(master, padding=10)
        self.store = store
        self.paths: list[Path] = []
        self.payload: dict[str, Any] | None = None
        self.frame_index = 0
        self.playing = False
        self.play_job: str | None = None
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Label(toolbar, text="Zapisany przebieg").pack(side="left")
        self.run_var = tk.StringVar()
        self.run_combo = ttk.Combobox(toolbar, textvariable=self.run_var, state="readonly", width=42)
        self.run_combo.pack(side="left", padx=7)
        self.run_combo.bind("<<ComboboxSelected>>", lambda _event: self.load_selected())
        ttk.Button(toolbar, text="Odśwież", command=self.refresh).pack(side="left")
        ttk.Button(toolbar, text="Wczytaj…", command=self._choose_file).pack(side="left", padx=5)
        self.status_var = tk.StringVar(value="Wybierz zapisany przebieg, aby obejrzeć powtórkę.")
        ttk.Label(toolbar, textvariable=self.status_var).pack(side="left", padx=12)
        split = ttk.Panedwindow(self, orient="horizontal")
        split.pack(fill="both", expand=True)
        board_frame = ttk.Frame(split)
        self.board = BoardView(board_frame)
        self.board.pack(fill="both", expand=True)
        split.add(board_frame, weight=3)
        side = ttk.Frame(split, padding=(10, 0, 0, 0))
        split.add(side, weight=2)
        ttk.Label(side, text="Agenci").pack(anchor="w")
        self.players_table = PlayerTable(side)
        self.players_table.pack(fill="x", pady=(5, 10))
        ttk.Label(side, text="Zdarzenia w tej turze").pack(anchor="w")
        self.events_box = tk.Text(side, wrap="word", state="disabled", font=("Segoe UI", 9),
                                  background="#fbfcfa", relief="flat", padx=8, pady=6)
        self.events_box.pack(fill="both", expand=True, pady=(5, 8))
        controls = ttk.Frame(side)
        controls.pack(fill="x")
        ttk.Button(controls, text="◀", width=4, command=lambda: self.seek(self.frame_index - 1)).pack(side="left")
        self.play_button = ttk.Button(controls, text="Odtwarzaj", command=self.toggle_play)
        self.play_button.pack(side="left", padx=5)
        ttk.Button(controls, text="▶", width=4, command=lambda: self.seek(self.frame_index + 1)).pack(side="left")
        self.slider = tk.Scale(side, from_=0, to=0, orient="horizontal", showvalue=True,
                               command=lambda value: self.seek(int(float(value))))
        self.slider.pack(fill="x")
        self.refresh()

    def refresh(self) -> None:
        selected = self.run_var.get()
        self.paths = self.store.list_runs()
        labels = [path.name for path in self.paths]
        self.run_combo.configure(values=labels)
        if selected in labels:
            self.run_var.set(selected)
        elif labels:
            self.run_var.set(labels[0])
        else:
            self.run_var.set("")
            self.payload = None
            self.board.show(None)
            self.status_var.set("Brak zapisanych przebiegów.")
            return
        self.load_selected()

    def load_selected(self) -> None:
        label = self.run_var.get()
        path = next((candidate for candidate in self.paths if candidate.name == label), None)
        if path is None:
            return
        try:
            self.payload = self.store.load(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Nie można wczytać powtórki", str(exc))
            return
        frames = self.payload.get("frames", [])
        self.slider.configure(from_=0, to=max(0, len(frames) - 1))
        self.seek(max(0, len(frames) - 1))

    def _choose_file(self) -> None:
        path = filedialog.askopenfilename(title="Wczytaj powtórkę", initialdir=str(self.store.root),
                                          filetypes=(("Powtórki JSON", "*.json"), ("Wszystkie pliki", "*.*")))
        if not path:
            return
        try:
            self.payload = self.store.load(Path(path))
            self.run_var.set(Path(path).name)
            self.seek(max(0, len(self.payload.get("frames", [])) - 1))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Nie można wczytać powtórki", str(exc))

    def seek(self, index: int) -> None:
        if not self.payload:
            return
        frames = self.payload.get("frames", [])
        if not frames:
            return
        self.frame_index = max(0, min(index, len(frames) - 1))
        self.slider.set(self.frame_index)
        frame = frames[self.frame_index]
        state = frame.get("snapshot", {})
        self.board.show(state)
        self.players_table.show_state(state)
        events = frame.get("events", [])
        self.events_box.configure(state="normal")
        self.events_box.delete("1.0", "end")
        lines = [line for line in (_event_line(event) for event in events) if line]
        self.events_box.insert("end", "\n".join(lines) if lines else "Stan początkowy")
        self.events_box.configure(state="disabled")
        meta = self.payload.get("metadata", {})
        self.status_var.set(
            f"Runda {state.get('round', '?')} · {meta.get('communication_mode', '?')} · "
            f"{self.frame_index + 1}/{len(frames)}"
        )

    def toggle_play(self) -> None:
        self.playing = not self.playing
        self.play_button.configure(text="Pauza" if self.playing else "Odtwarzaj")
        if self.playing:
            self._play_next()
        elif self.play_job:
            self.after_cancel(self.play_job)
            self.play_job = None

    def _play_next(self) -> None:
        if not self.playing or not self.payload:
            return
        frames = self.payload.get("frames", [])
        if self.frame_index + 1 >= len(frames):
            self.playing = False
            self.play_button.configure(text="Odtwarzaj")
            return
        self.seek(self.frame_index + 1)
        self.play_job = self.after(500, self._play_next)


class AnalysisPanel(ttk.Frame):
    def __init__(self, master, store: ReplayStore):
        super().__init__(master, padding=12)
        self.store = store
        self.run_count_var = tk.StringVar(value="")
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 8))
        ttk.Button(bar, text="Odśwież przebiegi", command=self.refresh).pack(side="left")
        ttk.Button(bar, text="Eksportuj korpus CSV", command=self.export_corpus).pack(side="left", padx=6)
        ttk.Button(bar, text="Utwórz szablon adnotacji", command=self.export_annotation_template).pack(side="left")
        ttk.Button(bar, text="Oblicz wyniki NLP", command=self.calculate).pack(side="left", padx=6)
        ttk.Label(bar, textvariable=self.run_count_var).pack(side="right")
        info = (
            "Analizy działają lokalnie na zapisanych powtórkach. Klasyfikator regułowy i TF-IDF + Naive Bayes "
            "są porównywane dopiero po ręcznym uzupełnieniu etykiet w pliku adnotacji. Podział danych odbywa się "
            "według całych przebiegów, aby uniknąć mieszania wiadomości z tej samej gry między treningiem i testem."
        )
        ttk.Label(self, text=info, wraplength=1100, justify="left").pack(fill="x", pady=(0, 8))
        self.output = tk.Text(self, wrap="word", font=("Consolas", 10), background="#fbfcfa", relief="flat", padx=10, pady=8)
        self.output.pack(fill="both", expand=True)
        self.refresh()

    def _rows(self) -> list[dict[str, Any]]:
        return all_corpus_rows(self.store.list_runs())

    def refresh(self) -> None:
        self.run_count_var.set(f"Zapisane przebiegi: {len(self.store.list_runs())}")
        if not self.store.list_runs():
            self._show("Nie ma jeszcze zapisanych przebiegów. Każda symulacja zapisuje powtórkę automatycznie.")

    def export_corpus(self) -> None:
        rows = self._rows()
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORTS_DIR / "messages_corpus.csv"
        export_corpus_csv(path, rows)
        self._show(f"Zapisano {len(rows)} wiadomości do:\n{path}")

    def export_annotation_template(self) -> None:
        path = REPORTS_DIR / "messages_for_annotation.csv"
        if path.exists():
            messagebox.showinfo("Adnotacje już istnieją", f"Nie nadpisałem pliku, aby zachować Twoje etykiety:\n{path}")
            return
        rows = self._rows()
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        export_annotations(path, rows)
        self._show(
            f"Utworzono plik do ręcznego oznaczania {len(rows)} wiadomości:\n{path}\n\n"
            "W kolumnie gold_intent wpisz jedną etykietę: offer, request, inform, question, accept, reject albo other."
        )

    def calculate(self) -> None:
        paths = self.store.list_runs()
        rows = all_corpus_rows(paths)
        stats = corpus_statistics(rows)
        game_stats = game_outcome_statistics(paths)
        annotation_path = REPORTS_DIR / "messages_for_annotation.csv"
        annotation_rows = read_annotations(annotation_path)
        labels = {row.get("message_id", ""): row.get("gold_intent", "").strip().lower() for row in annotation_rows}
        examples = [dict(row, gold_intent=labels.get(row.get("message_id", ""), "")) for row in rows]
        classification = evaluate_grouped(examples)
        language_model = evaluate_bigram_model(rows)
        report = {
            "run_count": len(paths),
            "message_count": len(rows),
            "corpus_statistics": stats,
            "game_outcomes": game_stats,
            "classification": classification,
            "bigram_language_model": language_model,
            "note": "Akceptacja ofert zależy także od ceny, gotówki i posiadanych pól; wyniki warunkowe są opisowe.",
        }
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "research_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = [
            f"PRZEBIEGI: {len(paths)}",
            f"WIADOMOŚCI: {stats['messages']} · TOKENY: {stats['tokens']} · UNIKALNE TOKENY: {stats['unique_tokens']}",
            f"OFERTY ROZSTRZYGNIĘTE: {stats['offers_resolved']} · PRZYJĘTE: {stats['accepted_offers']} · "
            f"P(przyjęcie | oferta rozstrzygnięta) = {stats['acceptance_rate']:.3f}",
            f"P(przyjęcie | jawna kwota) = {stats['p_accept_given_explicit_amount']:.3f} "
            f"(n={stats['explicit_amount_offers']})",
            f"P(przyjęcie | bez jawnej kwoty) = {stats['p_accept_given_no_explicit_amount']:.3f} "
            f"(n={stats['offers_without_explicit_amount']})",
            f"Różnica częstości akceptacji: {stats['acceptance_rate_difference_explicit_amount']:+.3f}",
            f"Wiadomo\u015bci ofertowe jawnie wymieniaj\u0105: pole={stats['offer_property_mention_rate']:.3f}, "
            f"kwot\u0119={stats['offer_price_mention_rate']:.3f}, oba warunki={stats['offer_terms_mention_rate']:.3f} "
            f"(n={stats['offers_with_text']})",
            "",
            "SKUTECZNOŚĆ WG TRYBU KOMUNIKACJI:",
        ]
        for mode, value in stats["by_mode"].items():
            lines.append(f"  {mode}: wiadomości={value['messages']}, przyjęte oferty={value['accepted_offers']}/{value['offers']}, rate={value['acceptance_rate']:.3f}")
        lines.extend(["", "WYNIKI GIER WG TRYBU (drugorzędne):"])
        for mode, value in game_stats["by_mode"].items():
            lines.append(
                f"  {mode}: przebiegi={value['runs']}, transakcje/100 tur={value['accepted_offers_per_100_turns']:.2f}, "
                f"średnio żywych={value['mean_survivors']:.2f}, średnia wartość majątku=${value['mean_net_worth']:.1f}"
            )
        lines.extend(["", "NAJCZĘSTSZE BIGRAMY:"])
        lines.extend(f"  {bigram}: {count}" for bigram, count in stats["bigrams"][:12])
        lines.extend(["", "KANDYDACI NA KOLOKACJE wg PMI:"])
        lines.extend(f"  {item['bigram']}: PMI={item['pmi']:.2f}, n={item['count']}" for item in stats["collocations_pmi"][:12])
        lines.extend(["", "KLASYFIKACJA INTENCJI:"])
        if "error" in classification:
            lines.append(classification["error"])
        else:
            lines.append(f"Zbiór testowy: {classification['test_runs']}")
            for name in ("regex", "tfidf_naive_bayes"):
                value = classification[name]
                lines.append(f"{name}: accuracy={value['accuracy']:.3f}, macro-F1={value['macro_f1']:.3f}, n={value['count']}")
        lines.extend(["", "MODEL JĘZYKA BIGRAMOWY:"])
        if "error" in language_model:
            lines.append(language_model["error"])
        else:
            lines.append(f"Wygładzanie: {language_model['smoothing']} · słownik: {language_model['vocabulary_size']}")
            for mode, value in language_model["perplexity_by_mode"].items():
                lines.append(f"  {mode}: perplexity={value['perplexity']:.2f} · n={value['messages']}")
        lines.extend(["", f"Raport zapisany lokalnie: {report_path}"])
        self._show("\n".join(lines))

    def _show(self, text: str) -> None:
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", text)
        self.output.configure(state="disabled")

