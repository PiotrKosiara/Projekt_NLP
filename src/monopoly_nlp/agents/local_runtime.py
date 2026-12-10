"""Manage the bundled llama.cpp server and local Qwen GGUF models."""

from __future__ import annotations

import os
import hashlib
import re
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from ..settings import load_settings


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_ROOT = PROJECT_ROOT / "runtime" / "llama.cpp"
RUNTIME_BIN = RUNTIME_ROOT / "bin"
MODEL_ALIAS = "qwen3-14b"
MODEL_ALIAS_32B = "qwen3-32b-q3"

ENGINE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13115/"
    "llama-b13115-bin-win-cuda-12.4-x64.zip"
)
CUDA_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13115/"
    "cudart-llama-bin-win-cuda-12.4-x64.zip"
)
ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    display_name: str
    path: Path
    url: str
    expected_bytes: int
    sha256: str


MODEL_SPECS = {
    MODEL_ALIAS: ModelSpec(
        alias=MODEL_ALIAS,
        display_name="Qwen3 14B Q4_K_M",
        path=PROJECT_ROOT / "models" / "Qwen3-14B-Q4_K_M.gguf",
        url=(
            "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/"
            "530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf?download=true"
        ),
        expected_bytes=9_001_752_960,
        sha256="500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
    ),
    MODEL_ALIAS_32B: ModelSpec(
        alias=MODEL_ALIAS_32B,
        display_name="Qwen3 32B Q3_K_M",
        path=PROJECT_ROOT / "models" / "Qwen3-32B-Q3_K_M.gguf",
        url=(
            "https://huggingface.co/unsloth/Qwen3-32B-GGUF/resolve/"
            "931c84066f88693a02ab8de820cfcd066d913241/Qwen3-32B-Q3_K_M.gguf?download=true"
        ),
        expected_bytes=15_971_778_208,
        sha256="e0292684341bdb66d800f77985769d46af96089645ca3a05f1c71a7cd77d030b",
    ),
}
class LocalModelRuntime:
    """Install the selected GGUF files and run them with llama.cpp."""

    def __init__(
        self,
        model_alias: str,
        runtime_settings: dict | None = None,
        endpoint: str | None = None,
    ) -> None:
        try:
            self.spec = MODEL_SPECS[model_alias]
        except KeyError as exc:
            raise ValueError(f"Nieznany wariant modelu: {model_alias}") from exc
        settings = load_settings()
        config = settings["runtime"] if runtime_settings is None else runtime_settings
        parsed = urlparse(settings["endpoint"] if endpoint is None else endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"} or parsed.port is None:
            raise ValueError("Serwer modelu wymaga lokalnego adresu HTTP z numerem portu.")
        self.server_url = parsed._replace(path="", params="", query="", fragment="").geturl().rstrip("/")
        self.server_host = parsed.hostname
        self.server_port = parsed.port
        model_config = config["models"][model_alias]
        self.gpu_layers = model_config["gpu_layers"]
        self.context_size = model_config["context_size"]
        self.parallel = config["parallel"]
        self.threads = config["threads"]
        self.reasoning = config["reasoning"]
        self.startup_timeout_seconds = config["startup_timeout_seconds"]
        self._process: subprocess.Popen | None = None
        self._log_handle = None

    @property
    def model_path(self) -> Path:
        return self.spec.path

    @property
    def model_installed(self) -> bool:
        try:
            return self.model_path.stat().st_size == self.spec.expected_bytes
        except OSError:
            return False

    @property
    def server_executable(self) -> Path | None:
        if not RUNTIME_BIN.exists():
            return None
        return next(RUNTIME_BIN.rglob("llama-server.exe"), None)

    @property
    def installed(self) -> bool:
        return (
            self.model_installed
            and self.server_executable is not None
            and (RUNTIME_ROOT / ".cuda12-installed").exists()
        )

    def install(self, progress: ProgressCallback | None = None) -> None:
        """Download missing official files and extract a CUDA-enabled runtime."""
        if os.name != "nt":
            raise RuntimeError("Dołączony silnik jest przygotowany dla Windows x64.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
        RUNTIME_BIN.mkdir(parents=True, exist_ok=True)

        if self.server_executable is None:
            engine_zip = RUNTIME_ROOT / "llama-cuda12.zip"
            self._download(ENGINE_URL, engine_zip, "Silnik llama.cpp", progress)
            self._safe_extract(engine_zip, RUNTIME_BIN)
            engine_zip.unlink(missing_ok=True)

        cuda_marker = RUNTIME_ROOT / ".cuda12-installed"
        if not cuda_marker.exists():
            cuda_zip = RUNTIME_ROOT / "cuda12-libraries.zip"
            self._download(CUDA_URL, cuda_zip, "Biblioteki CUDA", progress)
            self._safe_extract(cuda_zip, RUNTIME_BIN)
            cuda_zip.unlink(missing_ok=True)
            cuda_marker.write_text("b13115\n", encoding="ascii")

        if not self.model_installed:
            self._download(self.spec.url, self.model_path, self.spec.display_name, progress)
        if not self.installed:
            raise RuntimeError("Instalacja nie jest kompletna. Sprawdź wolne miejsce i spróbuj ponownie.")

    def _download(
        self,
        url: str,
        destination: Path,
        label: str,
        progress: ProgressCallback | None,
    ) -> None:
        part = destination.with_name(destination.name + ".part")
        destination.parent.mkdir(parents=True, exist_ok=True)
        existing = part.stat().st_size if part.exists() else 0
        if destination == self.model_path and existing == self.spec.expected_bytes:
            digest = hashlib.sha256()
            with part.open("rb") as source:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() == self.spec.sha256:
                part.replace(destination)
                return
            part.unlink()
            existing = 0
        if destination == self.model_path and existing > self.spec.expected_bytes:
            part.unlink()
            existing = 0
        headers = {"User-Agent": "MonopolyNLP-local-model/1.0"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Nie udało się połączyć z oficjalnym źródłem pliku: {exc}") from exc

        with response:
            status = getattr(response, "status", response.getcode())
            if existing and status != 206:
                existing = 0
            content_range = response.headers.get("Content-Range", "")
            match = re.search(r"/(\d+)$", content_range)
            content_length = response.headers.get("Content-Length")
            total = int(match.group(1)) if match else (
                existing + int(content_length) if content_length else 0
            )
            mode = "ab" if existing else "wb"
            written = existing
            with part.open(mode) as output:
                while True:
                    chunk = response.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    written += len(chunk)
                    if progress:
                        progress(label, written, total)

        if not part.exists() or part.stat().st_size == 0:
            raise RuntimeError(f"Pobrany plik jest pusty: {label}.")
        if total and part.stat().st_size != total:
            raise RuntimeError(
                f"Pobieranie {label} przerwało się ({part.stat().st_size:,} z {total:,} bajtów). "
                "Możesz wznowić je przyciskiem pobierania."
            )
        if destination == self.model_path:
            if part.stat().st_size != self.spec.expected_bytes:
                raise RuntimeError(
                    f"Pobrany model ma nieoczekiwany rozmiar ({part.stat().st_size:,} bajtów). "
                    "Plik nie został aktywowany."
                )
            digest = hashlib.sha256()
            with part.open("rb") as source:
                for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != self.spec.sha256:
                part.unlink(missing_ok=True)
                raise RuntimeError("Suma kontrolna modelu Qwen3 nie pasuje. Pobierz go ponownie.")
        part.replace(destination)

    @staticmethod
    def _safe_extract(archive_path: Path, destination: Path) -> None:
        root = destination.resolve()
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                target = (destination / entry.filename).resolve()
                if target != root and root not in target.parents:
                    raise RuntimeError("Archiwum silnika zawiera niedozwoloną ścieżkę.")
            archive.extractall(destination)

    def ensure_running(self, timeout_seconds: int | None = None) -> None:
        if not self.installed:
            raise RuntimeError(f"Najpierw pobierz lokalny model {self.spec.display_name}.")
        if self._healthy():
            if self._process is not None and self._process.poll() is None:
                return
            raise RuntimeError(
                f"Pod adresem {self.server_url} działa inny serwer modelu. "
                "Zatrzymaj go lub wybierz wolny port w app_settings.json i uruchom aplikację ponownie."
            )

        executable = self.server_executable
        assert executable is not None
        log_path = RUNTIME_ROOT / "llama-server.log"
        self._log_handle = log_path.open("ab")
        args = [
            str(executable),
            "--model", str(self.model_path),
            "--alias", self.spec.alias,
            "--host", self.server_host,
            "--port", str(self.server_port),
            "--n-gpu-layers", str(self.gpu_layers),
            "--ctx-size", str(self.context_size),
            "--parallel", str(self.parallel),
            "--reasoning", self.reasoning,
        ]
        if self.threads:
            args.extend(["--threads", str(self.threads)])
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = subprocess.Popen(
                args,
                cwd=str(executable.parent),
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
        except OSError as exc:
            self._close_log()
            raise RuntimeError(f"Nie udało się uruchomić llama.cpp: {exc}") from exc

        deadline = time.monotonic() + (self.startup_timeout_seconds if timeout_seconds is None else timeout_seconds)
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                break
            if self._healthy():
                return
            time.sleep(1)
        self.stop()
        details = self._last_log_lines(log_path)
        reason = f"\nSzczegóły: {details}" if details else ""
        raise RuntimeError(f"Silnik lokalny nie uruchomił się w wyznaczonym czasie.{reason}")

    def _healthy(self) -> bool:
        try:
            request = urllib.request.Request(self.server_url + "/health", method="GET")
            with urllib.request.urlopen(request, timeout=1) as response:
                return response.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    @staticmethod
    def _last_log_lines(path: Path) -> str:
        try:
            return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:])[-3000:]
        except OSError:
            return ""

    def stop(self) -> None:
        process, self._process = self._process, None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        self._close_log()

    def _close_log(self) -> None:
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None
