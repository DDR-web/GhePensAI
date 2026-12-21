"""Avvio desktop con la sola libreria standard del Python incluso."""

import hashlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import traceback
import zipfile
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
MAC = sys.platform == "darwin"
PYTHON = Path("python.exe" if WINDOWS else "bin/python3")
FLAGS = subprocess.CREATE_NO_WINDOW if WINDOWS else 0


def data_root():
    if WINDOWS:
        return Path(os.environ["LOCALAPPDATA"]) / "GhePensAI"
    if MAC:
        return Path.home() / "Library/Application Support/GhePensAI"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share") / "GhePensAI"


def lock_setup(handle):
    if WINDOWS:
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def environment_ready(root):
    if MAC:
        return (root / ".venv/bin/python").is_file()
    base = root / (".windows" if WINDOWS else ".linux")
    try:
        folder = json.loads((base / "active.json").read_text())["folder"]
        return (base / folder / ("Scripts/python.exe" if WINDOWS else "bin/python")).is_file()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare(root, log, report):
    # La venv deve continuare a funzionare anche dopo lo smontaggio della AppImage.
    runtime = root / f"python-{sys.version.split()[0]}"
    python = runtime / PYTHON
    if not python.exists():
        report("Preparazione di Python…")
        with tempfile.TemporaryDirectory(dir=root) as temp:
            staging = Path(temp) / "runtime"
            shutil.copytree(BUNDLE / "runtime", staging, symlinks=True)
            staging.rename(runtime)

    def run(*args, stage="Librerie audio e AI"):
        process = subprocess.Popen(
            [python, "-u", "-m", *args],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=FLAGS,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            log.write(line)
            if line.startswith("Installing collected packages:"):
                report((stage, "Installazione in corso. Può richiedere diversi minuti…"))
            elif line.startswith(("Collecting ", "Downloading ", "Using cached ")):
                fields = (
                    line.removeprefix("Using cached ")
                    .removeprefix("Collecting ")
                    .removeprefix("Downloading ")
                    .split()
                )
                if fields and fields[0][0].isalnum():
                    name = fields[0].split("-")[0].split("=")[0].replace("_", " ")
                    report((stage, "Preparazione di " + name[:60] + "…"))
            elif line.startswith(
                ("Controllo ", "Verifica ", "Tentativo ", "Installazione PyTorch")
            ):
                report((stage, line.strip()[:95]))
        if process.wait():
            raise RuntimeError(f"Operazione fallita ({args[0]}).")

    media = root / "media"
    ffmpeg = media / ("ffmpeg.exe" if WINDOWS else "ffmpeg")
    os.environ["PATH"] = str(media) + os.pathsep + os.environ.get("PATH", "")
    if not ffmpeg.exists():
        report(("Motore audio", "Download di FFmpeg…"))
        media.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            run(
                "pip",
                "install",
                "--target",
                temp,
                "--no-deps",
                "imageio-ffmpeg==0.6.0",
                stage="Motore audio",
            )
            binary = next((Path(temp) / "imageio_ffmpeg/binaries").glob("ffmpeg-*"))
            binary.replace(ffmpeg)
    engine = root / "window-6.9.3"
    if not (engine / "PySide6/QtWebEngineWidgets.pyi").is_file():
        report(("Interfaccia di Studio", "Download del motore grafico…"))
        with tempfile.TemporaryDirectory(dir=root) as temp:
            staging = Path(temp) / "engine"
            run(
                "pip",
                "install",
                "--target",
                staging,
                "PySide6==6.9.3",
                stage="Interfaccia di Studio",
            )
            staging.rename(engine)
    os.environ["GHEPENSAI_WINDOW_PYTHON"] = str(python)
    os.environ["GHEPENSAI_WINDOW_ENGINE"] = str(engine)
    archive = BUNDLE / "studio.zip"
    signature = hashlib.sha256(archive.read_bytes()).hexdigest() + runtime.name
    marker = root / ".desktop-ready"
    venv = root / ".venv/bin/python"
    if not (
        marker.exists()
        and marker.read_text() == signature
        and environment_ready(root)
        and (root / "ghepensai/__main__.py").is_file()
        and (root / "frontend/dist/index.html").exists()
    ):
        marker.unlink(missing_ok=True)
        report("Preparazione di Studio…")
        with zipfile.ZipFile(archive) as source:
            source.extractall(root)
        if MAC:
            run("venv", ".venv")
            python = venv
            run("pip", "install", "-e", ".")
            run("pip", "check")
        else:
            run("ghepensai.windows_setup" if WINDOWS else "ghepensai.linux_setup")
        marker.write_text(signature)
    if MAC:
        return [venv, "-m", "ghepensai", "studio"]
    if WINDOWS:
        return [python, "-m", "ghepensai.windows_start"]
    return [python, "-m", "ghepensai.linux_setup", "--start"]


def launch(root, report):
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "GHEPENSAI_PYTHON"):
        os.environ.pop(key, None)
    os.environ.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", PIP_PROGRESS_BAR="off")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "setup.lock").open("wb") as handle:
        try:
            lock_setup(handle)
        except OSError as exc:
            raise RuntimeError("Preparazione già in corso. Attendi la prima finestra.") from exc
        with (root / "installazione.log").open("a", encoding="utf-8", buffering=1) as log:
            try:
                cmd = prepare(root, log, report)
            except Exception:
                traceback.print_exc(file=log)
                raise
    report(("Apertura di Studio", "Avvio dei servizi locali…"))
    with (root / "studio.log").open("ab") as log:
        process = subprocess.Popen(
            cmd,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=FLAGS,
        )
        try:
            code = process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            return process
        if not normal_exit(code):
            raise RuntimeError("Avvio fallito. Consulta studio.log.")


def normal_exit(code):
    # Il gestore delle finestre di Studio invia SIGTERM dopo la chiusura.
    return code == 0 or code == (-signal.SIGTERM if not WINDOWS else signal.SIGTERM)


def main():
    import tkinter as tk

    # Il runtime usa -I: carica solo i moduli della cartella del launcher.
    sys.path.insert(0, str(BUNDLE))
    from installer_ui import Installer

    root = data_root()
    window = tk.Tk()
    events = queue.Queue()

    def open_logs(_event):
        if WINDOWS:
            os.startfile(root)
        else:
            subprocess.Popen(["open" if MAC else "xdg-open", root])

    window.bind("<<OpenLogs>>", open_logs)

    def start():
        threading.Thread(target=worker, daemon=True).start()

    ui = Installer(window, tk.PhotoImage(file=str(BUNDLE / "logo.png")), start)

    def worker():
        try:
            events.put(launch(root, events.put))
        except Exception as exc:
            events.put(exc)

    def monitor(process):
        if process and process.poll() is None:
            window.after(1000, monitor, process)
            return
        if process and not normal_exit(process.returncode):
            ui.error("Studio si è arrestato. Consulta studio.log per i dettagli.")
            window.after(150, poll)
        else:
            window.destroy()

    def poll():
        while not events.empty():
            event = events.get()
            if isinstance(event, str):
                ui.status(event)
            elif isinstance(event, tuple):
                ui.status(*event)
            elif isinstance(event, Exception):
                ui.error(event)
            else:
                window.withdraw()
                monitor(event)
                return
        window.after(150, poll)

    start()
    poll()
    window.mainloop()


if __name__ == "__main__":
    main()
