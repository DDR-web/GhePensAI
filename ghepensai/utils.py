"""
GhePensAI — Utility Cross-Platform
==================================
Funzioni di utilità generali e per la gestione del sistema operativo.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

logger = logging.getLogger(__name__)


def _windows_registry_path() -> str:
    """Legge il PATH aggiornato dal Registro di Windows (Machine + User)."""
    if sys.platform != "win32":
        return ""
    try:
        import winreg
    except ImportError:
        return ""

    entries: list[str] = []
    locations = (
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        (winreg.HKEY_CURRENT_USER, r"Environment"),
    )
    for hive, subkey in locations:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
                if value:
                    entries.append(os.path.expandvars(str(value)))
        except OSError:
            continue
    return os.pathsep.join(entries)


def _windows_common_ffmpeg_paths() -> list[Path]:
    """Percorsi comuni di FFmpeg su Windows (WinGet, Scoop, Chocolatey, installazioni standard)."""
    if sys.platform != "win32":
        return []

    candidates: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        winget_root = Path(local_app) / "Microsoft" / "WinGet"
        candidates.append(winget_root / "Links" / "ffmpeg.exe")
        packages = winget_root / "Packages"
        if packages.is_dir():
            for pattern in ("*ffmpeg*/*/bin/ffmpeg.exe", "*ffmpeg*/bin/ffmpeg.exe"):
                matches = sorted(packages.glob(pattern), reverse=True)
                candidates.extend(matches)

    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        candidates.append(Path(user_profile) / "scoop" / "shims" / "ffmpeg.exe")

    program_data = os.environ.get("ProgramData")
    if program_data:
        candidates.append(Path(program_data) / "chocolatey" / "bin" / "ffmpeg.exe")

    program_files = os.environ.get("ProgramFiles")
    if program_files:
        candidates.append(Path(program_files) / "ffmpeg" / "bin" / "ffmpeg.exe")
    candidates.append(Path(r"C:\ffmpeg\bin\ffmpeg.exe"))
    return candidates


def find_ffmpeg() -> str | None:
    """
    Individua l'eseguibile FFmpeg anche se installato dopo l'avvio del processo
    (es. WinGet/Chocolatey/Scoop su Windows) o fornito da `imageio-ffmpeg`.
    """
    override = os.environ.get("GHEPENSAI_FFMPEG", "").strip()
    if override:
        override_path = Path(override)
        if override_path.is_file():
            return str(override_path)
        resolved = shutil.which(override)
        if resolved:
            return resolved

    found = shutil.which("ffmpeg")
    if found:
        return found

    if sys.platform == "win32":
        reg_path = _windows_registry_path()
        if reg_path:
            found = shutil.which("ffmpeg", path=reg_path)
            if found:
                return found

        for candidate in _windows_common_ffmpeg_paths():
            if candidate.is_file():
                return str(candidate)

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass

    return None


def ensure_ffmpeg_in_path() -> str | None:
    """Trova FFmpeg e, se fuori dal PATH del processo, ne aggiunge la cartella al PATH."""
    exe = find_ffmpeg()
    if not exe:
        return None
    folder = str(Path(exe).resolve().parent)
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep) if current else []
    norm = {os.path.normcase(os.path.normpath(p)) for p in parts if p}
    if os.path.normcase(os.path.normpath(folder)) not in norm:
        os.environ["PATH"] = f"{folder}{os.pathsep}{current}" if current else folder
    return exe


def open_file_in_default_app(filepath: str | Path) -> bool:
    """
    Apre un file o percorso con l'applicazione predefinita del sistema operativo.
    Supporta:
      - Windows: os.startfile()
      - macOS: open
      - Linux / Zorin OS / BSD: xdg-open
      - Fallback: webbrowser.open()
    """
    path = Path(filepath).resolve()
    if not path.exists():
        logger.warning("Impossibile aprire il file: percorso non trovato (%s)", path)
        return False

    path_str = str(path)

    # 1. Windows
    if sys.platform == "win32":
        try:
            os.startfile(path_str)  # type: ignore[attr-defined]
            return True
        except Exception as exc:
            logger.warning("Windows os.startfile fallito per %s: %s", path_str, exc)

    # 2. macOS
    elif sys.platform == "darwin":
        try:
            subprocess.Popen(["open", path_str])
            return True
        except Exception as exc:
            logger.warning("macOS open fallito per %s: %s", path_str, exc)

    # 3. Linux / Zorin OS / Unix
    else:
        try:
            subprocess.Popen(["xdg-open", path_str])
            return True
        except Exception as exc:
            logger.warning("Linux xdg-open fallito per %s: %s", path_str, exc)

    # 4. Fallback universale cross-platform
    try:
        webbrowser.open(path.as_uri())
        return True
    except Exception as exc:
        logger.error("Impossibile aprire il file con l'applicazione predefinita (%s): %s", path_str, exc)
        return False
