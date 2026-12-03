"""
GhePensAI — Utility Cross-Platform
==================================
Funzioni di utilità generali e per la gestione del sistema operativo.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

logger = logging.getLogger(__name__)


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
