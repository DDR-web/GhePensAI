"""Avvia l'ultimo ambiente verificato, o la .venv delle installazioni precedenti."""

import json
import subprocess
import sys

from ghepensai.windows_setup import ACTIVE, BASE, ROOT, environment


def main():
    folder = ROOT / ".venv"
    env = None
    if ACTIVE.exists():
        state = json.loads(ACTIVE.read_text())
        folder = BASE / state["folder"]
        env = environment(state["backend"], state["index"])
    python = folder / "Scripts" / "python.exe"
    if not python.is_file():
        raise SystemExit("Ambiente mancante. Esegui INSTALLA.bat.")
    return subprocess.call([python, "-m", "ghepensai", "studio", *sys.argv[1:]], cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
