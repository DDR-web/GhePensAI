#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
system=$(uname -s)
case "$system" in
    Linux|Darwin) ;;
    *) echo "Usa INSTALLA.bat su Windows." >&2; exit 1 ;;
esac
for py in python3 python3.12 python3.13 python3.11 python3.10; do
    if "$py" -c 'import sys, venv, ensurepip; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))' 2>/dev/null; then
        if [[ "$system" == Linux ]]; then
            exec "$py" -u -m ghepensai.linux_setup "$@"
        fi
        if [[ $# -ne 0 ]]; then
            echo "Su macOS usa ./INSTALLA.sh senza opzioni." >&2
            exit 1
        fi
        if [[ ! -x .venv/bin/python ]]; then
            "$py" -m venv .venv
        fi
        # macOS usa le wheel PyPI native. Il marker di mlx-whisper seleziona Apple Silicon.
        if ! .venv/bin/python -m ghepensai.dependencies 2>/dev/null || ! .venv/bin/python -m pip check; then
            .venv/bin/python -m pip install "pip>=26.1"
            .venv/bin/python -m pip install --progress-bar on -e .
            .venv/bin/python -m pip check
        fi
        echo "Installazione macOS verificata. Avvia ./AVVIA.sh."
        exit 0
    fi
done
echo "Serve Python 3.10–3.13 con venv. Su Zorin installa python3 e python3-venv." >&2
exit 1
