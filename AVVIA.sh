#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $(uname -s) == Darwin || -n ${GHEPENSAI_PYTHON:-} || ! -f .linux/active.json ]]; then
    if [[ -z ${GHEPENSAI_PYTHON:-} && ! -x .venv/bin/python ]]; then
        echo "Ambiente mancante. Esegui prima ./INSTALLA.sh" >&2
        exit 1
    fi
    exec bash ./run_studio.sh "$@"
fi
exec python3 -m ghepensai.linux_setup --start "$@"
