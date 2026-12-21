#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ $(uname -s) == Linux ]]; then export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1; fi

python=${GHEPENSAI_PYTHON:-"$SCRIPT_DIR/.venv/bin/python"}
exec "$python" -m ghepensai studio "$@"
