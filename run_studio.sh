#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

python=${GHEPENSAI_PYTHON:-"$SCRIPT_DIR/.venv/bin/python"}
exec "$python" -m ghepensai studio "$@"
