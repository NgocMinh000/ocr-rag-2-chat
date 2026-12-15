#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -x "$ROOT/.venv/bin/mineru-vietocr-serve" ]] || { echo 'Run ./bin/install.sh first' >&2; exit 2; }
export OCR_ENGINE_BUNDLE="$ROOT"
export OCR_ENGINE_DATA="${OCR_ENGINE_DATA:-$ROOT/var/engine-data}"
export PYTHONDONTWRITEBYTECODE=1
exec "$ROOT/.venv/bin/mineru-vietocr-serve" "$@"
