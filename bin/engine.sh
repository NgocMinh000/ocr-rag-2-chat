#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo 'Engine is not installed; run ./bin/install.sh first' >&2
  exit 2
fi
exec "$ROOT/.venv/bin/python" -m mineru_vietocr_engine.cli --bundle-root "$ROOT" "$@"
