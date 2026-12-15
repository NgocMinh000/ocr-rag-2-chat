#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ ! -x "$ROOT/.venv/bin/mineru-vietocr-engine" ]]; then
  echo 'Engine is not installed; run ./bin/install.sh first' >&2
  exit 2
fi
exec "$ROOT/.venv/bin/mineru-vietocr-engine" --bundle-root "$ROOT" "$@"
