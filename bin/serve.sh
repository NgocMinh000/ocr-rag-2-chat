#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -x "$ROOT/.venv/bin/python" ]] || { echo 'Run ./bin/install.sh first' >&2; exit 2; }
export OCR_ENGINE_BUNDLE="$ROOT"
export OCR_ENGINE_DATA="${OCR_ENGINE_DATA:-$ROOT/var/engine-data}"
export PYTHONDONTWRITEBYTECODE=1
# python -m thay cho console script: shebang của script trong .venv trỏ đường dẫn tuyệt đối lúc cài,
# hỏng khi thư mục dự án bị chuyển chỗ.
exec "$ROOT/.venv/bin/python" -m mineru_vietocr_engine.serve "$@"
