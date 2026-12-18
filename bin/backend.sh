#!/usr/bin/env bash
# Chạy mini_backend (foreground; Ctrl+C để dừng). Tham số chuyển cho python -m mini_backend.serve (--host, --port).
# Cấu hình: biến BACKEND_* trong môi trường, hoặc config/backend.env (không có trong git; mẫu config/backend.env.example).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -x "$ROOT/.venv/bin/python" ]] || { echo 'Chạy bin/install.sh trước' >&2; exit 2; }
if [[ -f "$ROOT/config/backend.env" ]]; then set -a; . "$ROOT/config/backend.env"; set +a; fi
export OCR_ENGINE_BUNDLE="$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$ROOT/.venv/bin/python" -m mini_backend.serve "$@"
