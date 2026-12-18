#!/usr/bin/env bash
# Chạy chat_service (foreground; Ctrl+C để dừng). Tham số chuyển cho python -m chat_service.serve (--host, --port).
# Cấu hình: biến CHAT_* trong môi trường, hoặc config/chat.env (không có trong git; mẫu config/chat.env.example).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -x "$ROOT/.venv/bin/python" ]] || { echo 'Chạy bin/install.sh trước' >&2; exit 2; }
if [[ -f "$ROOT/config/chat.env" ]]; then set -a; . "$ROOT/config/chat.env"; set +a; fi
export OCR_ENGINE_BUNDLE="$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$ROOT/.venv/bin/python" -m chat_service.serve "$@"
