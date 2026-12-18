#!/usr/bin/env bash
# Chạy qa_service (foreground; Ctrl+C để dừng). Tham số chuyển cho python -m qa_service.serve (--host, --port).
# Cấu hình: biến QA_* trong môi trường, hoặc config/qa.env (không có trong git; mẫu config/qa.env.example).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -x "$ROOT/.venv/bin/python" ]] || { echo 'Chạy bin/install.sh trước' >&2; exit 2; }
if [[ -f "$ROOT/config/qa.env" ]]; then set -a; . "$ROOT/config/qa.env"; set +a; fi
export OCR_ENGINE_BUNDLE="$ROOT" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$ROOT/.venv/bin/python" -m qa_service.serve "$@"
