#!/usr/bin/env bash
# Smoke test đầu-cuối qua chat: upload → ready → hỏi → trích dẫn → ảnh trang (tools/smoke_chat.py).
# Cần cả bộ đang chạy (bin/up.sh start). Không tham số: dùng PDF mẫu trong data/samples (không có trong git).
#   bin/smoke-chat.sh [FILE "CÂU HỎI"] [--url http://127.0.0.1:8783] [--keep]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ $# -lt 2 || "$1" == --* ]]; then
  SAMPLE="$ROOT/data/samples/fulldoc/ctu_6782.pdf"
  [[ -f "$SAMPLE" ]] || { echo "Thiếu $SAMPLE; truyền FILE \"CÂU HỎI\"" >&2; exit 2; }
  set -- "$SAMPLE" "Hai giống lúa nào được chọn vì có khả năng kháng oxy hóa cao?" "$@"
fi
exec "$ROOT/.venv/bin/python" "$ROOT/tools/smoke_chat.py" "$@"
