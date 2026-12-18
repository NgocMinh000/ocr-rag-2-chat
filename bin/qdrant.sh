#!/usr/bin/env bash
# Chạy Qdrant cho service (foreground; Ctrl+C để dừng). Cài bằng bin/fetch-qdrant.sh.
# Cổng đổi bằng QDRANT__SERVICE__HTTP_PORT; thư mục dữ liệu bằng QDRANT_DATA (mặc định var/qdrant).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -x "$ROOT/.venv/bin/qdrant" ]] || { echo 'Chưa có Qdrant; chạy bin/fetch-qdrant.sh' >&2; exit 2; }
DATA="${QDRANT_DATA:-$ROOT/var/qdrant}"
mkdir -p -m 0700 "$DATA/storage" "$DATA/snapshots"
cd "$DATA"
export QDRANT__STORAGE__STORAGE_PATH="$DATA/storage" QDRANT__STORAGE__SNAPSHOTS_PATH="$DATA/snapshots"
exec "$ROOT/.venv/bin/qdrant" --config-path "$ROOT/config/qdrant.yaml" "$@"
