#!/usr/bin/env bash
# Tạo .venv cho service từ PyPI + PyTorch index (torch cu126: chạy được từ Volta/V100 trở lên).
# Phiên bản ghim trong config/constraints.txt. Package của repo cài dạng editable: sửa src/ là có hiệu lực,
# không phải build wheel hay chép tay vào site-packages.
# Model chính (models/mineru-pipeline, models/vietocr) chép sẵn vào models/ và phải khớp config/models.sha256;
# model xoay trang và nắn phẳng tự tải về models/doc_ori, models/dewarp; BGE-M3 về models/bge-m3; reranker về
# models/bge-reranker-v2-m3; Qdrant
# (file chạy tĩnh) về .venv/bin/qdrant. Tất cả ghim phiên bản và SHA-256.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
LOCK="$ROOT/config/constraints.txt"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
command -v python3.12 >/dev/null || { echo 'Cần Python 3.12' >&2; exit 2; }
python3.12 -c 'import venv' || { echo 'Cài python3.12-venv' >&2; exit 2; }
sha256sum --check --strict --quiet config/models.sha256 || { echo 'models/ thiếu hoặc sai SHA-256 (config/models.sha256)' >&2; exit 2; }
echo 'Model SHA-256 OK'
if [[ -e "$ROOT/.venv" ]]; then
  echo '.venv đã tồn tại; không ghi đè' >&2
  exit 2
fi
python3.12 -m venv "$ROOT/.venv"
PIP="$ROOT/.venv/bin/pip"
"$PIP" install --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple \
  --constraint "$LOCK" torch torchvision
# PyPI cũng có "mineru 3.4.0" (bản gốc, không có VietOCR): cài từ thư mục repo.
"$PIP" install --constraint "$LOCK" --extra-index-url "$TORCH_INDEX" \
  -e "$ROOT[pipeline]" einops gdown Pillow six pytest
"$PIP" install --constraint "$LOCK" --no-deps vietocr
"$ROOT/bin/fetch-orientation-model.sh"
"$ROOT/bin/fetch-dewarp-models.sh"
"$ROOT/bin/fetch-embedding-model.sh"
"$ROOT/bin/fetch-reranker-model.sh"
"$ROOT/bin/fetch-qdrant.sh"
"$ROOT/bin/engine.sh" doctor
echo 'Xong. Chạy bin/qdrant.sh rồi bin/serve.sh (API + web), hoặc bin/engine.sh run --input FILE --output THƯ_MỤC_MỚI'
