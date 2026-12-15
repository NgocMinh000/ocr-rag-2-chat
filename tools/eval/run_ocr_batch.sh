#!/usr/bin/env bash
# OCR từng file trong một thư mục bằng CLI engine (--debug, để có debug/middle.json cho kích thước trang).
# Bỏ qua file đã có manifest.json. KHÔNG chạy khi engine server đang chạy (dùng chung GPU).
#   tools/eval/run_ocr_batch.sh data/samples/viedoc data/runs/viedoc/ocr
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
IN="${1:?thư mục input}"; OUT="${2:?thư mục output}"
mkdir -p "$OUT"
for p in "$IN"/*.{pdf,png,jpg,jpeg,tif,tiff,webp}; do
  [ -f "$p" ] || continue
  f=$(basename "$p"); d=$OUT/${f%.*}
  [ -e "$d/manifest.json" ] && continue
  rm -rf "$d"; t=$(date +%s)
  if "$ROOT/bin/engine.sh" run --input "$p" --output "$d" --parse-method ocr --debug > "$OUT/${f%.*}.log" 2>&1; then
    echo "ok $(( $(date +%s) - t ))s $f"
  else
    echo "FAIL $f (xem $OUT/${f%.*}.log)"
  fi
done
