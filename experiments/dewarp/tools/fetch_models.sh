#!/usr/bin/env bash
# Tải hai model ONNX đã ghim (commit HF + SHA-256) rồi sinh uvdoc_grid.onnx.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); M=$ROOT/models
fetch() {  # repo commit file dest sha
  local tmp; tmp=$(mktemp "$2.XXXX")
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status; then rm -f "$tmp"; echo "ok $2"; return; fi
  curl -fsSL -o "$tmp" "https://huggingface.co/$1/resolve/$4/inference.onnx"
  echo "$3  $tmp" | sha256sum -c --status || { rm -f "$tmp"; echo "SHA-256 mismatch: $1" >&2; exit 1; }
  mv "$tmp" "$2"; echo "fetched $2"
}
mkdir -p "$M/ppocrv5_det"
fetch PaddlePaddle/UVDoc_onnx "$M/uvdoc.onnx" \
  54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6 3bcf535371727d11e783101f79a504c68848aae3
fetch PaddlePaddle/PP-OCRv5_mobile_det_onnx "$M/ppocrv5_det/inference.onnx" \
  a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d e6f4fa85f00e168c862bc462aebca69eef9b3d3d
"$ROOT/.venv/bin/python" -I "$ROOT/tools/make_grid_model.py" "$M/uvdoc.onnx" "$M/uvdoc_grid.onnx"
echo "125957d5469208fb2fe9b6b5b598d848a6b6b7522082edd6748840f120fa60db  $M/uvdoc_grid.onnx" | sha256sum -c \
  || { echo "uvdoc_grid.onnx SHA-256 mismatch (onnx version khác?)" >&2; exit 1; }
