#!/usr/bin/env bash
# Install the page-orientation model used by auto-rotate (PP-LCNet_x1_0_doc_ori, Apache-2.0, 6.8 MB):
# pinned to a Hugging Face commit and checked against its SHA-256. Idempotent.
#   ./bin/fetch-orientation-model.sh                 download into models-extra/doc_ori/
#   ORIENTATION_MODEL_FILE=/path/inference.onnx ./bin/fetch-orientation-model.sh   offline: copy a local file
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
URL='https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx'
SHA256='af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92'
DIR="$ROOT/models-extra/doc_ori"
TARGET="$DIR/inference.onnx"

if [[ -f "$TARGET" ]] && echo "$SHA256  $TARGET" | sha256sum --check --status; then
  echo "Orientation model present and verified: $TARGET"
  exit 0
fi
mkdir -p "$DIR"
PARTIAL="$(mktemp "$DIR/.inference.onnx.XXXXXX")"
trap 'rm -f "$PARTIAL"' EXIT
if [[ -n "${ORIENTATION_MODEL_FILE:-}" ]]; then
  cp -- "$ORIENTATION_MODEL_FILE" "$PARTIAL"
elif command -v curl >/dev/null; then
  curl -fsSL --retry 3 --max-time 300 -o "$PARTIAL" "$URL"
else
  echo 'curl is required to download the orientation model (or set ORIENTATION_MODEL_FILE)' >&2
  exit 2
fi
if ! echo "$SHA256  $PARTIAL" | sha256sum --check --status; then
  echo "Orientation model checksum mismatch (expected $SHA256); refusing to install it" >&2
  exit 2
fi
chmod 0644 "$PARTIAL"
mv -f -- "$PARTIAL" "$TARGET"
echo "$SHA256  inference.onnx" > "$DIR/SHA256SUMS"
echo "Orientation model installed: $TARGET"
