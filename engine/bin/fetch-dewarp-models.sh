#!/usr/bin/env bash
# Install the two CPU/ONNX models used by dewarp (flattening curved page photos), pinned and SHA-256 checked.
# Idempotent.
#   - det.onnx         PP-OCRv5 mobile det (Apache-2.0, 4.7 MB): measures text MinerU would drop (decision gate only)
#   - uvdoc_grid.onnx  UVDoc (Apache-2.0) cut down to its 45x31 unwarping grid; derived from the pinned
#                      PaddlePaddle/UVDoc_onnx file with onnx==1.23.2 in a throwaway venv (deterministic SHA-256)
#   ./bin/fetch-dewarp-models.sh                          download into models-extra/dewarp/
#   DEWARP_MODELS_DIR=/path ./bin/fetch-dewarp-models.sh  offline: copy det.onnx and uvdoc_grid.onnx from /path
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DIR="$ROOT/models-extra/dewarp"
DET_URL='https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx'
DET_SHA256='a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d'
UVDOC_URL='https://huggingface.co/PaddlePaddle/UVDoc_onnx/resolve/3bcf535371727d11e783101f79a504c68848aae3/inference.onnx'
UVDOC_SHA256='54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6'
GRID_SHA256='125957d5469208fb2fe9b6b5b598d848a6b6b7522082edd6748840f120fa60db'
GRID_TENSOR='p2o.pd_op.add.41.0'
ONNX_VERSION='1.23.2'

verified() { [[ -f "$2" ]] && echo "$1  $2" | sha256sum --check --status; }

if verified "$DET_SHA256" "$DIR/det.onnx" && verified "$GRID_SHA256" "$DIR/uvdoc_grid.onnx"; then
  echo "Dewarp models present and verified: $DIR"
  exit 0
fi
mkdir -p "$DIR"
WORK="$(mktemp -d "$DIR/.fetch.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

if [[ -n "${DEWARP_MODELS_DIR:-}" ]]; then
  cp -- "$DEWARP_MODELS_DIR/det.onnx" "$WORK/det.onnx"
  cp -- "$DEWARP_MODELS_DIR/uvdoc_grid.onnx" "$WORK/uvdoc_grid.onnx"
else
  command -v curl >/dev/null || { echo 'curl is required (or set DEWARP_MODELS_DIR)' >&2; exit 2; }
  curl -fsSL --retry 3 --max-time 300 -o "$WORK/det.onnx" "$DET_URL"
  curl -fsSL --retry 3 --max-time 300 -o "$WORK/uvdoc.onnx" "$UVDOC_URL"
  verified "$UVDOC_SHA256" "$WORK/uvdoc.onnx" || { echo "UVDoc checksum mismatch (expected $UVDOC_SHA256)" >&2; exit 2; }
  command -v python3 >/dev/null || { echo 'python3 is required to derive uvdoc_grid.onnx' >&2; exit 2; }
  python3 -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install -q --disable-pip-version-check "onnx==$ONNX_VERSION"
  "$WORK/venv/bin/python" -I - "$WORK/uvdoc.onnx" "$WORK/uvdoc_grid.onnx" "$GRID_TENSOR" <<'PY'
import sys
import onnx
from onnx.utils import extract_model

src, dst, tensor = sys.argv[1:4]
extract_model(src, dst, ["image"], [tensor])  # drop the final Resize + GridSample: keep only the raw grid
model = onnx.load(dst)
onnx.checker.check_model(model)
assert "GridSample" not in {node.op_type for node in model.graph.node}
assert [output.name for output in model.graph.output] == [tensor]
PY
fi
verified "$DET_SHA256" "$WORK/det.onnx" || { echo "det.onnx checksum mismatch (expected $DET_SHA256); refusing to install it" >&2; exit 2; }
verified "$GRID_SHA256" "$WORK/uvdoc_grid.onnx" || { echo "uvdoc_grid.onnx checksum mismatch (expected $GRID_SHA256); refusing to install it" >&2; exit 2; }
chmod 0644 "$WORK/det.onnx" "$WORK/uvdoc_grid.onnx"
mv -f "$WORK/det.onnx" "$DIR/det.onnx"
mv -f "$WORK/uvdoc_grid.onnx" "$DIR/uvdoc_grid.onnx"
cat > "$DIR/SHA256SUMS" <<EOF
$DET_SHA256  det.onnx
$GRID_SHA256  uvdoc_grid.onnx
EOF
echo "Installed dewarp models: $DIR"
