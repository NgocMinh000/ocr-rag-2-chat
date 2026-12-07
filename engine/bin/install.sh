#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
"$ROOT/bin/verify.sh"
command -v python3.12 >/dev/null || { echo 'Python 3.12 is required' >&2; exit 2; }
python3.12 -c 'import venv' || { echo 'Install python3.12-venv' >&2; exit 2; }
if [[ -e "$ROOT/.venv" ]]; then
  echo 'Existing .venv detected; refusing to overwrite it' >&2
  exit 2
fi
python3.12 -m venv "$ROOT/.venv"
PIP="$ROOT/.venv/bin/pip"
"$PIP" install --no-index --find-links "$ROOT/wheels" --constraint "$ROOT/constraints.txt" 'torch==2.11.0+cu130' 'torchvision==0.26.0+cu130'
"$PIP" install --no-index --find-links "$ROOT/wheels" --constraint "$ROOT/constraints.txt" 'mineru[pipeline]==3.4.0' 'einops==0.8.1' 'gdown==5.2.2' 'Pillow==12.3.0' 'six==1.17.0'
"$PIP" install --no-index --find-links "$ROOT/wheels" --no-deps 'vietocr==0.3.13'
# Auto-rotate model (6.8 MB, SHA-256 pinned). Offline: ORIENTATION_MODEL_FILE=/path/inference.onnx
"$ROOT/bin/fetch-orientation-model.sh"
# Dewarp models (det 4.7 MB + UVDoc grid 31 MB, SHA-256 pinned; grid derived with onnx in a throwaway venv).
# Offline: DEWARP_MODELS_DIR=/path (det.onnx + uvdoc_grid.onnx)
"$ROOT/bin/fetch-dewarp-models.sh"
"$ROOT/bin/engine.sh" doctor
echo 'Installed. Run ./bin/serve.sh for API/web-demo. Local CLI: ./bin/engine.sh run --input /path/file.pdf --output /path/new-result-dir'
