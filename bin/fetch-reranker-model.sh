#!/usr/bin/env bash
# Cài model rerank BAAI/bge-reranker-v2-m3 (Apache-2.0) vào models/bge-reranker-v2-m3 cho service qa,
# ghim theo commit Hugging Face và kiểm SHA-256. Dùng lại cache HF ($HF_HOME) nếu có.
#   bin/fetch-reranker-model.sh
#   RERANKER_DIR=/thư/mục bin/fetch-reranker-model.sh     offline: chép từ thư mục có sẵn đủ các file bên dưới
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
REVISION='953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
DIR="$ROOT/models/bge-reranker-v2-m3"
SUMS="$(cat <<'S'
d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286  model.safetensors
13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a  config.json
69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15  tokenizer.json
7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4  tokenizer_config.json
8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835  special_tokens_map.json
cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865  sentencepiece.bpe.model
S
)"
verify() { (cd "$1" && sha256sum --check --strict --quiet <<<"$SUMS") 2>/dev/null; }
if [[ -d "$DIR" ]] && verify "$DIR"; then echo "bge-reranker-v2-m3 đã có và đúng SHA-256: $DIR"; exit 0; fi
WORK="$(mktemp -d "$ROOT/models/.bge-reranker.XXXXXX")"; trap 'rm -rf "$WORK"' EXIT
FILES=(config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model)
if [[ -n "${RERANKER_DIR:-}" ]]; then
  for f in "${FILES[@]}"; do cp -L -- "$RERANKER_DIR/$f" "$WORK/$f"; done
else
  "$ROOT/.venv/bin/python" - "$REVISION" "$WORK" "${FILES[@]}" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
revision, work, *files = sys.argv[1:]
for name in files:
    shutil.copyfile(hf_hub_download("BAAI/bge-reranker-v2-m3", name, revision=revision), f"{work}/{name}")
PY
fi
verify "$WORK" || { echo 'bge-reranker-v2-m3: sai SHA-256, không cài' >&2; (cd "$WORK" && sha256sum --check <<<"$SUMS") >&2 || true; exit 2; }
rm -rf "$DIR"; mv "$WORK" "$DIR"; chmod 0755 "$DIR"; trap - EXIT
echo "Đã cài bge-reranker-v2-m3 ($REVISION) vào $DIR"
