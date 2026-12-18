#!/usr/bin/env bash
# Cài model embedding BGE-M3 (BAAI/bge-m3, MIT) vào models/bge-m3: dense (pytorch_model.bin) + sparse
# (sparse_linear.pt) + tokenizer, ghim theo commit Hugging Face và kiểm SHA-256. Dùng lại cache HF ($HF_HOME) nếu có.
#   bin/fetch-embedding-model.sh
#   BGE_M3_DIR=/thư/mục bin/fetch-embedding-model.sh     offline: chép từ thư mục có sẵn đủ các file bên dưới
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
REVISION='5617a9f61b028005a4858fdac845db406aefb181'
DIR="$ROOT/models/bge-m3"
SUMS="$(cat <<'S'
b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38  pytorch_model.bin
45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9  sparse_linear.pt
21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08  tokenizer.json
cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865  sentencepiece.bpe.model
26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa  config.json
a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4  tokenizer_config.json
8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835  special_tokens_map.json
S
)"
verify() { (cd "$1" && sha256sum --check --strict --quiet <<<"$SUMS") 2>/dev/null; }
if [[ -d "$DIR" ]] && verify "$DIR"; then echo "BGE-M3 đã có và đúng SHA-256: $DIR"; exit 0; fi
WORK="$(mktemp -d "$ROOT/models/.bge-m3.XXXXXX")"; trap 'rm -rf "$WORK"' EXIT
FILES=(config.json pytorch_model.bin sparse_linear.pt tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model)
if [[ -n "${BGE_M3_DIR:-}" ]]; then
  for f in "${FILES[@]}"; do cp -L -- "$BGE_M3_DIR/$f" "$WORK/$f"; done
else
  "$ROOT/.venv/bin/python" - "$REVISION" "$WORK" "${FILES[@]}" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
revision, work, *files = sys.argv[1:]
for name in files:
    shutil.copyfile(hf_hub_download("BAAI/bge-m3", name, revision=revision), f"{work}/{name}")
PY
fi
verify "$WORK" || { echo 'BGE-M3: sai SHA-256, không cài' >&2; (cd "$WORK" && sha256sum --check <<<"$SUMS") >&2 || true; exit 2; }
rm -rf "$DIR"; mv "$WORK" "$DIR"; chmod 0755 "$DIR"; trap - EXIT
echo "Đã cài BGE-M3 ($REVISION) vào $DIR"
