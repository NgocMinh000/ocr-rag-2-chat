#!/usr/bin/env bash
# Cài file chạy Qdrant (vector store) vào .venv/bin/qdrant: bản release GitHub ghim phiên bản và SHA-256.
# Chạy bằng user thường, không cần Docker/root. Idempotent.
#   bin/fetch-qdrant.sh                                  tải từ GitHub
#   QDRANT_TARBALL=/path/qdrant-...tar.gz bin/fetch-qdrant.sh   offline: dùng file có sẵn
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
VERSION='v1.20.3'
NAME='qdrant-x86_64-unknown-linux-musl.tar.gz'  # bản tĩnh: bản gnu cần glibc 2.43, Ubuntu 24.04 chỉ có 2.39
URL="https://github.com/qdrant/qdrant/releases/download/$VERSION/$NAME"
SHA256='3d0dc4b50492afa37fb4657a605211e86c8e4c9ba53f31161f72ed5c60fc24a2'
TARGET="$ROOT/.venv/bin/qdrant"
[[ -d "$ROOT/.venv/bin" ]] || { echo 'Chưa có .venv; chạy bin/install.sh trước' >&2; exit 2; }
if [[ -x "$TARGET" ]] && "$TARGET" --version 2>/dev/null | grep -q "${VERSION#v}"; then
  echo "Qdrant $VERSION đã có: $TARGET"; exit 0
fi
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
if [[ -n "${QDRANT_TARBALL:-}" ]]; then cp -- "$QDRANT_TARBALL" "$WORK/$NAME"
else curl -fsSL --retry 3 --max-time 600 -o "$WORK/$NAME" "$URL"; fi
echo "$SHA256  $WORK/$NAME" | sha256sum --check --status || { echo "Sai SHA-256 của $NAME (cần $SHA256)" >&2; exit 2; }
tar -xzf "$WORK/$NAME" -C "$WORK" qdrant
install -m 0755 "$WORK/qdrant" "$TARGET"
"$TARGET" --version
