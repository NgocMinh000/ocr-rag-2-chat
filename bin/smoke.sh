#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TARGET="${1:-$ROOT/data/runs/smoke}"
"$ROOT/bin/engine.sh" run --input "$ROOT/examples/mineru_vi_test.png" --output "$TARGET"
"$ROOT/.venv/bin/python" - "$ROOT/examples/expected/mineru_vi_test.md" "$TARGET/document.md" <<'PY'
import pathlib, sys, unicodedata
expected = [unicodedata.normalize('NFC', line.strip()) for line in pathlib.Path(sys.argv[1]).read_text(encoding='utf-8').splitlines() if line.strip()]
actual = unicodedata.normalize('NFC', pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
missing = [line for line in expected if line not in actual]
if missing or '\ufffd' in actual or '\u25a1' in actual:
    raise SystemExit(f'Vietnamese smoke failed; missing={missing}')
print(f'Vietnamese smoke passed: {len(expected)}/{len(expected)} lines')
PY
