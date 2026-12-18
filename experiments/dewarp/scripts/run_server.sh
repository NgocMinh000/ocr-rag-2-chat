#!/usr/bin/env bash
# Gửi tuần tự ảnh vào engine server (127.0.0.1) rồi chép kết quả ra runs/<VARIANT>/<stem>/.
#   scripts/run_server.sh VARIANT INPUT_DIR LIST_FILE
# LIST_FILE: mỗi dòng một tên ảnh gốc (như trong manifest). Ảnh lấy ở INPUT_DIR/<stem>.png;
# thiếu file (vd. force bị content_loss) -> ghi "skipped" (kết quả = R0 theo định nghĩa).
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VARIANT=$1; IN=$2; LIST=$3
B=${B:-http://127.0.0.1:8780}
DATA=${DATA:-/home/minhdn/ai/ocr-rag-2-chat/var/engine-data}
OUT=$ROOT/runs/$VARIANT; mkdir -p "$OUT"; TIMING=$OUT/timing.tsv
[ -f "$TIMING" ] || echo -e "image\tstatus\tseconds\tjob_id" > "$TIMING"
while read -r name; do
  [ -z "$name" ] && continue
  stem=${name%.*}; f=$IN/$stem.png
  grep -q "^$name	completed" "$TIMING" && continue
  if [ ! -f "$f" ]; then printf "%s\tskipped\t0\t-\n" "$name" >> "$TIMING"; continue; fi
  t0=$(date +%s.%N)
  id=""; for try in 1 2 3 4 5 6; do
    resp=$(curl -s -X POST -H "Idempotency-Key: dewarp-$VARIANT-$stem${KEY_SUFFIX:-}" -H 'Content-Type: application/octet-stream' \
          --data-binary @"$f" "$B/v1/ocr/jobs?filename=$stem.png&parse_method=ocr&auto_rotate=false")
    id=$(printf '%s' "$resp" | python3 -c 'import sys,json
try: d=json.load(sys.stdin); print(d.get("job_id") or d.get("id") or "")
except Exception: print("")')
    [ -n "$id" ] && break
    echo "submit retry $try $name: ${resp:0:200}" >&2; sleep $((try * 10))
  done
  if [ -z "$id" ]; then printf "%s\tsubmit_failed\t0\t-\n" "$name" >> "$TIMING"; continue; fi
  st=""; deadline=$(( $(date +%s) + ${JOB_TIMEOUT:-900} ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    st=$(curl -s "$B/v1/ocr/jobs/$id" | python3 -c 'import sys,json;print(json.load(sys.stdin)["status"])' 2>/dev/null)
    case $st in completed|failed|canceled) break;; esac; sleep 1
  done
  case $st in completed|failed|canceled) ;; *) st="timeout";; esac
  printf "%s\t%s\t%.1f\t%s\n" "$name" "$st" "$(echo "$(date +%s.%N) - $t0" | bc)" "$id" >> "$TIMING"
  rm -rf "$OUT/$stem"; cp -r "$DATA/jobs/$id/attempt-1/result" "$OUT/$stem" 2>/dev/null
  echo "$VARIANT $name $st"
done < "$LIST"
echo ALLDONE "$VARIANT"
