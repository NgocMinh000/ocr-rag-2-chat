#!/usr/bin/env bash
# Benchmark OCR_ENGINE_BATCH_SIZE on the resident server (port 8766, separate data dir).
set -u
ENGINE=/home/minhdn/ai/ocr-rag-2-chat
T=/home/minhdn/ai/mineru-vietocr-test
OUT=${OUT:-$T/batch-bench}; mkdir -p "$OUT"
PORT=8766; B=http://127.0.0.1:$PORT
DOCS="vinamilk_bctc_ifrs div_bctn hdbank_thuyetminh_2024"
SIZES="${SIZES:-16 64 256 1024}"
echo -e "batch\tdoc\tstatus\tseconds\tjob_id" > "$OUT/timing.tsv"
echo -e "batch\tpeak_vram_mib" > "$OUT/vram.tsv"

for bs in $SIZES; do
  data=$OUT/data-bs$bs; rm -rf "$data"
  (cd "$ENGINE" && OCR_ENGINE_DATA=$data OCR_ENGINE_BATCH_SIZE=$bs \
     exec bash bin/serve.sh --host 127.0.0.1 --port $PORT) > "$OUT/server-bs$bs.log" 2>&1 &
  srv=$!
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$OUT/vram-bs$bs.raw" &
  mon=$!
  s=$(date +%s)
  until [ "$(curl -s -o /dev/null -w '%{http_code}' $B/health/ready)" = 200 ]; do
    if [ $(( $(date +%s) - s )) -gt 400 ] || ! kill -0 $srv 2>/dev/null; then echo "bs=$bs server failed"; break; fi
    sleep 2
  done
  for d in $DOCS; do
    st0=$(date +%s.%N)
    id=$(curl -s -X POST -H "Idempotency-Key: bench-$bs-$d" -H 'Content-Type: application/octet-stream' \
          --data-binary @"$T/pdfs/$d.pdf" "$B/v1/ocr/jobs?filename=$d.pdf&parse_method=ocr" \
          | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("job_id") or d.get("id"))')
    while :; do
      st=$(curl -s $B/v1/ocr/jobs/$id | python3 -c 'import sys,json;print(json.load(sys.stdin)["status"])' 2>/dev/null)
      case $st in completed|failed|canceled) break;; esac; sleep 0.5
    done
    printf "%s\t%s\t%s\t%.1f\t%s\n" $bs $d $st "$(echo "$(date +%s.%N) - $st0" | bc)" $id >> "$OUT/timing.tsv"
  done
  kill $mon 2>/dev/null
  pkill -INT -P $srv 2>/dev/null; kill -INT $srv 2>/dev/null
  for i in $(seq 1 30); do kill -0 $srv 2>/dev/null || break; sleep 1; done
  kill $srv 2>/dev/null; wait $srv 2>/dev/null
  echo -e "$bs\t$(sort -n "$OUT/vram-bs$bs.raw" | tail -1)" >> "$OUT/vram.tsv"
  sleep 3
done
echo ALLDONE >> "$OUT/timing.tsv"
