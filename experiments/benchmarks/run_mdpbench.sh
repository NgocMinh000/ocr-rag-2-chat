#!/usr/bin/env bash
# Submit MDPBench images to the running engine server and copy results out.
set -u
T=/home/minhdn/ai/mineru-vietocr-test; M=$T/mdpbench
B=${B:-http://127.0.0.1:8780}
DATA=${DATA:-/home/minhdn/ai/ocr-rag-2-chat/var/engine-data}
mkdir -p $M/results; TIMING=${TIMING:-$M/results/timing.tsv}; echo -e "image\tstatus\tseconds\tjob_id" > $TIMING
for f in ${FILES:-$(cut -f2,3 $M/selection.tsv | tr "\t" " ")}; do
  st0=$(date +%s.%N)
  id=$(curl -s -X POST -H "Idempotency-Key: mdpbench-$f" -H 'Content-Type: application/octet-stream' \
        --data-binary @"$M/images/$f" "$B/v1/ocr/jobs?filename=$f&parse_method=ocr" \
        | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("job_id") or d.get("id"))')
  while :; do
    st=$(curl -s $B/v1/ocr/jobs/$id | python3 -c 'import sys,json;print(json.load(sys.stdin)["status"])' 2>/dev/null)
    case $st in completed|failed|canceled) break;; esac; sleep 0.5
  done
  printf "%s\t%s\t%.1f\t%s\n" $f $st "$(echo "$(date +%s.%N) - $st0" | bc)" $id >> $TIMING
  stem=${f%.*}; rm -rf $M/results/$stem; cp -r $DATA/jobs/$id/attempt-1/result $M/results/$stem 2>/dev/null
  echo "$f $st"
done
echo ALLDONE
