#!/usr/bin/env bash
E=/home/minhdn/ai/ocr-rag-2-chat; T=/home/minhdn/ai/mineru-vietocr-test
OUT=$T/results; mkdir -p $OUT; : > $OUT/timing.tsv
for f in $T/pdfs/*.pdf; do n=$(basename $f .pdf)
  for m in ocr auto; do d=$OUT/$n-$m; [ -e $d ] && continue
    s=$(date +%s.%N); bash $E/bin/engine.sh run --input $f --output $d --parse-method $m > $OUT/$n-$m.log 2>&1; rc=$?
    printf "%s\t%s\t%s\t%.1f\n" $n $m $rc $(echo "$(date +%s.%N) - $s" | bc) >> $OUT/timing.tsv
  done
done
echo ALLDONE >> $OUT/timing.tsv
