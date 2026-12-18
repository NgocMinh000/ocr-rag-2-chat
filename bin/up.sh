#!/usr/bin/env bash
# Chạy cả bộ để phát triển: Qdrant → ocr (Service 1) → qa → backend → chat, chạy nền, log ở var/logs/.
#   bin/up.sh [start|stop|status] [tên…]      tên: qdrant ocr qa backend chat (mặc định tất cả)
# Thành phần nào đã trả lời health ở cổng của nó thì bỏ qua (kể cả khi do người khác chạy).
# stop chỉ dừng tiến trình do chính script này chạy (theo var/run/<tên>.pid).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
LOGS="$ROOT/var/logs" RUN="$ROOT/var/run"
mkdir -p -m 0700 "$LOGS" "$RUN" "$ROOT/var/files"

ALL=(qdrant ocr qa backend chat)
declare -A HEALTH=(
  [qdrant]=http://127.0.0.1:6333/readyz
  [ocr]=http://127.0.0.1:8780/health/live
  [qa]=http://127.0.0.1:8782/health/live
  [backend]=http://127.0.0.1:8781/health/live
  [chat]=http://127.0.0.1:8783/health/live
)
declare -A CMD=(
  [qdrant]="$ROOT/bin/qdrant.sh"
  [ocr]="$ROOT/bin/serve.sh --host 127.0.0.1 --port 8780 --server-files $ROOT/var/files --search off"
  [qa]="$ROOT/bin/qa.sh"
  [backend]="$ROOT/bin/backend.sh"
  [chat]="$ROOT/bin/chat.sh"
)

alive() { curl -fsS -m 2 -o /dev/null "${HEALTH[$1]}" 2>/dev/null; }
ours() { [[ -f "$RUN/$1.pid" ]] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

start() {
  local name=$1
  if alive "$name"; then echo "$name: đang chạy (${HEALTH[$name]})"; return; fi
  if ours "$name"; then echo "$name: tiến trình $(cat "$RUN/$name.pid") đang khởi động"; return; fi
  # shellcheck disable=SC2086
  setsid nohup ${CMD[$name]} >>"$LOGS/$name.log" 2>&1 < /dev/null &
  echo $! >"$RUN/$name.pid"
  for _ in $(seq 1 60); do
    alive "$name" && { echo "$name: đã chạy (pid $(cat "$RUN/$name.pid"))"; return; }
    ours "$name" || { echo "$name: dừng khi khởi động, xem $LOGS/$name.log" >&2; return 1; }
    sleep 1
  done
  echo "$name: chưa trả lời sau 60 s, xem $LOGS/$name.log" >&2
}

stop() {
  local name=$1
  if ! ours "$name"; then echo "$name: không có tiến trình do up.sh chạy"; rm -f "$RUN/$name.pid"; return; fi
  local pid; pid=$(cat "$RUN/$name.pid")
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
  for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  rm -f "$RUN/$name.pid"
  echo "$name: đã dừng"
}

status() {
  local name=$1 state
  alive "$name" && state="chạy" || state="không trả lời"
  ours "$name" && state="$state, pid $(cat "$RUN/$name.pid")"
  echo "$name: $state (${HEALTH[$name]})"
}

action=${1:-start}; shift || true
names=("$@"); [[ ${#names[@]} -gt 0 ]] || names=("${ALL[@]}")
for name in "${names[@]}"; do [[ -n "${HEALTH[$name]:-}" ]] || { echo "Không biết thành phần: $name" >&2; exit 2; }; done
case $action in
  start) for name in "${names[@]}"; do start "$name"; done
         [[ " ${names[*]} " == *" ocr "* ]] && echo "ocr cần thêm ~1 phút warm-up GPU trước khi /health/ready trả 200."
         [[ " ${names[*]} " == *" qa "* ]] && echo "qa nạp BGE-M3 + reranker nền (~30 s) trước khi /health/ready trả 200."
         true ;;
  stop) for (( i=${#names[@]}-1; i>=0; i-- )); do stop "${names[$i]}"; done ;;
  status) for name in "${names[@]}"; do status "$name"; done ;;
  *) echo "Dùng: bin/up.sh [start|stop|status] [qdrant ocr qa backend chat]" >&2; exit 2 ;;
esac
