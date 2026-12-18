# Vận hành

Kiến trúc và hợp đồng giữa các service: [SERVICES.md](SERVICES.md). Mỗi thành phần một instance trên một máy GPU,
chạy bằng user thường có quyền GPU, chỉ nghe 127.0.0.1. Không token/đăng nhập: ai vào được cổng là gọi được
toàn bộ API.

## Cả bộ bằng systemd

| Unit (`config/`) | Thành phần | Cổng | Dữ liệu (`/var/lib/ocr-rag-2-chat/…`) |
|---|---|---|---|
| `ocr-rag-2-chat-qdrant.service` | Qdrant | 6333 | `qdrant/` |
| `ocr-rag-2-chat.service` | Service 1: OCR + index (GPU) | 8780 | `engine-data/`, đọc `files/` |
| `ocr-rag-2-chat-qa.service` | Service 2: qa (reranker trên GPU, gọi LLM `:8090`) | 8782 | không có (`qa/` chỉ làm HOME) |
| `ocr-rag-2-chat-backend.service` | mini_backend | 8781 | `backend/`, `files/` |
| `ocr-rag-2-chat-chat.service` | Service 3: chat + UI | 8783 | `chat/` |
| `ocr-rag-2-chat.target` | cả bộ | | |

Thứ tự khởi động (`After=`): Qdrant → ocr, qa → backend (sau ocr) → chat (sau qa, backend). `After=` chỉ xếp thứ tự
lúc chạy tiến trình, không chờ health; các service tự chịu được thành phần phía sau chưa sẵn sàng: ocr ghi
`index_state=failed` khi Qdrant chưa lên, qa nạp model nền và `/health/ready` trả 503 tới khi xong, backend gửi
lại job OCR theo giãn cách 2→60 s, chat báo lỗi từng câu hỏi. Mỗi service `PartOf=` target, nên dừng hay khởi
động lại target là cả bộ. LLM `:8090` không thuộc bộ này (user `llm`, dùng chung); qa chạy được `/v1/retrieve`
khi LLM tắt, còn `/v1/answer` trả `llm_unavailable`.

Cài (cần root; không làm tự động trong lúc build):

```bash
sudo useradd --system --home /var/lib/ocr-rag-2-chat --shell /usr/sbin/nologin ocr   # thêm vào group có quyền GPU nếu cần
# repo ở /opt/ocr-rag-2-chat, .venv và models/ cài tại đó (bin/install.sh); user ocr đọc được repo
# và tokenizer Qwen (QA_LLM_TOKENIZER, mặc định /data/llm/models/Qwen3.5-4B)
sudo install -d -m 0750 /etc/ocr-rag-2-chat
sudo install -m 0640 config/engine.env.example /etc/ocr-rag-2-chat/engine.env     # bắt buộc
sudo install -m 0640 config/qa.env.example /etc/ocr-rag-2-chat/qa.env             # tùy chọn, như backend.env, chat.env
sudo install -m 0644 config/ocr-rag-2-chat*.service config/ocr-rag-2-chat.target /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ocr-rag-2-chat.target      # tự lên khi khởi động máy
systemctl list-units 'ocr-rag-2-chat*'
/opt/ocr-rag-2-chat/bin/smoke-chat.sh                  # upload → ready → hỏi → trích dẫn → ảnh trang
```

Thư mục dữ liệu do `StateDirectory=` tạo, chủ là `ocr`, quyền 0700. Đường dẫn dữ liệu đặt trong unit
(`Environment=`); file env ở `/etc/ocr-rag-2-chat/` ghi đè được. `/var/lib/ocr-rag-2-chat` có cùng bố cục với
`var/` của repo khi chạy bằng `bin/up.sh`. Cài `.venv` tại đường dẫn cuối cùng: unit gọi
`.venv/bin/python -m …`, không qua console script (shebang tuyệt đối, xem [INSTALL.md](INSTALL.md)).
`ProtectSystem=strict`, `NoNewPrivileges` không thay thế sandbox cho parser tài liệu.

Không chạy hai Qdrant trên cùng thư mục dữ liệu (ví dụ unit và `bin/up.sh`/`bin/qdrant.sh`): bản sau dừng ngay
vì khóa WAL (`Can't init WAL: WouldBlock`), không hỏng dữ liệu, nhưng unit sẽ khởi động lại liên tục. Tương tự với
các cổng 8780–8783: dừng `bin/up.sh stop` trước khi bật target.

Khi phát triển không có root: `bin/up.sh start|stop|status` chạy cùng thứ tự, log ở `var/logs/<tên>.log`.

### Log

Log của qa, backend, chat: một dòng mỗi request (trừ `/health`) và mỗi sự kiện, dạng
`thời gian MỨC service [request-id] logger: nội dung`, ra stdout → journald (`journalctl -u
ocr-rag-2-chat-qa -f`) hoặc `var/logs/` khi chạy bằng `bin/up.sh`. Request id lấy từ header `X-Request-ID` của bên
gọi (chữ, số, `._:-`, ≤ 100 ký tự), không có thì sinh mới; trả lại trong header response và chuyển tiếp khi gọi
service khác (chat → qa, chat → backend, qa → LLM, backend → ocr khi gọi trong một request như xóa tài liệu;
poller gửi job nền không có id, Service 1 cũng không ghi id vào log). Một câu hỏi trên UI vì thế có cùng id trong log
của chat và qa:

```text
INFO qa [5d9bc6b29e974dd8] qa: answer status=answered sources=5 citations=2 total=2553ms
INFO chat [5d9bc6b29e974dd8] chat: POST /api/conversations/…/messages 200 2635ms
```

Log không chứa nội dung câu hỏi, câu trả lời hay query string; tên file chỉ có ở log của Service 1 (job). Đổi mức
log bằng `LOG_LEVEL` (mặc định `INFO`). journald tự xoay vòng; `var/logs/` thì không, xóa khi service đã dừng.

### Số đo

`GET :8782/metrics` (qa, Prometheus 0.0.4, mất khi khởi động lại):

| Số đo | Ý nghĩa |
|---|---|
| `qa_ready`, `qa_models_loaded` | model đã nạp và Qdrant trả lời |
| `qa_llm_waiting`, `qa_llm_running` | số câu hỏi đang chờ LLM, có lời gọi LLM đang chạy không |
| `qa_answers_total{status}` | câu hỏi có kết quả: `answered`, `insufficient_evidence`, `clarify`, `chitchat` |
| `qa_errors_total{code}` | câu hỏi kết thúc bằng lỗi: `busy`, `llm_timeout`, `llm_unavailable`, `search_unavailable`, `internal` |
| `qa_llm_failures_total{code}` | lời gọi LLM lỗi, gồm cả bước viết lại câu hỏi (lỗi ở bước này không làm hỏng câu hỏi) |
| `qa_llm_tokens_total{kind}` | token `prompt` / `completion` |
| `qa_answer_seconds` | histogram thời gian một câu hỏi có kết quả (gồm chờ hàng đợi) |
| `qa_llm_seconds{purpose}` | histogram một lời gọi LLM, `rewrite` hoặc `answer` (không gồm chờ) |

Cần để ý: `qa_errors_total{code="busy"}` tăng (nhiều người hỏi cùng lúc hơn `QA_MAX_WAITING`), `llm_unavailable`
(server `:8090` tắt), tỉ lệ `insufficient_evidence` tăng đột ngột (collection rỗng hoặc sai). Service 1 có
`GET :8780/metrics` riêng (job theo trạng thái, GPU, đĩa); backend và chat chưa có `/metrics`, trạng thái tài liệu
xem ở `GET :8781/api/documents`.

## Service 1 (OCR)

Chỉ chạy OCR riêng, không cần cả bộ:

```bash
sudo systemctl enable --now ocr-rag-2-chat-qdrant ocr-rag-2-chat
sudo journalctl -u ocr-rag-2-chat -f
curl --fail http://127.0.0.1:8780/health/ready
```

CLI hỗ trợ --host/--port/--bundle-root/--data-dir. Env:

| Biến | Mặc định |
|---|---|
| OCR_ENGINE_BUNDLE | thư mục gốc repo (chứa `models/`, `examples/`), do bin/serve.sh đặt |
| OCR_ENGINE_DATA | `var/engine-data` qua bin/serve.sh |
| OCR_ENGINE_ALLOWED_HOSTS | localhost,127.0.0.1,[::1] |
| OCR_ENGINE_DEVICE | cuda:0 |
| OCR_ENGINE_WINDOW_SIZE / BATCH_SIZE | 16 / 64 |
| OCR_ENGINE_MAX_PENDING | 32 |
| OCR_ENGINE_JOB_TIMEOUT / STARTUP_TIMEOUT | 3600 / 300 giây |
| OCR_ENGINE_PUBLIC_ORIGIN | rỗng; exact HTTPS origin khi reverse proxy |
| OCR_ENGINE_SERVER_FILE_ROOTS | rỗng (tắt); các thư mục tuyệt đối, ngăn cách bằng `:` |
| OCR_ENGINE_AUTO_ROTATE | on; `off` để tắt tự xoay trang (job vẫn bật riêng được bằng `auto_rotate=true`) |
| OCR_ENGINE_AUTO_ROTATE_MIN_CONF / _MIN_MARGIN | 0.6 / 0.3 |
| OCR_ENGINE_DEWARP | on; `off` để tắt nắn phẳng ảnh cong (job vẫn bật riêng được bằng `dewarp=true`) |
| OCR_ENGINE_DEWARP_THREADS | 4 (số luồng CPU của onnxruntime khi nắn) |
| MINERU_OCR_DET_DB_BOX_THRESH | 0.3 (ngưỡng box của det OCR cho khối text; MinerU gốc 0.5, OCR bảng giữ 0.5). Đặt 0.5 để quay về như MinerU gốc; xem design/DEWARP.md mục 6.6 |
| OCR_ENGINE_CHUNK_TOKENIZER | rỗng: `models/bge-m3/tokenizer.json`, rồi cache Hugging Face; thiếu thì ước lượng token |
| OCR_ENGINE_INDEX | on; `off` để không tự index sau OCR (job vẫn bật riêng được bằng `index=true`) |
| OCR_ENGINE_QDRANT_URL / _COLLECTION | http://127.0.0.1:6333 / ocr_chunks |
| OCR_ENGINE_EMBED_MODEL | rỗng: `models/bge-m3` trong bundle |
| OCR_ENGINE_EMBED_BATCH_SIZE | 32 (chunk mỗi batch khi embed trên GPU) |
| OCR_ENGINE_SEARCH | on; `off` để API không nạp BGE-M3 trên CPU (~2.2 GB RAM) và `/v1/search` trả 404, khi service qa đảm nhận tìm kiếm (cờ `--search off`) |
| OCR_ENGINE_SEARCH_THREADS | 4 (luồng CPU embed câu truy vấn trong API) |

Qdrant: chạy `bin/qdrant.sh` (cùng user với service), cấu hình `config/qdrant.yaml`: chỉ nghe
127.0.0.1:6333, tắt gRPC, CORS và telemetry; dữ liệu ở `var/qdrant` (đổi bằng `QDRANT_DATA`). Qdrant không
có xác thực ở cấu hình này nên không mở cổng ra ngoài. Khởi động Qdrant trước service; nếu Qdrant dừng, OCR
vẫn chạy và job ghi `index_state=failed`, gọi `POST /v1/ocr/jobs/{id}/index` sau khi Qdrant chạy lại.
Sao lưu: dừng Qdrant rồi chép `var/qdrant`, hoặc dựng lại toàn bộ bằng cách index lại các job (vector chỉ là
dữ liệu dẫn xuất từ kết quả OCR). Tài nguyên đo trên V100 (2026-12-15): GPU worker thêm khoảng 1.1 GB VRAM
cho BGE-M3 fp16 (tổng khoảng 2.9 GB khi chạy), API process khoảng 2.2 GB RAM cho BGE-M3 trên CPU.

Chọn file có sẵn trên server (tab "Trên server" của web): khởi động bằng
`./bin/serve.sh --host 127.0.0.1 --port 8780 --server-files /đường/dẫn/thư-mục`
(lặp lại cờ cho nhiều thư mục; cờ ghi đè `OCR_ENGINE_SERVER_FILE_ROOTS`). Web chỉ duyệt
và đọc được file trong các thư mục này: đường dẫn được resolve, symlink trỏ ra ngoài và `..`
bị từ chối (403), file/thư mục ẩn không hiện, chỉ liệt kê định dạng engine hỗ trợ. API không
có xác thực, nên chỉ khai báo thư mục chứa tài liệu cần OCR, không khai báo `/` hay home.

Tự xoay trang (mặc định bật): trước OCR, model `PP-LCNet_x1_0_doc_ori` (ONNX, CPU, 6.8 MB) dò hướng
0°/90°/180°/270° của từng trang đi qua OCR. Trang lệch được xoay bằng thuộc tính `/Rotate`,
không dựng lại ảnh nên không mất chất lượng. Ngưỡng bảo thủ: chỉ xoay khi độ tin cậy ≥ 0.6
**và** hơn hướng 0° ít nhất 0.3, còn lại giữ nguyên và gắn cờ `uncertain` trong
`manifest.orientation`. Model nằm ở `models/doc_ori/` (ngoài git) và được
`bin/install.sh` tải bằng `bin/fetch-orientation-model.sh`: ghim theo commit Hugging Face và
kiểm tra SHA-256. Máy offline thì đặt `ORIENTATION_MODEL_FILE=/đường/dẫn/inference.onnx`.
`engine.sh doctor` và warm-up của server đều kiểm tra model: warm-up xoay ảnh mẫu tiếng Việt
180° và 90°, sai thì server không sẵn sàng. Tắt toàn server bằng `./bin/serve.sh --auto-rotate off`
hoặc `OCR_ENGINE_AUTO_ROTATE=off`; CLI dùng `engine.sh run --auto-rotate off`. Khi tắt, dữ liệu
đưa vào MinerU giống hệt từng byte so với bản không có tính năng.

Đo trên Tesla V100, 2026-12-04 (CLI, `--auto-rotate on`):

| Bộ dữ liệu | Kết quả |
|---|---|
| 200 ca xoay nhân tạo + 120 ảnh chụp MDPBench VI (chỉ bước dò hướng) | 200/200, 120/120; xoay nhầm trang thẳng: 0; độ tin cậy thấp nhất 0.76 |
| 3 ảnh MDPBench bị xoay, Word F1 tự xoay / xoay tay / không xoay | exampaper_1 72.1 / 72.6 / 9.8; slide_11 84.0 / 81.9 / 0.0; financialreport_47 23.1 / 24.0 / 0.0 |
| 17 ảnh MDPBench vốn thẳng + 6 PDF tiếng Việt (3 scan 20 trang, 3 có text layer) | `document.md` giống hệt từng byte với bản `68b2340`: 23/23; không trang nào bị xoay |
| Thời gian dò hướng | 0.12–0.27 s mỗi ảnh, 0.05–0.13 s mỗi trang PDF; tổng 8.9 s trên ~950 s (≈0.9%) |

Nắn phẳng ảnh cong (mặc định bật, chỉ ảnh): chạy sau tự xoay, trên CPU bằng onnxruntime với hai model
ở `models/dewarp/` (ngoài git): PP-OCRv5 mobile det để đo tỉ lệ chữ MinerU sẽ bỏ sót (D), và UVDoc
đã cắt graph để lấy lưới nắn và đo độ cong (C). Ảnh chỉ được nắn khi D ≥ 0.02, C ≥ 15‰, không vùng chữ
nào bị đẩy ra ngoài trang (nới lưới tối đa 4 ô, luôn cộng thêm 4 ô lề an toàn), và sau khi nắn
D′ ≤ D + 0.15; ngược lại ảnh giữ nguyên từng byte. Ngưỡng cố định trong code (đã đánh giá trên MDPBench VI),
không mở qua biến môi trường. Ảnh nắn được mã hóa JPEG q95 đúng như MinerU vẫn làm với mọi ảnh, rồi lưu
thành `corrected.jpg`. `bin/install.sh` cài model bằng `bin/fetch-dewarp-models.sh`: tải hai file ghim
theo commit Hugging Face, kiểm SHA-256, sinh `uvdoc_grid.onnx` bằng `onnx==1.23.2` trong một venv tạm
(cần mạng). Máy offline: `DEWARP_MODELS_DIR=/thư/mục` chứa sẵn `det.onnx` và `uvdoc_grid.onnx`.
Warm-up của server kiểm tra ảnh mẫu tiếng Việt phải giữ nguyên, và chính ảnh đó bị uốn cong phải được
nắn; sai thì server không sẵn sàng. Worker tốn thêm khoảng 1.1 GB RAM. Tắt toàn server bằng
`./bin/serve.sh --dewarp off` hoặc `OCR_ENGINE_DEWARP=off`; CLI dùng `engine.sh run --dewarp off`.

Đo qua server, 2026-12-07, 100 ảnh MDPBench VI gửi nguyên bản (tự xoay + tự nắn): Word F1 ảnh cong 67.6 → 85.0
(+17.4), ảnh chụp phẳng +2.6, trang số không đổi và không trang nào bị nắn, 0 ảnh giảm > 2 điểm do nắn;
TEDS ảnh cong có bảng 34.1 → 39.6. Bước nắn mất p95 2.33 s với ảnh được nắn, p95 0.94 s với ảnh phẳng
(CPU, 4 luồng). Chi tiết: [design/DEWARP.md](design/DEWARP.md) mục 6.4.

Batch 64 đã benchmark trên Tesla V100 32GB: kết quả giống hệt batch 16, nhanh hơn
~1.36 lần, VRAM đỉnh ~3.9GB. Window chỉ tăng sau benchmark tài liệu thực. `/metrics`
có readiness, jobs theo trạng thái, GPU allocated bytes và diskfree;
không phải tổng VRAM machine. `/api/health` có phiên bản/PID/model_instance_id để
kiểm tra worker thường trực. `var/engine-data/worker.log` chứa startup/error,
`jobs/{job_id}/engine.log` có job/document/attempt/worker identifiers và pipeline log.
Log local không tự rotate; theo dõi dung lượng, rotate khi service đã dừng.
Không bật Uvicorn access log chứa tên tài liệu/query.

## Mạng / reverse proxy

Không có xác thực hoặc tenant/user ACL. Dùng internal firewall và
HTTPS khi đi qua mạng; mặc định API bindloopback. Với reverseproxy, preserve Host
(allowlist chứa hostname public/internal), proxy không rewrite URL prefix, proxy
upstream dùng http://127.0.0.1:8780. API không tin X-Forwarded-*; đặt
`OCR_ENGINE_PUBLIC_ORIGIN=https://ocr.internal.example` (không dấu / cuối) và
giữ nguyên Origin để web HTTPS gọi API đúng. Origin khác bị từ chối;
không xóa/rewrite Origin tại proxy. Có thể dùng SSH tunnel localhost cho web test.
Server-to-server clients không cần Origin. Đặt maxbody250MiB, timeoutupload≥300s, proxy
không buffer toàn bộ upload trong RAM; giới hạn request tại proxy.
Không wildcard allowedhosts cho Internet. Nếu cần xác thực, triển khai tại reverse
proxy/tầng trên do người dùng quản lý. Không CORS cross-origin; không fetch URL do caller gửi.

## Phục hồi

Startup failed/warmup không5/5 → unavailable, không tự loop retry model sai;
xem worker.log, sửa config/driver/models và restartserver. Worker lost/OOM trong
job → restart model warmup, retry1. Timeout → failed JOB_TIMEOUT. Queue không mất
khi API restart; job đang chạy được requeue sau khi chắc chắn worker cũ đã chết.
Server crash SIGKILL có thể để GPU orphan còn sống; lần khởi động mới từ chối
exclusive gpu.lock để tránh duplicate. Dùng systemd KillMode=control-group;
khi chạy shell, dừng đúng worker PID còn lại rồi restart, không kill GPUprocess
khác máy. Nếu service unavailable sauwarmupfail, restart sau khi sửa lỗi.

Đĩa đầu vào/queue/result nằm cùng local data volume, không dùng NFS/SMB cho WAL.
Filesystem phải hỗ trợ atomic rename/fsync. Completed chỉ sau file và marker
fsync + rename + SQLite commit; artifact chỉ phục vụ whitelist manifest.
Không tự xóa partial/debug vì bản engine này không triển khai lifecycle lưu trữ.
Theo dõi đĩa, dừng service trước khi backup/snapshot data nhất quán hoặc bảo trì
thư mục jobs; không sửa engine.sqlite3/jobfile khi worker đang chạy.
Không tự triển khai delete result/ack-storage endpoint.
