# Changelog

## Vận hành (bước 9) — 2026-12-18

- Unit systemd cho cả bộ trong `config/`: Qdrant, ocr (Service 1), qa, backend, chat và `ocr-rag-2-chat.target`;
  thứ tự khởi động, `PartOf`, dữ liệu bằng `StateDirectory` dưới `/var/lib/ocr-rag-2-chat`. Unit Service 1 chạy
  `python -m`, `--server-files …/files --search off`; `engine.env.example`: `OCR_ENGINE_DATA=…/engine-data`.
- qa: `GET /metrics` (Prometheus) — câu hỏi theo status, lỗi theo code, token, histogram thời gian câu hỏi và LLM,
  hàng đợi LLM.
- `docs/OPERATIONS.md`: cài cả bộ, log có request id, bảng số đo; README và ARCHITECTURE cập nhật theo 3 service.

## Đánh giá hỏi đáp và smoke đầu-cuối (bước 8) — 2026-12-18

- `tools/eval/eval_qa.py`: đánh giá `/v1/answer` trên bộ 53 câu (có đáp án, nối tiếp, ngoài phạm vi, suýt trúng),
  chấm tự động + CSV chấm tay. Kết quả: 31/33 đúng, 9/10 câu nối tiếp, 10/10 từ chối đúng, 0 bịa; p50 2.9 s
  ([docs/EVALUATION.md](docs/EVALUATION.md#hỏi-đáp)).
- qa: luật prompt không lấy số của đại lượng khác; câu trả lời mở đầu bằng "tài liệu không nêu…" thành
  `insufficient_evidence` nhưng giữ văn bản và trích dẫn; bỏ `[n]` khỏi lịch sử khi viết lại câu hỏi.
- `bin/smoke-chat.sh`: smoke đầu-cuối qua chat với PDF mẫu.

## Chat service và UI (bước 7) — 2026-12-18

- Service 3 (`:8783`): UI hỏi đáp một trang (phiên, upload kéo thả, danh sách tài liệu, giới hạn câu hỏi trong tài
  liệu đã chọn, trả lời có trích dẫn `[n]` mở ảnh trang với vùng được tô); phiên và tin nhắn trong SQLite; SSE
  chuyển tiếp từ qa kèm sự kiện `message`/`saved`; proxy `/api/documents*` sang mini_backend.
- `tools/smoke_chat.py`: smoke test đầu-cuối upload → ready → hỏi → trích dẫn → ảnh trang.

## mini_backend (bước 6) — 2026-12-18

- `POST/GET/DELETE /api/documents`, `/file`, `/pages/{n}`, `/api/events`: upload multipart nhận theo luồng vào
  `var/files`, chống trùng theo sha256, gửi Service 1 qua `from-server` (OCR + index), poller ánh xạ trạng thái
  `uploaded → processing → indexing → ready | failed`, xóa chunk + file, outbox sự kiện trong SQLite.
- Service 1: `POST /v1/ocr/jobs/from-server` công khai, tham số `filename` (tên hiển thị trong job và Qdrant);
  `index_info.pages`.

## Service qa: trả lời bằng LLM (bước 5) — 2026-12-18

- `POST /v1/answer` (JSON hoặc SSE `stage` → `sources` → `answer` → `done` | `error`): xã giao không gọi LLM; viết
  lại câu hỏi nối tiếp khi có lịch sử (`QA_ANALYZE`); ngưỡng dẫn chứng trước LLM; prompt có nguồn đánh số và header
  trang, cắt theo tokenizer Qwen; hậu kiểm trích dẫn `[n]` bằng code; hàng đợi LLM (`QA_MAX_WAITING`, quá thì 503).
- Chạy thật với Qwen3.5-4B trên 10 câu: 9/9 đúng có trích dẫn, câu ngoài phạm vi bị từ chối; tổng thời gian trung vị
  3.6 s, không đổi rõ khi Service 1 đang OCR ([docs/EVALUATION.md](docs/EVALUATION.md#trả-lời-bằng-llm-service-qa)).
- `bin/serve.sh`, `bin/engine.sh` chạy `python -m …`, không phụ thuộc shebang của console script trong `.venv`.

## Service qa: truy hồi + rerank (bước 4) — 2026-12-18

- `POST /v1/retrieve` của qa: BGE-M3 trên CPU → Qdrant hybrid (30 ứng viên) → `bge-reranker-v2-m3` fp16 trên GPU
  → gộp chunk liền kề cùng trang; `/health/ready` kiểm model, Qdrant và `embed_model` của collection.
- `bin/fetch-reranker-model.sh` (commit `953dc6f`, SHA-256), `bin/install.sh` gọi nó.
- Đo trên 65 câu (thêm câu header và 20 câu ngoài phạm vi): rerank nâng hit@1 0.800 → 0.978; chốt
  `QA_RERANK_TEXT=section`, `QA_EVIDENCE_THRESHOLD=0.05`, `QA_MIN_RERANK=0.02`; header trang không embed.
- `tools/eval/eval_retrieval.py --target qa` (ngưỡng, phân bố điểm), `tools/eval/index_eval_set.py`.
- `bin/up.sh` chạy Service 1 với `--search off` (qa đảm nhận tìm kiếm).

## Tách 3 service: bước 2–3 — 2026-12-18

- Thiết kế và kế hoạch: [docs/SERVICES.md](docs/SERVICES.md) (ocr, qa, chat + backend tạm).
- Cổng mặc định của Service 1 đổi 8765 → **8780** (8765 đang bị tiến trình khác chiếm); backend 8781, qa 8782,
  chat 8783.
- Package `service_contracts` (hợp đồng dữ liệu), `service_common` (request id, log, health, env), khung
  `mini_backend`, `qa_service`, `chat_service`; `bin/backend.sh`, `bin/qa.sh`, `bin/chat.sh`, `bin/up.sh`.
- Service 1: `DELETE /v1/documents/{document_id}` (xóa chunk khỏi Qdrant, `index_state=deleted`);
  `OCR_ENGINE_SEARCH=on|off` / `--search`; `/api/health` có thêm mục `index`; payload Qdrant và kết quả
  `/v1/search` có `page_headers`.

## Embedding + Qdrant — 2026-12-15

- Package `ocr_index`: BGE-M3 dense (1024) + sparse viết bằng transformers, ghi Qdrant collection
  `ocr_chunks`, tìm kiếm `hybrid` (RRF) / `dense` / `sparse`; CLI `python -m ocr_index index|search|stats`.
- GPU worker tự index sau mỗi job completed (fail-soft); tham số `index` khi gửi job, `OCR_ENGINE_INDEX`;
  SQLite schema 4 thêm `index_requested`, `index_state`, `index_info`.
- API: `POST /v1/search`, `POST /v1/ocr/jobs/{id}/index`; `/api/health` có trạng thái tìm kiếm.
  Câu hỏi embed trên CPU trong API process.
- Web: ô tìm kiếm, bấm kết quả mở job và tô chunk; dòng thông tin job ghi trạng thái index.
- `bin/qdrant.sh`, `config/qdrant.yaml` (chỉ 127.0.0.1), `bin/fetch-qdrant.sh` (v1.20.3 musl, SHA-256),
  `bin/fetch-embedding-model.sh` (BGE-M3 `5617a9f`, SHA-256); `bin/install.sh` gọi cả hai.
- Tokenizer chunk mặc định lấy `models/bge-m3/tokenizer.json`.
- `tools/eval/eval_retrieval.py` và kết quả 40 câu hỏi trong [docs/EVALUATION.md](docs/EVALUATION.md).

## ocr-rag-2-chat — 2026-12-15

Gom engine `mineru-vietocr-engine` và các lab `mineru-vietocr-*` thành một service, repo đổi tên thành
`ocr-rag-2-chat`.

- Bố cục mới: mã ở `src/` (cài editable), lệnh ở `bin/`, cấu hình ở `config/`, tài liệu gộp về `docs/`,
  model ở `models/` (gộp `models-extra/`), dữ liệu chạy ở `var/engine-data`, mẫu thử ở `data/` (ngoài git).
- Chunking thành package `ocr_chunking` (một bản duy nhất, có CLI `python -m ocr_chunking` và test);
  server dùng package này cho `GET /api/jobs/{id}/chunks`. Công cụ đánh giá chuyển vào `tools/eval/`.
- `bin/install.sh` cài online cho V100 (torch cu126) với `config/constraints.txt`.
- Bỏ gói bàn giao 02/12 (SHA256SUMS, RELEASE.json, verification/, tools kiểm tra bàn giao), bản đóng gói
  offline cu130 (`portable/`), service RabbitMQ/PostgreSQL/Docker cũ (`service/`, `deploy/`), backend web
  standalone cũ (`web_demo/app.py`) và tài liệu trùng lặp. Tất cả vẫn xem được trong lịch sử git.
- Mã thử nghiệm (rebuild PDF, lab dewarp, script benchmark) chuyển vào `experiments/`.

## 3.4.0-vietocr.2 — 2026-09-14

- Thêm REST API nội bộ, PostgreSQL job/outbox và RabbitMQ document worker.
- Giữ nguyên MinerU pipeline; worker gọi trực tiếp `do_parse` cho toàn document.
- Thêm MinIO artifact manifest, retry/lease/reconciler, Redis cache và metrics.
- Thêm full Docker Compose stack, migration, model bootstrap và tài liệu dịch vụ.
- Hỗ trợ PDF/ảnh/OOXML native cùng TXT UTF-8 passthrough.
- Hardening request/message size, trusted host, MinIO conditional download,
  OOXML zip-bomb/path traversal, multi-frame image và atomic model checksum.
- Khóa dependency control plane, nâng FastAPI/Starlette đã vá và thêm security
  scan, structured log, queue/GPU metrics cùng cleanup artifact dở dang.
- Hoàn thiện bộ tài liệu tích hợp gồm API, event, artifact, error, configuration,
  security, runbook, testing và mô tả đầy đủ luồng document-level.
- Sửa idempotency để reuse không phụ thuộc source còn tồn tại, làm phẳng response
  artifact `/result`, kiểm extension trước MinIO và thêm invariant DB.
- Khóa lại lease expiry bên trong row-lock transaction để tránh recovery nhầm
  job vừa heartbeat; xóa lỗi attempt cũ khi cancel và bổ sung constraint dữ liệu.
- Đồng bộ OpenAPI runtime/static, kiểu metadata artifact, provenance parse method
  Office/TXT và tuyên bố hỗ trợ service đúng Python 3.12.
- Chốt rõ VietOCR Transformer pretrained là engine V1; không fine-tune/hybrid.
- Chuyển MinIO/MC sang registry chính thức `quay.io` sau kiểm tra pull thực tế.
- Làm `storage-init` idempotent, bật versioning source và quản lý lifecycle debug
  bằng rule ID ổn định thay vì cộng dồn rule qua mỗi lần deploy.
- Cho phép Compose forward các giới hạn/lease/retry/topology chính; worker ép
  model runtime offline và smoke wrapper dùng cùng cấu hình production.
- Thu gọn worker thành inference-only: bỏ training dependencies VietOCR cũ,
  nâng Pillow/gdown, gỡ build tooling khỏi cả hai image; bổ sung soak 200 trang,
  process-death lease recovery và báo cáo validation/security residual risk.
- Nâng control base từ Python 3.12.3 lên 3.12.14 Bookworm theo digest sau khi
  image scan phát hiện OpenSSL/OS CVE đã có bản vá trong base cũ.
- Áp dụng OS security updates trong cả hai image; Trivy scan cuối xác nhận control
  và lớp OS worker không còn HIGH/CRITICAL. Ghi nhận riêng ba HIGH còn tồn dư ở
  Transformers 4.57.6 do MinerU 3.4.0 chưa tương thích fixed major 5.x.
- Bọc cả inference và artifact upload trong hard-timeout; rebuild image từ đúng
  source, đối chiếu checksum source-image và chạy lại Compose E2E/OCR offline.

## 3.4.0-vietocr.1 — 2026-09-14

- Thêm public OCR language `vi`.
- Thêm adapter batch VietOCR với output `(text, confidence)` tương thích MinerU.
- Giữ detector Paddle/PytorchOCR và bỏ tải Paddle recognizer khi dùng VietOCR.
- Bundle config `vgg_transformer` và `vgg_seq2seq` để không tải config từ xa.
- Thêm cấu hình qua biến môi trường, benchmark, smoke fixture và tài liệu.
- Xác minh end-to-end 5/5 dòng; 175 test và 5 subtest của workspace đã qua.
