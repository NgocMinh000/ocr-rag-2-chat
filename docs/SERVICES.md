# Kiến trúc 3 service và kế hoạch triển khai

Tài liệu này mô tả cách tách repo thành 3 service theo thiết kế đích (OCR, hỏi đáp, chat) cùng một backend
nhỏ thay tạm backend của hệ thống lớn, và kế hoạch triển khai từng bước. Trạng thái: **thiết kế, chưa triển
khai** (18/12/2026). Kiến trúc hiện có của service OCR: [ARCHITECTURE.md](ARCHITECTURE.md); tìm kiếm:
[RETRIEVAL.md](RETRIEVAL.md).

## 1. Phạm vi giai đoạn demo

Thiết kế đích (bản vẽ tay):

```text
BE (hệ thống lớn) ──đọc file──► MinIO
   │  ▲    ▲
   │  │    └─ trạng thái tài liệu ◄── Kafka ◄──► Service 1: OCR worker + index worker ──ghi vector──► Qdrant
   │  └─────────────────────────────────────────────────────────────────────────────────────────────────▲
   ├──HTTP──► Service 2: semantic search + RAG ──đọc────────────────────────────────────────────────────┘
   └◄──────► Service 3: chatbot (lịch sử chat trên Redis, dữ liệu trên PostgreSQL)
```

Giai đoạn này **chưa có** Kafka, MinIO, PostgreSQL, Redis và chưa truy cập được BE của hệ thống lớn. Các quyết
định đã chốt:

| Quyết định | Nội dung |
|---|---|
| Đường đi của chat | Service 3 (chat) gọi **thẳng** Service 2 (qa) bằng HTTP, không qua BE, không qua Kafka |
| Kho tài liệu | **Một kho chung** cho mọi người dùng, không phân quyền theo người dùng; người dùng tự upload file |
| LLM | Qwen3.5-4B đang chạy sẵn tại `127.0.0.1:8090` (API kiểu OpenAI), dùng để thử nghiệm |
| Tên Service 2 | `qa` (package `qa_service`) |
| Thay BE lớn | `mini_backend` trong repo: lưu file trong thư mục dự án, registry tài liệu |

Ngoài phạm vi: đăng nhập, phân quyền, nhiều tenant, model dịch (BGE-M3 và Qwen đều đa ngôn ngữ), triển khai
nhiều máy.

## 2. Kiến trúc giai đoạn demo

```text
Trình duyệt (SSH tunnel)
   │  chỉ nói chuyện với một origin
   ▼
Service 3: chat (:8783) ──── /api/documents* (proxy) ────► mini_backend (:8781)
   │  UI chat + upload, phiên, lịch sử (SQLite)              │  file: var/files/  (thay MinIO)
   │                                                         │  registry tài liệu + outbox sự kiện (SQLite)
   │ POST /v1/answer (stream SSE)                            │  gửi job: POST /v1/ocr/jobs/from-server
   ▼                                                         │  trạng thái: poll GET /v1/ocr/jobs/{id}   (thay Kafka)
Service 2: qa (:8782, không trạng thái)                      ▼
   │  phân tích câu hỏi → hybrid search → rerank         Service 1: ocr (:8780, có sẵn)
   │  → ngưỡng dẫn chứng → prompt → LLM → kiểm trích dẫn     API + GPU worker: OCR → chunk → BGE-M3 → Qdrant
   │                                                         │
   ├── đọc ──────────────────► Qdrant (:6333) ◄── ghi ───────┘
   └── /v1/chat/completions ─► LLM Qwen3.5-4B (:8090, của user `llm`, dùng chung với bot nhắc việc)
```

Mọi service chỉ nghe `127.0.0.1`. Người dùng vào bằng SSH tunnel tới cổng của chat
(`ssh -N -L 8783:127.0.0.1:8783 USER@MÁY`). Không có xác thực giữa các service ở giai đoạn này.

Cổng chọn ngoài các cổng đang có tiến trình nghe trên máy (18/12/2026: 22, 53, 6333 (Qdrant của repo), 8000, 8090,
8123, 8765, 9000 và vài cổng tạm trên 30000). Service 1 trước đây mặc định 8765, nay là 8780 vì 8765 đang bị một
`python3 -m http.server` khác chiếm. Giá trị chuẩn nằm ở `service_contracts.DEFAULT_PORTS`.

### Thành phần và dữ liệu sở hữu

| Thành phần | Mã nguồn | Cổng | Sở hữu | Không làm |
|---|---|---|---|---|
| Service 1: ocr | `src/mineru_vietocr_engine`, `src/ocr_chunking`, `src/ocr_index` | 8780 | job OCR, kết quả, point trong Qdrant | không biết người dùng, phiên chat |
| Service 2: qa | `src/qa_service` (mới) | 8782 | không có dữ liệu riêng | không ghi Qdrant, không lưu lịch sử |
| Service 3: chat | `src/chat_service` (mới) | 8783 | phiên chat, tin nhắn, bộ nhớ hội thoại | không gọi Service 1 trực tiếp |
| mini_backend | `src/mini_backend` (mới) | 8781 | file gốc, `document_id`, trạng thái tài liệu, outbox | không OCR, không embed |
| Hợp đồng dùng chung | `src/service_contracts` (mới) | | model Pydantic của request/response/sự kiện | không có logic |
| Qdrant | `bin/qdrant.sh` | 6333 | collection `ocr_chunks` | |
| LLM | `/data/llm` (ngoài repo) | 8090 | | repo **không sửa** server này |

`document_id` chỉ do mini_backend sinh (UUID). Service 1 nhận nó khi tạo job và ghi vào payload Qdrant;
qa và chat chỉ đọc.

### Thay thế tạm và đường nâng cấp

Mỗi chỗ thay tạm được viết sau một interface nhỏ ("cổng") để sau này đổi cài đặt mà không sửa logic.

| Đích | Giai đoạn demo | Cổng trong mã | Khi nâng cấp |
|---|---|---|---|
| MinIO | thư mục `var/files/` | `mini_backend.storage.FileStorage` (`put/open/delete/path`) | `MinioStorage`; Service 1 cần nhận object key thay vì đường dẫn |
| Kafka (gửi tài liệu) | HTTP `from-server` | `mini_backend.ocr_client.OcrClient.submit()` | publish `document.submitted`; Service 1 thêm consumer |
| Kafka (trạng thái) | poll mỗi 2 s + bảng `outbox` | `mini_backend.events` | Service 1 publish; mini_backend consume |
| PostgreSQL | SQLite (`var/backend/backend.sqlite3`) | SQL thuần, không dùng tính năng riêng của SQLite ngoài WAL | đổi driver |
| Redis (lịch sử chat) | SQLite (`var/chat/chat.sqlite3`) | `chat_service.history` | `RedisHistory` |
| BE lớn | mini_backend | hợp đồng `/api/documents*` ở mục 5.1 | chat trỏ sang BE thật nếu BE giữ cùng hợp đồng |
| LLM | `:8090` | `qa_service.llm.LLMClient` (API kiểu OpenAI) | đổi URL/model qua biến môi trường |

## 3. Ràng buộc tài nguyên

Một máy: Tesla V100-SXM2 32 GB (compute 7.0: không BF16, không FlashAttention 2), 12 CPU, 62 GB RAM.

| Trên GPU | VRAM | Ghi chú |
|---|---:|---|
| LLM Qwen3.5-4B (`:8090`) | 9.1 GB | fp16, SDPA, khóa toàn cục: **một request một lúc**, không stream, tối đa 1024 token ra |
| App khác của `sysadmin` (`:8000`) | 2.0 GB | không thuộc repo |
| Service 1 GPU worker (OCR + BGE-M3) | ~2.9 GB | |
| Reranker `bge-reranker-v2-m3` (qa) | 1.5 GB (đo) | fp16; rerank 30 ứng viên 90–125 ms |
| **Tổng dự kiến** | **~16 GB / 32 GB** | Bộ nhớ đủ; điểm nghẽn là **sức tính** dùng chung |

Đo ngày 18/12/2026: một request 1.429 token vào, 148 token ra tới `:8090` mất **11 s**. Ước tính thô một câu
trả lời RAG (~3.000 token ngữ cảnh, ~250 token ra) là **20 s trở lên**, và lâu hơn khi OCR đang chạy hoặc bot
nhắc việc đang gọi. Thiết kế qa (mục 6) xoay quanh ràng buộc này: mỗi câu hỏi gọi LLM ít lần nhất có thể và
người dùng thấy nguồn trước khi có câu trả lời.

RAM: BGE-M3 trên CPU cần ~2.2 GB mỗi process nạp nó. Khi qa đã có endpoint tìm kiếm riêng, tắt phần tìm kiếm
trong API Service 1 (bước 3) để không nạp hai bản.

## 4. Các luồng chính

### 4.1 Upload tài liệu

```text
1. Trình duyệt ──multipart──► chat POST /api/documents ──proxy──► mini_backend POST /api/documents
2. mini_backend: kiểm tra đuôi/kích thước → stream vào var/files/tmp → sha256
   ├─ sha256 đã có và chưa xóa → trả tài liệu cũ (HTTP 200, "duplicate": true); tài liệu cũ failed → xử lý lại
   └─ mới: đổi tên atomic thành var/files/{document_id}{suffix}; ghi documents(status=uploaded); outbox document.submitted
3. Poller (đánh thức ngay khi có upload) → Service 1 POST /v1/ocr/jobs/from-server?path=…&document_id=…&filename=…&index=true
                  Idempotency-Key: doc-{document_id}-g{generation}   → lưu job_id, status=processing
4. Poller (mỗi 2 s, các tài liệu chưa kết thúc) → GET /v1/ocr/jobs/{job_id} → ánh xạ trạng thái (bảng dưới)
5. Trình duyệt poll chat GET /api/documents (hoặc /api/documents/{id}) để hiện tiến độ
```

| Service 1: `status` / `index_state` | Tài liệu (`documents.status`) |
|---|---|
| (chưa gửi được: Service 1 chưa ready, hàng đợi đầy, mất kết nối) | `uploaded`, `error` = "Đang chờ Service 1: …" (gửi lại sau 2, 4, 8, 16, 32, 60, 60 s; lần thứ 8 vẫn lỗi → `failed`, tổng ≈ 3 phút, đủ cho Service 1 warm-up) |
| (Service 1 từ chối hẳn: 400, 403, 413, 415…) | `failed` ngay |
| `queued`, `processing`, `storing` | `processing` |
| `completed` + `pending` / `indexing` | `indexing` |
| `completed` + `indexed` | `ready` (lưu `points` từ `index_info`) |
| `failed`, `canceled`, hoặc `completed` + `failed`/`skipped`/`deleted`; job không còn (404) | `failed` (lưu `error`) |

Poller chỉ thấy trạng thái tại lúc hỏi: tài liệu nhỏ có thể đi thẳng `processing` → `ready`, khi đó outbox không có
`document.indexing`. Upload lại một tài liệu `failed` (cùng nội dung) tăng `generation` nên Service 1 nhận khóa
idempotency mới và tạo job mới. Tên file gốc chỉ là `filename` hiển thị (đi vào payload Qdrant để trích dẫn hiện
đúng tên); trên đĩa file mang tên `{document_id}{suffix}`, quyền 0600, nên Service 1 phải chạy cùng user với
mini_backend.

Service 1 đọc file qua `from-server` nên `OCR_ENGINE_SERVER_FILE_ROOTS` phải chứa `var/files` (tuyệt đối). Đây
cũng là mô hình gần với "Service 1 đọc file ở MinIO" nhất: chỉ gửi vị trí file, không gửi bytes.

### 4.2 Hỏi đáp

```text
1. Trình duyệt ──► chat POST /api/conversations/{id}/messages {content, document_ids?}
2. chat: lưu tin nhắn user; lấy 6 lượt gần nhất (cắt ~1.500 token) → POST qa /v1/answer (SSE)
3. qa phát sự kiện: stage(analyzing) → stage(retrieving) → sources → stage(generating) → answer → done
4. chat chuyển tiếp từng sự kiện cho trình duyệt (SSE); khi done thì lưu tin nhắn assistant + citations + status
5. Người dùng bấm [n] → chat GET /api/documents/{id}/pages/{page+1} (proxy → BE → Service 1) → tô bbox trên ảnh trang
```

### 4.3 Xóa tài liệu

```text
chat DELETE /api/documents/{id} → mini_backend:
  - status ∈ {processing, indexing} → 409 (demo: không xóa khi đang xử lý, tránh index ghi lại sau khi xóa)
  - gọi Service 1 DELETE /v1/documents/{document_id} (mới, bước 3) → xóa point trong Qdrant
  - xóa file trong var/files, documents.status=deleted (giữ dòng để tra lịch sử, sha256 được upload lại)
```

Tin nhắn cũ trích dẫn tài liệu đã xóa vẫn hiện văn bản trích dẫn (lưu trong tin nhắn), nhưng không mở được
ảnh trang.

## 5. Hợp đồng API

Tất cả JSON UTF-8. Lỗi theo dạng FastAPI `{"detail": "..."}`. Mỗi request mang `X-Request-ID` (chat sinh nếu
thiếu, chuyển tiếp qua BE/qa/Service 1, ghi vào log của mọi service).

### 5.1 mini_backend (:8781)

| Method | Đường dẫn | Mô tả |
|---|---|---|
| `POST` | `/api/documents` | multipart `file` (nhận theo luồng, không qua file tạm). 201 tài liệu mới (header `Location`); 200 nếu trùng sha256 (`duplicate: true`). 400 không phải multipart/thiếu file/file rỗng; 413 quá `BACKEND_MAX_BYTES` (mặc định 250 MiB, bằng Service 1); 415 đuôi không hỗ trợ |
| `GET` | `/api/documents?status=&limit=&offset=` | `{"items": [Document…], "total", "limit", "offset"}`, mới nhất trước; mặc định bỏ tài liệu đã xóa, `status=deleted` để xem; `limit` 1–200 (50) |
| `GET` | `/api/documents/{id}` | Một tài liệu (cả tài liệu đã xóa); 404 nếu không có |
| `DELETE` | `/api/documents/{id}` | Xem 4.3; trả tài liệu với `status: deleted` (gọi lại vẫn 200). 409 đang xử lý; 502 Service 1 không xóa được |
| `GET` | `/api/documents/{id}/file` | File gốc, `Content-Disposition: inline` với tên gốc; 404 sau khi xóa |
| `GET` | `/api/documents/{id}/pages/{n}` | Ảnh PNG trang `n` (đếm từ 1) như Service 1 đã OCR (đã xoay/nắn); proxy `GET /api/jobs/{job_id}/pages/{n}`; 404 ngoài phạm vi |
| `GET` | `/api/events?after=&limit=` | Outbox theo `seq`: `{"events": [{"seq", …DocumentEvent}], "next"}` (tra cứu, kiểm thử) |
| `GET` | `/health/live`, `/health/ready` | ready khi thư mục file ghi được, DB mở được và Service 1 trả lời `/health/live` |

Tài liệu:

```json
{"document_id": "6f1c…", "filename": "quy-che.pdf", "suffix": ".pdf", "size": 1234567, "sha256": "…",
 "status": "ready", "job_id": "…", "pages": 11, "points": 58, "error": null,
 "created_at": "2026-12-18T08:00:00Z", "updated_at": "…", "duplicate": false}
```

`pages` là số trang của tài liệu (Service 1 trả trong `index_info` khi index xong); `error` cũng dùng để báo lý do
đang chờ khi `status=uploaded`.

Đuôi hỗ trợ: lấy đúng tập Service 1 nhận (`SUPPORTED_SUFFIXES` trong `mineru_vietocr_engine/cli.py`, module
không import torch) thay vì chép lại danh sách.

### 5.2 Service 2: qa (:8782)

`POST /v1/answer`, `Accept: text/event-stream` (SSE) hoặc `application/json` (chờ hết, dùng cho test/eval):

```json
{"question": "Sinh viên cần bao nhiêu tín chỉ để tốt nghiệp?",
 "history": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}],
 "document_ids": null,
 "options": {"limit": 5, "debug": false}}
```

`question` 1–2.000 ký tự; `history` tối đa 12 tin nhắn (6 lượt); `document_ids` tối đa 100, `null` = cả kho.

Sự kiện SSE (`event:` / `data:` JSON):

| Sự kiện | Dữ liệu |
|---|---|
| `stage` | `{"stage": "queued" \| "analyzing" \| "retrieving" \| "generating", "position": null}` (`position` = số lời gọi LLM đứng trước, chỉ có khi `queued`) |
| `sources` | `{"query": "<câu đã viết lại>", "sources": [Source…]}` trước khi gọi LLM |
| `answer` | `{"text": "…[1]…[2]"}` (một lần; khi LLM có stream thì đổi thành nhiều `delta`) |
| `done` | Kết quả cuối (dưới) |
| `error` | `{"code": "llm_timeout" \| "llm_unavailable" \| "busy" \| "search_unavailable" \| "internal", "message": "…"}`; là sự kiện cuối, không có `done` |

Kết quả cuối (cũng là body khi gọi JSON):

```json
{"status": "answered",
 "answer": "Sinh viên cần tối thiểu 120 tín chỉ [1].",
 "query": "Sinh viên cần bao nhiêu tín chỉ để tốt nghiệp?",
 "citations": [{"n": 1, "document_id": "6f1c…", "filename": "quy-che.pdf", "page": 3, "bbox": [..], "bboxes": [..],
                "page_width": 1191, "page_height": 1684, "unit_id": "…", "text": "…", "rerank_score": 0.91}],
 "sources": [Source…],
 "timing_ms": {"retrieve": 210, "rerank": 120, "queue": 0, "llm": 2600, "total": 3100},
 "llm_usage": {"prompt_tokens": 2450, "completion_tokens": 31, "total_tokens": 2481},
 "debug": null}
```

`timing_ms` chỉ có các bước đã chạy (`analyze` khi viết lại câu hỏi; `queue`, `llm` khi gọi LLM trả lời).
`options.debug=true` thêm `debug`: `rewrite`, `top_rerank`, `prompt` (messages gửi LLM), `context_tokens`,
`raw_answer`, `finish_reason`, `invalid_citations`. Gọi JSON mà lỗi thì trả `{"detail", "code"}` với HTTP: `busy` 503
(`Retry-After: 30`), `llm_timeout` 504, `llm_unavailable` 502, `search_unavailable` 503, `internal` 500. Gọi SSE thì
luôn 200, lỗi đến bằng sự kiện `error`.

`status`:

| Giá trị | Khi nào | `answer` |
|---|---|---|
| `answered` | có câu trả lời và ít nhất một trích dẫn hợp lệ | văn bản có `[n]` |
| `insufficient_evidence` | điểm rerank cao nhất < ngưỡng, LLM báo không đủ thông tin, câu trả lời không có trích dẫn hợp lệ, hoặc câu đầu của LLM nói tài liệu không nêu điều được hỏi (từ chối mềm) | câu từ chối cố định + gợi ý hỏi lại; từ chối mềm thì giữ văn bản của LLM (tài liệu có gì, thiếu gì) và `citations`; `sources` vẫn trả để người dùng tự xem |
| `clarify` | bước phân tích thấy câu hỏi mơ hồ (chỉ khi bật phân tích) | câu hỏi lại người dùng |
| `chitchat` | chào hỏi, cảm ơn (luật đơn giản, không gọi LLM) | câu trả lời cố định |

`page` trong `citations` đếm **từ 0** như payload Qdrant; UI cộng 1 khi gọi ảnh trang.

`POST /v1/retrieve`: `{"query", "limit" (1–50), "mode" (hybrid|dense|sparse), "rerank" (bool), "document_ids"}` →
`{"results": [Source…], "took_ms": …}`. Không gọi LLM; dùng cho debug và đánh giá.

`GET /health/live`, `/health/ready` (ready khi Qdrant trả lời và embedder đã nạp; LLM không sẵn sàng chỉ báo
trong `details`, vì `/v1/retrieve` vẫn chạy được). `GET /metrics`: số đo Prometheus ([OPERATIONS.md](OPERATIONS.md#số-đo)).

### 5.3 Service 3: chat (:8783)

| Method | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/` | UI (HTML/JS tĩnh ở `chat_service/static/`, không build step, như web demo) |
| `GET` | `/api/status` | `{"qa": {ok…}, "backend": {ok…}}` theo `/health/ready` của hai service, cho thanh trên của UI |
| `POST` / `GET` | `/api/conversations` | Tạo / liệt kê phiên (kho chung nên phiên không gắn người dùng; header `X-Client-ID` là id ngẫu nhiên trình duyệt tự sinh, chỉ để lọc danh sách) |
| `GET` / `DELETE` | `/api/conversations/{id}` | Xem (kèm `messages`) / xóa phiên (204; 409 khi đang trả lời) |
| `POST` | `/api/conversations/{id}/messages` | `{"content" (1–2.000 ký tự), "document_ids"?}` → SSE (dưới); 409 nếu phiên đang chờ câu trả lời trước |
| `GET`, `POST`, `DELETE` | `/api/documents*` | Proxy sang mini_backend (một origin, không CORS); upload được stream; backend không chạy → 502 |

Sự kiện SSE của `/messages`: `message` (câu hỏi đã lưu) → các sự kiện của qa nguyên văn (`stage`, `sources`, `answer`,
`done` hoặc `error`) → `saved` (tin nhắn trợ lý đã lưu). `saved` luôn có, kể cả khi lỗi: `status: "error"`,
`error` = mã của qa hoặc `qa_unavailable` (không kết nối được / qa trả HTTP lỗi / đóng luồng không có kết quả),
`content` = câu báo lỗi cho người dùng. Trình duyệt ngắt giữa chừng thì luồng qa bị đóng và tin nhắn lưu với
`error: "interrupted"`.

Tin nhắn: `{id, conversation_id, role, content, status, query, error, document_ids, citations, sources, timing,
created_at}`; `status` của trợ lý là một trong bốn `status` của qa hoặc `error`. Lịch sử gửi sang qa: tối đa
`CHAT_HISTORY_TURNS` lượt (6) gần nhất, tổng ≤ 4.500 ký tự, bỏ lượt mà trợ lý lỗi hoặc từ chối.

### 5.4 Qdrant: hợp đồng giữa Service 1 và qa

Collection `ocr_chunks`, schema như [RETRIEVAL.md](RETRIEVAL.md#collection-ocr_chunks). qa chỉ đọc. qa kiểm tra
`embed_model` của point trùng với model nó dùng để embed câu hỏi (`BAAI/bge-m3@5617a9f`); lệch thì
`/health/ready` báo lỗi thay vì trả kết quả sai. Đổi schema payload là thay đổi hợp đồng: tăng phiên bản trong
`service_contracts` và sửa cả hai bên trong cùng commit.

### 5.5 Sự kiện tài liệu (outbox, sẵn cho Kafka)

Bảng `outbox` trong DB của mini_backend, mỗi lần đổi trạng thái ghi một dòng trong cùng transaction:

```json
{"event_id": "uuid", "type": "document.submitted | document.processing | document.indexing | document.ready | document.failed | document.deleted",
 "document_id": "…", "job_id": "…", "status": "…", "error": null, "occurred_at": "2026-12-18T08:00:00Z", "version": 1}
```

Giai đoạn demo không ai tiêu thụ outbox (chỉ để tra cứu và kiểm thử). Khi có Kafka, một process đọc outbox và
publish theo thứ tự (topic `document-status`, key = `document_id`).

## 6. Thiết kế qa chi tiết

```text
question + history
  │
  ├─ 0. chitchat? (luật: câu ngắn khớp mẫu chào/cảm ơn)            → trả ngay, không LLM
  ├─ 1. phân tích (QA_ANALYZE=auto: chỉ khi có history)               → LLM, max_tokens 80, temperature 0
  │     ra một dòng: câu hỏi độc lập, hoặc "HỎI LẠI: …" → clarify; lỗi/timeout 20 s → dùng câu gốc
  ├─ 2. retrieve: BGE-M3 (CPU) → Qdrant hybrid RRF, 30 ứng viên, lọc document_ids
  ├─ 3. rerank: bge-reranker-v2-m3 (GPU fp16) trên 30 ứng viên → giữ tối đa 5 có điểm ≥ QA_MIN_RERANK
  │     gộp chunk liền kề cùng tài liệu (reading_order liên tiếp) thành một nguồn
  ├─ 4. điểm cao nhất < QA_EVIDENCE_THRESHOLD                         → insufficient_evidence, không gọi LLM
  ├─ 5. ghép prompt: hệ thống + nguồn [1]..[k] (≤ QA_CONTEXT_TOKENS) + 2 lượt gần nhất + câu hỏi
  ├─ 6. LLM: max_tokens 512, temperature 0, enable_thinking=false, timeout 120 s, xếp hàng (1 lời gọi một lúc)
  └─ 7. hậu kiểm bằng code: tách [n], bỏ n không tồn tại, dấu hiệu "KHÔNG ĐỦ THÔNG TIN" hoặc 0 trích dẫn hợp lệ
        → insufficient_evidence; câu đầu kiểu "tài liệu không nêu…" → insufficient_evidence giữ văn bản + citations;
        còn lại → answered + citations
```

| Tham số (biến môi trường) | Mặc định ban đầu | Cách chốt |
|---|---|---|
| `QA_LLM_URL`, `QA_LLM_MODEL` | `http://127.0.0.1:8090/v1`, `qwen3.5-4b` | |
| `QA_ANALYZE` | `auto` (`always` / `off`; chốt ở bước 8) | câu nối tiếp đủ ý 9/10 so với 8/10 khi `off`, thêm ~1.2 s ([EVALUATION.md](EVALUATION.md#hỏi-đáp)) |
| `QA_CANDIDATES` | 30 | |
| `QA_TOP_K` | 5 | |
| `QA_EVIDENCE_THRESHOLD`, `QA_MIN_RERANK` | 0.05, 0.02 (chốt ở bước 4) | 0 câu có đáp án bị từ chối nhầm, 20/20 câu ngoài phạm vi bị từ chối ([EVALUATION.md](EVALUATION.md#rerank-và-ngưỡng-dẫn-chứng-service-qa)); xem lại ở bước 8 |
| `QA_RERANK_TEXT` | `section` (chốt ở bước 4) | mục + text; `header` làm kém đi |
| `QA_CONTEXT_TOKENS` | 2.500 | đếm bằng tokenizer Qwen (`/data/llm/models/Qwen3.5-4B`, đọc được), dự phòng ước lượng ký tự/3 |
| `QA_LLM_TIMEOUT` | 120 s | |
| `QA_MAX_WAITING` | 3 | quá số người chờ LLM → `busy` (HTTP 503, `Retry-After`) |
| `QA_RERANK_DEVICE` | `cuda:0` | `cpu` khi GPU không đủ |

Prompt hệ thống (`qa_service/prompts.py`; bản chạy thật có thêm một ví dụ mẫu gồm hai nguồn và câu trả lời có `[1]`, `[2]`):

```text
Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu được cung cấp.
- Chỉ dùng thông tin trong các nguồn [1]..[k] dưới đây. Không dùng kiến thức ngoài.
- Sau mỗi câu có thông tin từ nguồn, ghi số nguồn trong ngoặc vuông, ví dụ [1] hoặc [1][3].
- Nếu các nguồn không chứa câu trả lời, chỉ trả lời đúng một dòng: KHÔNG ĐỦ THÔNG TIN
- Trả lời bằng tiếng Việt, ngắn gọn, giữ nguyên số liệu, tên riêng, mã số như trong nguồn.
- Không lấy con số hay chi tiết của một đại lượng khác thay cho đại lượng được hỏi. Nếu nguồn chỉ có thông tin liên
  quan mà không có đúng điều được hỏi, câu đầu tiên nói rõ tài liệu không nêu điều đó, rồi mới tóm tắt điều tài liệu có.
```

Luật cuối thêm ở bước 8 sau một câu bịa (lấy số %O thay cho diện tích BET). Lịch sử gửi bước viết lại câu hỏi được bỏ
`[n]`, để câu viết lại không mang số trích dẫn vào truy vấn.

Mỗi nguồn trong prompt: `[n] {filename}, trang {page+1}, {page_headers nếu có}, mục {section_path cuối}\n{text}`.
Header trang không được embed nhưng có trong payload; đưa vào prompt để LLM biết bảng số liệu thuộc công ty/kỳ nào.
Khi câu hỏi được viết lại, prompt giữ câu gốc và thêm `(Câu hỏi đầy đủ: …)`; lịch sử chỉ đưa 2 lượt gần nhất,
mỗi tin tối đa 800 ký tự. Nguồn `[n]` trong prompt trùng thứ tự `sources` trả về, nên `[n]` ↔ `sources[n-1]`.

Vì sao không có bước "LLM kiểm tra câu trả lời" như bản vẽ: mỗi lời gọi LLM thêm 10–20 s với server hiện tại.
Kiểm tra bằng code (trích dẫn tồn tại, có ít nhất một trích dẫn) và ngưỡng rerank đặt trước LLM bao được hai
nhánh "pass" và "không đủ dẫn chứng → từ chối hoặc hỏi lại". Khi có LLM nhanh hơn, thêm bước kiểm tra bằng LLM
sau `QA_VERIFY=llm` mà không đổi hợp đồng.

## 7. Bố cục repo sau khi triển khai

```text
src/
├── mineru/, mineru_vietocr_engine/, ocr_chunking/, ocr_index/, web_demo/   Service 1 (giữ nguyên; web_demo là công cụ kiểm tra OCR)
├── service_contracts/   models.py (Pydantic: Document, Source, Citation, AnswerRequest/Result, Event), version, cổng
├── service_common/      request id, log, đọc biến môi trường, health, chạy uvicorn (dùng chung cho 3 service mới)
├── mini_backend/        app.py, settings.py, db.py, storage.py, ocr_client.py, poller.py, events.py
├── qa_service/          app.py, settings.py, retrieval.py, rerank.py, analyze.py, prompts.py, llm.py, citations.py, pipeline.py
└── chat_service/        app.py, settings.py, db.py, history.py, qa_client.py, backend_proxy.py, static/{index.html,app.js,style.css}
bin/    backend.sh, qa.sh, chat.sh, fetch-reranker-model.sh, up.sh (chạy cả bộ để phát triển)
config/ backend.env.example, qa.env.example, chat.env.example, ocr-rag-2-chat-{backend,qa,chat}.service
var/    files/, backend/, chat/  (ngoài git, như engine-data/ và qdrant/)
tests/  test_contracts.py, test_backend.py, test_qa_*.py, test_chat.py, test_e2e_fake.py
```

Một `.venv` dùng chung (qa cần torch/transformers cho embed và rerank, đã có sẵn). mini_backend và chat **không
được import torch** (kiểm bằng test như API của Service 1). `httpx` (client HTTP async) là dependency, đã ghim
0.28.1 trong `config/constraints.txt`. Các service mới chạy bằng `python -m <package>.serve` (bin/*.sh) nên thêm
package mới không cần cài lại `.venv` (src/ đã nằm trong đường dẫn import qua bản cài editable).

## 8. Kế hoạch triển khai

Mỗi bước kết thúc bằng: test mới chạy qua cùng toàn bộ test cũ (`.venv/bin/python -m pytest`), tài liệu cập nhật,
một commit. Thứ tự đặt qa trước mini_backend và chat vì qa thử được ngay trên dữ liệu đã index và là phần nhiều
rủi ro nhất (chất lượng, độ trễ).

| Bước | Nội dung | Phụ thuộc | Độ lớn |
|---|---|---|---|
| 0 | Commit embedding/Qdrant | | xong (`457f907`) |
| 1 | Tài liệu này | 0 | xong |
| 2 | Nền chung: contracts, bố cục, script, cổng | 1 | xong |
| 3 | Service 1: xóa tài liệu, tắt tìm kiếm trong API, xem lại chunk ngắn | 2 | xong |
| 4 | qa phần truy hồi: retrieve + rerank + hiệu chỉnh ngưỡng | 2 | xong |
| 5 | qa phần trả lời: LLM, prompt, trích dẫn, SSE, hàng đợi | 4 | xong |
| 6 | mini_backend | 2, 3 | xong |
| 7 | chat service + UI | 5, 6 | xong |
| 8 | Đánh giá câu trả lời và smoke test đầu-cuối | 7 | xong |
| 9 | Vận hành: systemd, log, tài liệu | 8 | xong (chưa cài lên máy) |

### Bước 2: nền chung (xong 18/12/2026)

Đã làm:
1. Cổng: Service 1 mặc định 8780 (trước là 8765, đang bị một `python3 -m http.server` khác chiếm); backend 8781,
   qa 8782, chat 8783. Đã sửa `serve.py`, unit systemd, tài liệu, công cụ trong `tools/`, `examples/`, `experiments/`.
2. `src/service_contracts/`: `Document`, `DocumentStatus`, `DocumentEvent`, `Source`, `Citation`, `ChatMessage`,
   `AnswerRequest`/`AnswerOptions`, `AnswerResult`/`AnswerStatus`, `RetrieveRequest`/`RetrieveResult`, sự kiện SSE
   (`StageEvent`, `SourcesEvent`, `ErrorEvent`); `CONTRACT_VERSION = 1`, `EMBED_MODEL` (test so với
   `ocr_index.EMBED_MODEL`, không import để mini_backend/chat khỏi kéo theo qdrant-client), `DEFAULT_PORTS`.
3. `src/service_common/`: middleware ASGI `X-Request-ID` (giữ id suốt request, kể cả response stream SSE;
   `forward_headers()` cho lời gọi sang service khác), log một dòng có tên service + request id, đọc biến môi
   trường có kiểm tra, `/health/live` + `/health/ready` theo danh sách check bắt buộc, chạy uvicorn một worker.
4. Khung `mini_backend`, `qa_service`, `chat_service`: `settings.py` (mọi biến ở mục 5–6), `app.py` (health),
   `serve.py`. Ready: backend cần thư mục ghi được + Service 1 sống; qa cần Qdrant (LLM chỉ báo, vì
   `/v1/retrieve` không cần LLM); chat cần thư mục ghi được + backend + qa sống.
5. `bin/backend.sh`, `bin/qa.sh`, `bin/chat.sh` (đọc `config/<tên>.env` nếu có); `bin/up.sh start|stop|status`
   chạy nền Qdrant → ocr (kèm `--server-files var/files`) → qa → backend → chat, log `var/logs/`, pid `var/run/`;
   bỏ qua thành phần đã trả lời health, `stop` chỉ dừng tiến trình do nó chạy.
6. `config/{backend,qa,chat}.env.example`; `.gitignore` bỏ qua `config/*.env`.
7. `pyproject.toml`: thêm các package mới và dependency `httpx`.

Test: `tests/test_contracts.py` (ví dụ JSON của mục 5 parse được, giới hạn đầu vào, trạng thái và cổng có trong
tài liệu này), `tests/test_services_skeleton.py` (health, request id được giữ và chuyển tiếp, cấu hình từ môi
trường, backend/chat/qa khung không import torch).

### Bước 3: thay đổi ở Service 1 (xong 18/12/2026)

Đã làm:
1. `DELETE /v1/documents/{document_id}` ([API.md](API.md#xóa-tài-liệu-khỏi-chỉ-mục)): xóa chunk trong Qdrant, các
   job `completed` của tài liệu chuyển `index_state=deleted` (index lại được). 409 khi còn job đang OCR **hoặc đang
   chờ/đang index** (index chạy sau lúc xóa sẽ ghi chunk trở lại, nên chặn cả `pending` chứ không chỉ `indexing`);
   404 khi không có job lẫn chunk; 503 khi Qdrant không trả lời (khi đó không đánh dấu gì). Thứ tự: kiểm tra → xóa
   trong Qdrant → đánh dấu job, và bước đánh dấu bỏ qua job vừa được yêu cầu index lại trong lúc xóa.
2. `OCR_ENGINE_SEARCH=on|off` (cờ `--search`): `off` thì API không nạp BGE-M3 trên CPU, `/v1/search` trả 404, ô tìm
   của web demo ẩn. `/api/health` tách `index` (worker có tự index không) khỏi `search` (API có phục vụ tìm kiếm
   không). Mặc định vẫn `on`; `bin/up.sh` chuyển sang `off` ở bước 4 khi qa có `/v1/retrieve`.
3. Chunk ngắn, đo trên 11 tài liệu mẫu (`data/runs/eval-index`): 29/128 chunk dưới 40 token, nhưng 20 cái thuộc một
   trang tập đánh vần (`vi_textbook_42`, chữ rời "MÙA", "NÓNG"; gộp cũng không thành câu). Bỏ trang đó: 9/106 (8,5%),
   đều là nội dung đứng riêng (dòng DOI, một câu hỏi của đề thi, một ý của slide). **Giữ nguyên quy tắc chunk**;
   qa gộp chunk liền kề khi dựng prompt.
4. Header trang: 7/11 tài liệu có header mang thông tin mà chunk không lặp lại (tên tạp chí và số tập, tên công ty +
   kỳ báo cáo + tên bảng của báo cáo tài chính, tên sách). Đã thêm `page_headers` vào payload Qdrant (và
   `Source.page_headers` trong hợp đồng) để qa đưa vào prompt; **chưa embed** header. Chunk đã index trước đó không
   có trường này cho tới khi index lại. Có embed hay không: đo ở bước 4 (mục 7 dưới đây).

Test: xóa (point biến mất, tài liệu khác giữ nguyên, xóa lại không lỗi, 409 khi đang chờ index, 404, chunk không
có job, index lại sau khi xóa, Qdrant lỗi → 503 và không đánh dấu), `search=off` và đọc từ môi trường,
`page_headers` có trong payload nhưng không nằm trong văn bản được embed.

### Bước 4: qa phần truy hồi (xong 18/12/2026)

Đã làm:
1. `qa_service/retrieval.py`: `Retriever` dùng lại `ocr_index.search()` (BGE-M3 trên CPU, 4 luồng), lấy 30 ứng viên
   hybrid, rerank, gộp chunk liền kề (cùng tài liệu, cùng trang, `reading_order` liên tiếp; khác trang thì không gộp
   để ô tô sáng trên ảnh trang vẫn đúng). `check_collection()` so `embed_model` của point mẫu với `EMBED_MODEL`;
   collection chưa có = kho rỗng, vẫn ready.
2. `bin/fetch-reranker-model.sh`: `BAAI/bge-reranker-v2-m3` commit `953dc6f` (Apache-2.0), SHA-256 từng file;
   `bin/install.sh` gọi nó; giấy phép trong `THIRD_PARTY_NOTICES.md`.
3. `qa_service/rerank.py`: cross-encoder, sigmoid của logit, batch 16, tối đa 512 token mỗi cặp, fp16 trên GPU
   (~1.5 GB VRAM), warm-up lúc nạp. Văn bản đưa cho reranker chọn bằng `QA_RERANK_TEXT`.
4. `POST /v1/retrieve` (hợp đồng `RetrieveRequest`/`RetrieveResult`, thêm `timing_ms` và `top_rerank`); model nạp nền
   lúc khởi động; một truy vấn một lúc. `/v1/retrieve` **không** lọc theo `QA_MIN_RERANK` (để debug, đánh giá);
   lọc ở `/v1/answer`.
5. Bộ đánh giá 65 câu (+5 câu header, +20 câu ngoài phạm vi); `tools/eval/eval_retrieval.py --target qa` in phân
   bố điểm rerank và bảng ngưỡng; `tools/eval/index_eval_set.py` index lại bộ tài liệu đánh giá (có tùy chọn thí
   nghiệm `--embed-headers`).
6. Kết quả ([EVALUATION.md](EVALUATION.md#rerank-và-ngưỡng-dẫn-chứng-service-qa)): hit@1 0.800 → **0.978**, hit@5 giữ
   1.000; `QA_EVIDENCE_THRESHOLD=0.05` (câu có đáp án thấp nhất 0.097, câu ngoài phạm vi cao nhất 0.044),
   `QA_MIN_RERANK=0.02`, `QA_RERANK_TEXT=section`.
7. Header trang: phương án (a) đủ (5/5 câu header trong top 5, 5/5 ở hạng 1 sau rerank); (b) đưa header vào văn
   bản rerank làm kém đi; không cần (c) embed header. Header chỉ đưa vào prompt ở bước 5.
8. `bin/up.sh` chạy Service 1 với `--search off`.

Test (`tests/test_qa_retrieval.py`): văn bản rerank theo từng kiểu, gộp chunk liền kề, rerank đổi thứ tự và lọc,
không rerank, lọc `document_ids`, kiểm collection (rỗng, đúng, sai model), `/v1/retrieve` và health, thiếu model → 503.

Còn lại cho bước 8: ngưỡng có khoảng cách hẹp và được chọn trên câu hỏi soạn sau khi đọc tài liệu; xem lại bằng câu
hỏi thật.

### Bước 5: qa phần trả lời (xong 18/12/2026)

Đã làm:
1. `qa_service/llm.py`: `LLMClient.chat()` tới API kiểu OpenAI, luôn gửi `enable_thinking: false`, trả `text`,
   `usage`, `finish_reason`, thời gian; lỗi tách thành `llm_timeout` / `llm_unavailable`. `LLMGate`: một lời gọi
   một lúc, đếm người chờ, quá `QA_MAX_WAITING` → `busy`; client ngắt khi đang chờ thì trả lại chỗ. Lời gọi đang chạy
   không hủy được (server `:8090` không hỗ trợ).
2. `analyze.py`: luật xã giao (chào, cảm ơn, tạm biệt) trả câu cố định; viết lại câu hỏi khi có lịch sử
   (`QA_ANALYZE=auto`), max 80 token, timeout 20 s; LLM trả `HỎI LẠI: …` → `clarify`; lỗi, rỗng hoặc dài bất thường
   → dùng câu gốc.
3. `prompts.py`: prompt hệ thống + ví dụ mẫu một-lần; nhãn nguồn `[n] file, trang, header trang, mục`; cắt theo
   `QA_CONTEXT_TOKENS` bằng tokenizer Qwen (`QA_LLM_TOKENIZER`, không có thì ước lượng ký tự/3).
4. `citations.py`: tách `[1]`, `[1][3]`, `[1, 3]`, `[1-3]`; số không tồn tại bị bỏ khỏi câu trả lời và báo ở
   `debug.invalid_citations`; "KHÔNG ĐỦ THÔNG TIN" hoặc 0 trích dẫn hợp lệ → `insufficient_evidence`.
5. `pipeline.py` + `app.py`: `/v1/answer` SSE và JSON theo mục 5.2; lỗi bất ngờ giữa luồng SSE thành sự kiện
   `error: internal`.
6. Sửa `bin/serve.sh`, `bin/engine.sh` chạy `python -m …` thay cho console script trong `.venv/bin` (shebang trỏ
   đường dẫn cũ `/home/minhdn/ai/…`, hỏng sau khi chuyển thư mục dự án).

Test (`tests/test_qa_answer.py`, LLM giả bằng `MockTransport`): đủ 4 `status`, trích dẫn sai số, từ chối trước và
sau LLM (không gọi LLM khi dưới ngưỡng hay xã giao), viết lại / hỏi lại / viết lại lỗi, LLM timeout và mất kết nối,
hàng đợi (`busy`, vị trí, trả chỗ), thứ tự sự kiện SSE và lỗi giữa luồng.

Chạy thật (10 câu, Qwen3.5-4B `:8090`, collection `eval_chunks`;
[EVALUATION.md](EVALUATION.md#trả-lời-bằng-llm-service-qa)): 9/9 câu có đáp án trả lời đúng, mỗi câu có trích dẫn
hợp lệ trỏ đúng trang; câu ngoài phạm vi bị từ chối trước LLM (0.3 s); 2 câu nối tiếp được viết lại đúng. Tổng thời
gian trung vị 3.6 s (LLM 2.6 s, truy hồi + rerank 0.3 s, viết lại câu hỏi +1.1 s); khi Service 1 đang OCR (GPU
86–96%) gần như không đổi. Chưa thấy LLM bỏ trích dẫn hay trích sai số, nên giữ định dạng văn bản `[n]`, chưa cần
JSON.

Còn lại cho bước 8: một câu liệt kê thiếu vế cuối (ngũ hành tương sinh, nguồn là bảng) — đánh giá độ đầy đủ trên
bộ câu lớn hơn; đo khi bot nhắc việc cũng đang dùng `:8090` (hàng đợi `queued`).

### Bước 6: mini_backend (xong 18/12/2026)

Đã làm:
1. `mini_backend/db.py`: SQLite WAL, bảng `documents` (thêm `attempts`, `generation`, `next_attempt_at`,
   `deleted_at`) và `outbox`; unique index `sha256` trên tài liệu chưa xóa; `PRAGMA user_version=1`. Mọi chuyển trạng
   thái có điều kiện trạng thái hiện tại; đổi `status` ghi outbox trong cùng transaction.
2. `storage.py`: ghi vào `tmp/*.part` (0600, `O_EXCL`), fsync, đổi tên atomic thành `{document_id}{suffix}`; file dở
   bị xóa lúc khởi động.
3. `upload.py`: đọc multipart theo luồng bằng `python-multipart` (không qua file tạm của Starlette), chặn kích thước
   khi đang nhận; tên file: bỏ đường dẫn và ký tự điều khiển, NFC, ≤ 240 ký tự, nhận cả `filename*=UTF-8''…`.
4. `ocr_client.py`, `poller.py`: theo 4.1; khóa theo tài liệu dùng chung giữa poller và request xóa (tài liệu
   `uploaded` không bị gửi sang Service 1 trong lúc đang xóa). Upload đánh thức poller nên job được gửi ngay.
5. `app.py`: các endpoint ở 5.1, thêm `/api/events`.
6. Service 1: route công khai `POST /v1/ocr/jobs/from-server` với tham số `filename` (tên hiển thị; trước đó tên trên
   đĩa, tức `{document_id}.pdf`, sẽ đi vào payload Qdrant và trích dẫn); `index_info.pages` (số trang, đếm theo
   `content_list_v2.json` nên tính cả trang trắng).

Khác kế hoạch: gửi lại tối đa 8 lần, giãn cách tối đa 60 s (≈ 3 phút) thay vì 5 lần (≈ 1 phút), vì Service 1 cần
~1 phút warm-up sau khi khởi động; khóa idempotency có thêm `-g{generation}` để upload lại tài liệu lỗi thì xử lý lại.

Test (`tests/test_backend.py`, Service 1 giả): upload → processing → indexing → ready và outbox; trùng sha256;
Service 1 chưa ready rồi ready, và bỏ cuộc sau số lần tối đa; job failed, index failed, upload lại để xử lý lại;
xóa (409 khi đang xử lý, gọi lại, tài liệu Service 1 chưa biết, upload lại sau khi xóa); khởi động lại giữa chừng
(job đã gửi trước khi kịp lưu được nhận lại theo khóa); kiểm tra upload (không multipart, thiếu file, đuôi, rỗng,
quá cỡ, tên có đường dẫn, `filename*`); poller nền được đánh thức.

Chạy thật (18/12/2026): `curl -F file=@"Màu hạt gạo và anthocyanin.pdf"` (11 trang, 1.6 MB) → gửi Service 1 sau
55 ms → `ready` sau 18 s với 58 point, 11 trang; payload Qdrant có `filename` gốc; ảnh trang 3 đúng; upload lại →
200 `duplicate`; xóa → 0 point, file bị xóa, outbox `submitted, processing, ready, deleted`.

### Bước 7: chat service và UI (xong 18/12/2026)

Đã làm:
1. `chat_service/db.py`: SQLite WAL, `conversations` và `messages` như kế hoạch (thêm `query`, `error`,
   `document_ids`); tiêu đề = 60 ký tự đầu câu hỏi đầu tiên.
2. `qa_client.py`: dựng lịch sử (bỏ lượt lỗi/từ chối, cắt theo độ dài), gọi `/v1/answer` SSE, đọc từng sự kiện.
   `app.py` chuyển tiếp nguyên văn, lưu tin nhắn trợ lý khi `done`/`error`/mất kết nối/trình duyệt ngắt; một câu hỏi
   một lúc mỗi phiên.
3. Proxy `/api/documents*` sang mini_backend: stream body upload và response, chỉ chuyển các header cần thiết.
4. UI một trang (`static/`), cùng bộ màu với web demo: cột trái phiên + tài liệu (kéo thả upload có thanh tiến độ,
   trạng thái, poll 3 s khi còn tài liệu đang xử lý, xóa, chọn tài liệu để giới hạn câu hỏi); giữa hội thoại với
   giai đoạn (`đang tìm`, `đang chờ tới lượt mô hình (vị trí n)`, `đang viết`) và nguồn ngay khi có `sources`;
   `[n]` thành nút; khung phải hiện ảnh trang và tô `bboxes` theo `page_width/page_height`, kèm đoạn trích (tài liệu
   đã xóa vẫn xem được đoạn trích); `insufficient_evidence`, `clarify`, lỗi có màu riêng; màn hẹp thu cột trái.
   Câu trả lời hiển thị markdown tối thiểu mà Qwen hay dùng (`**đậm**`, gạch đầu dòng), dựng bằng DOM.
5. Mọi văn bản từ người dùng, tài liệu, LLM gán bằng `textContent`/`append(string)`; không `innerHTML`.
6. `tools/smoke_chat.py`: upload → ready → hỏi → kiểm trích dẫn trỏ vào tài liệu vừa upload → ảnh trang; dọn
   dẹp sau khi chạy (trừ `--keep`).

Test (`tests/test_chat.py`, qa và backend giả): tạo/liệt kê phiên theo `X-Client-ID`, thứ tự sự kiện SSE, lưu tin
nhắn kèm trích dẫn, lịch sử của câu nối tiếp, lỗi qa (sự kiện `error`, không kết nối, HTTP 503, đóng luồng) đều
được lưu và không vào lịch sử, kiểm tra đầu vào, xóa phiên, proxy upload/ảnh/lỗi/backend tắt, trang UI.
JS được kiểm cú pháp và thử phần hiển thị `[n]` bằng `node` của VS Code server (máy không có trình duyệt).

Chạy thật (18/12/2026, cả bộ qua `bin/up.sh`): `tools/smoke_chat.py data/samples/fulldoc/ctu_6782.pdf "Giống lúa
nào có hàm lượng anthocyanin cao nhất?"` → ready sau 20 s (11 trang, 58 point) → trả lời sau 17 s với 4 trích dẫn
đúng trang (5, 9, 1, 6) → ảnh trang mở được → dọn dẹp; tổng 39 s, OK.

Chưa làm: chưa thử UI trên trình duyệt thật ở máy này (cần mở qua SSH tunnel `-L 8783:127.0.0.1:8783`). Câu trả lời
dài (~250 token) mất ~17 s vì LLM không stream; khi server LLM có stream thì chuyển `answer` thành `delta`.

### Bước 8: đánh giá và smoke test đầu-cuối (xong 18/12/2026)

Đã làm:
1. `data/eval/qa.jsonl` (ngoài git), 53 câu: 33 có đáp án, 10 nối tiếp (có history), 5 ngoài phạm vi, 5 "suýt trúng"
   (tài liệu liên quan nhưng không có chi tiết được hỏi). Mỗi câu có đoạn `evidence` đã kiểm tồn tại trong chunk và
   `keys` (regex). Khác kế hoạch: Claude soạn sau khi đọc tài liệu, không phải người chưa đọc chunk; số đo là cận trên.
2. `tools/eval/eval_qa.py`: gọi `/v1/answer` (JSON, debug), chấm tự động trả lời/từ chối, trích đúng tài liệu, đúng
   đoạn, đủ ý, độ trễ p50/p95; xuất CSV để chấm tay.
3. Sửa sau lượt đầu: luật prompt chống lấy số của đại lượng khác; nhận dạng từ chối mềm (`citations.soft_refusal`)
   → `insufficient_evidence` giữ văn bản và trích dẫn; bỏ `[n]` khỏi lịch sử và câu viết lại.
4. So `QA_ANALYZE=auto` với `off` trên 10 câu nối tiếp: giữ `auto`.
5. `bin/smoke-chat.sh` chạy `tools/smoke_chat.py` với PDF mẫu (`bin/smoke.sh` giữ nguyên: smoke OCR CLI).

Kết quả (chi tiết ở [EVALUATION.md](EVALUATION.md#hỏi-đáp)): có đáp án 31/33 đúng, 2 đúng một phần; nối tiếp 9/10;
từ chối 10/10 câu ngoài phạm vi và suýt trúng; 0 bịa; tổng p50 2.9 s, p95 6.3 s. Smoke đầu-cuối OK trong 25 s.

Lỗi còn lại: so sánh số lớn (mô hình 4B), thông tin bị tách chunk do thứ tự đọc OCR, tài liệu tự mâu thuẫn.

### Bước 9: vận hành (xong 18/12/2026, trừ cài lên máy)

Đã làm:
1. Unit systemd trong `config/`: `ocr-rag-2-chat-qdrant`, `ocr-rag-2-chat` (Service 1, nay chạy
   `python -m … --server-files /var/lib/ocr-rag-2-chat/files --search off`), `-qa`, `-backend`, `-chat` và
   `ocr-rag-2-chat.target`. Cùng `UMask=0077`, `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=strict`; dữ liệu
   bằng `StateDirectory=` dưới `/var/lib/ocr-rag-2-chat` (cùng bố cục `var/` của repo; `engine.env.example` đổi
   `OCR_ENGINE_DATA` sang `…/engine-data`). Thứ tự `After=`, `PartOf=` target.
2. Log có `X-Request-ID`: đã có từ bước 2 (`service_common`); kiểm lại trên journald, một câu hỏi có cùng id ở
   chat và qa.
3. `GET /metrics` của qa (`qa_service/metrics.py`): câu hỏi theo `status`, lỗi theo `code`, lỗi LLM, token,
   histogram thời gian câu hỏi và lời gọi LLM (`rewrite`/`answer`), hàng đợi LLM. Không nhãn nào chứa nội dung.
4. `docs/OPERATIONS.md` (cả bộ, cài, log, số đo), `docs/ARCHITECTURE.md` trỏ về tài liệu này, README.

Kiểm tra: `systemd-analyze verify` các unit; chạy thật bằng systemd của user (bản sao unit, đường dẫn trỏ về repo,
bỏ `User=`/`StateDirectory=`, không có unit Qdrant vì Qdrant của repo đang chạy): `systemctl --user start
ocr-rag-2-chat.target` → 4 service lên đúng thứ tự → `bin/smoke-chat.sh` OK 24.6 s → `/metrics` đúng →
`systemctl --user stop ocr-rag-2-chat.target` dừng cả bộ. Lúc thử, unit Qdrant chạy nhầm trên cùng thư mục dữ
liệu và bị khóa WAL chặn ngay khi nạp; dữ liệu không đổi (đã ghi cảnh báo trong OPERATIONS.md).

Chưa làm: cài lên máy (`/opt`, user `ocr`, `/etc/systemd/system`) và thử khởi động lại máy; cần root và quyết định
của chủ máy (máy dùng chung với LLM `:8090` và các service khác).

## 9. Việc để sau giai đoạn demo

- Kafka thay HTTP/poll (mục 2, bảng thay thế); MinIO; PostgreSQL/Redis; nối BE lớn.
- Xác thực giữa các service và người dùng; phân quyền theo tài liệu khi có nhiều kho (thêm `workspace_id`
  vào payload Qdrant, có index keyword, qa luôn lọc theo nó).
- LLM nhanh hơn có batching và stream (vLLM/llama.cpp bản hỗ trợ sm70, hoặc LLM của hệ thống lớn); khi đó bật
  stream từng token và bước kiểm tra bằng LLM (`QA_VERIFY=llm`).
- Ưu tiên GPU: tạm dừng nhận job OCR lớn khi đang có người chờ câu trả lời (Service 1 đã có hàng đợi riêng).
