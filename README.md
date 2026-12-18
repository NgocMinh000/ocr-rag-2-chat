# ocr-rag-2-chat

Hỏi đáp trên tài liệu tiếng Việt (PDF, ảnh, Office) trên một máy GPU: người dùng upload tài liệu, hệ thống
OCR thành văn bản có cấu trúc, chia chunk, lưu vector vào Qdrant, rồi trả lời câu hỏi bằng LLM kèm trích dẫn
trỏ tới trang gốc. Bản demo: một kho chung, không đăng nhập, không Kafka ([docs/SERVICES.md](docs/SERVICES.md)).

```text
chat (UI, :8783) ──upload──► mini_backend (:8781) ──► Service 1 ocr (:8780): OCR → chunk → BGE-M3 ──► Qdrant
     └──câu hỏi──► qa (:8782): viết lại câu hỏi → hybrid + rerank ◄────────────────────────────────┘
                              → LLM Qwen3.5-4B (:8090, ngoài repo) → kiểm trích dẫn [n]
```

| Bước | Trạng thái |
|---|---|
| OCR: tự xoay trang, nắn phẳng ảnh cong, layout, bảng, công thức, VietOCR | Chạy được (CLI, API, web) |
| Chuẩn hóa văn bản và chunk theo token BGE-M3 | Chạy được (CLI, endpoint của web, tab Chunk) |
| Embedding BGE-M3 (dense + sparse), lưu Qdrant, tìm kiếm hybrid | Chạy được (tự index sau OCR, `POST /v1/search`, ô tìm trên web) |
| Service qa: truy hồi + rerank (`bge-reranker-v2-m3`), ngưỡng dẫn chứng | Chạy được (`POST /v1/retrieve`, cổng 8782) |
| Service qa: hỏi đáp bằng LLM (Qwen3.5-4B), trích dẫn `[n]`, SSE | Chạy được (`POST /v1/answer`, cổng 8782) |
| Backend tạm (mini_backend): upload, registry tài liệu, gửi OCR + index, xóa, outbox | Chạy được (`/api/documents`, cổng 8781) |
| Chat (Service 3): giao diện hỏi đáp, phiên, upload tài liệu, xem trang trích dẫn | Chạy được (`http://127.0.0.1:8783/`) |
| Đánh giá hỏi đáp, smoke đầu-cuối | 31/33 đúng, 0 bịa trên bộ 53 câu ([docs/EVALUATION.md](docs/EVALUATION.md#hỏi-đáp)); `bin/smoke-chat.sh` |
| Vận hành: unit systemd cả bộ, log có request id, `/metrics` của qa | Mẫu trong `config/`, đã chạy thử bằng systemd của user; chưa cài lên máy ([docs/OPERATIONS.md](docs/OPERATIONS.md)) |

## Cấu trúc thư mục

```text
ocr-rag-2-chat/
├── src/
│   ├── mineru/                  MinerU 3.4.0 đã sửa để nhận dạng dòng chữ bằng VietOCR
│   ├── mineru_vietocr_engine/   Service OCR: CLI, API (FastAPI), GPU worker, hàng đợi SQLite, xoay/nắn trang
│   ├── ocr_chunking/            Chuẩn hóa output OCR và chia chunk để embedding
│   ├── ocr_index/               Embedding BGE-M3 (dense + sparse), ghi/tìm trong Qdrant
│   ├── web_demo/                Web kiểm tra (static) + render preview; server phục vụ tại /
│   ├── qa_service/              Service 2: phân tích câu hỏi, truy hồi + rerank, LLM, kiểm trích dẫn
│   ├── chat_service/            Service 3: UI hỏi đáp, phiên hội thoại
│   ├── mini_backend/            Backend tạm: upload, registry tài liệu, gửi OCR
│   └── service_contracts/, service_common/   Hợp đồng API dùng chung, request id, log, health
├── bin/          Lệnh vận hành: install, up (cả bộ), serve/qa/backend/chat, qdrant, engine (CLI), smoke, tải model
├── config/       Mẫu env, unit systemd, ràng buộc phiên bản, SHA-256 model, mẫu fine-tune
├── docs/         Tài liệu (xem bảng bên dưới)
├── examples/     Ảnh kiểm thử, kết quả chuẩn, Python client
├── tests/        Unit test (pytest)
├── tools/        Công cụ phát triển: đánh giá OCR/chunk, đo thời gian, smoke, xuất OpenAPI
├── experiments/  Mã thử nghiệm (src/ không dùng tới)
│
├── .venv/        (không có trong git) môi trường Python, tạo bằng bin/install.sh
├── models/       (không có trong git) model MinerU, VietOCR, xoay trang, nắn phẳng, BGE-M3
├── var/          (không có trong git) dữ liệu chạy: engine-data/, qdrant/, files/, backend/, chat/, logs/
└── data/         (không có trong git) dữ liệu thử nghiệm: mẫu, ground truth, kết quả đo
```

## Bắt đầu nhanh

```bash
bin/install.sh                                   # một lần; xem docs/INSTALL.md (cần models/, bin/fetch-reranker-model.sh)
bin/up.sh start                                  # chạy nền cả bộ: Qdrant, ocr, qa, backend, chat; log ở var/logs/
bin/up.sh status                                 # rồi mở http://127.0.0.1:8783/ ; bin/up.sh stop để dừng
bin/smoke-chat.sh                                # upload PDF mẫu → hỏi → kiểm trích dẫn → dọn dẹp
bin/qdrant.sh & bin/serve.sh --host 127.0.0.1 --port 8780   # hoặc chỉ OCR: Qdrant + API + web, chờ /health/ready
bin/engine.sh run --input FILE.pdf --output data/runs/demo/FILE --parse-method ocr   # hoặc CLI một file
.venv/bin/python -m ocr_chunking data/runs/demo/FILE --out data/runs/demo/chunks     # chunk kết quả CLI
.venv/bin/python -m pytest                       # unit test
```

Hỏi đáp qua qa (cần LLM kiểu OpenAI ở `QA_LLM_URL`, mặc định `:8090`; mẫu cấu hình `config/qa.env.example`):

```bash
curl -s 127.0.0.1:8782/v1/answer -H 'Content-Type: application/json' \
  -d '{"question": "Anthocyanin có lợi gì cho sức khỏe?"}'                  # JSON; thêm -H 'Accept: text/event-stream' để stream
```

Giao diện hỏi đáp (sau `bin/up.sh start`) tại `http://127.0.0.1:8783/`; web demo OCR của Service 1 tại `http://127.0.0.1:8780/`.
Kiểm tra cả luồng: `bin/smoke-chat.sh [FILE.pdf "Câu hỏi về FILE?"]`; đánh giá hỏi đáp: `tools/eval/eval_qa.py` ([docs/EVALUATION.md](docs/EVALUATION.md#hỏi-đáp)). Từ máy khác dùng SSH tunnel:
`ssh -N -L 8783:127.0.0.1:8783 -L 8780:127.0.0.1:8780 USER@MÁY_CHẠY`. Không mở service ra Internet: API không có xác thực.
Không chạy CLI OCR cùng lúc với server trên cùng GPU. Chạy thường trực bằng systemd: [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | Yêu cầu máy, cài đặt, model, chuyển thư mục, phát triển |
| [docs/USAGE.md](docs/USAGE.md) | CLI, web, gọi API, định dạng và giới hạn, lỗi thường gặp |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Kiến trúc service và bản đồ mã nguồn |
| [docs/CHUNKING.md](docs/CHUNKING.md) | Quy tắc chuẩn hóa, chia chunk, schema unit |
| [docs/RETRIEVAL.md](docs/RETRIEVAL.md) | Embedding BGE-M3, Qdrant, index tự động, tìm kiếm hybrid |
| [docs/SERVICES.md](docs/SERVICES.md) | Kiến trúc 3 service (ocr, qa, chat) + backend tạm, hợp đồng API, kế hoạch triển khai |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Cách đo chất lượng/tốc độ và kết quả hiện tại |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | systemd cả bộ, log, `/metrics`, biến môi trường, mạng, phục hồi |
| [docs/API.md](docs/API.md), [docs/openapi.json](docs/openapi.json) | Hợp đồng HTTP API |
| [docs/WEB_DEMO.md](docs/WEB_DEMO.md) | Web kiểm tra: đối chiếu hai cột, tab Chunk |
| [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | Giới hạn và lỗi đã biết |
| [docs/design/](docs/design/) | Thiết kế và số liệu: tích hợp VietOCR, tự xoay, nắn phẳng |
| [docs/VALIDATION.md](docs/VALIDATION.md), [docs/FINETUNING.md](docs/FINETUNING.md) | Kiểm chứng lịch sử, quyết định không fine-tune |
| [CHANGELOG.md](CHANGELOG.md) | Lịch sử thay đổi |

## Phiên bản và giấy phép

Server 1.0.0, MinerU 3.4.0 (đã sửa), VietOCR 0.3.13 (`vgg_transformer`, không fine-tune),
Torch 2.11.0+cu126, Python 3.12, Ubuntu 24.04 x86_64, NVIDIA GPU (đang chạy trên Tesla V100 32 GB).
Package Python vẫn mang tên `mineru` để manifest kết quả báo đúng phiên bản MinerU.

Repo này được gom từ `mineru-vietocr-engine` và các lab `mineru-vietocr-*` ngày 15/12/2026; lịch sử git
của engine được giữ nguyên. Giấy phép: [LICENSE.md](LICENSE.md) (MinerU) và
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); kiểm tra điều kiện phân phối model khi chia sẻ tiếp.
