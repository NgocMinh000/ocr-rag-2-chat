# Sử dụng

Các lệnh chạy từ thư mục gốc repo sau khi đã [cài đặt](INSTALL.md).

## CLI: OCR một file

```bash
bin/engine.sh run --input /data/a.pdf --output data/runs/a-auto --parse-method auto
bin/engine.sh run --input /data/a.pdf --output data/runs/a-ocr  --parse-method ocr --debug
bin/engine.sh run --input /data/b.docx --output data/runs/b
```

`--output` phải là thư mục chưa tồn tại. Mỗi lần gọi nạp model lại (khoảng 16 s trên V100), nên khi xử lý nhiều
tài liệu thì dùng server. Không chạy CLI cùng lúc với server trên cùng GPU.
Tắt tiền xử lý: `--auto-rotate off`, `--dewarp off`.

Kết quả: `document.md`, `content_list.json`, `content_list_v2.json` (nếu processor tạo), `images/`,
`corrected.jpg` (nếu ảnh được nắn), `manifest.json` (checksum, phiên bản, checkpoint, thời gian, kết quả
xoay/nắn). `--debug` thêm `debug/middle.json` (có kích thước trang, cần cho bbox pixel khi chunk) và
`debug/model.json`. TXT đi thẳng (chuẩn hóa NFC), không có content list v2.

## Chunk kết quả OCR

```bash
.venv/bin/python -m ocr_chunking data/runs/a-ocr --out data/runs/a-chunks [--tokenizer tokenizer.json]
```

Mỗi tài liệu cho `document.normalized.md`, `units.jsonl` (một chunk mỗi dòng) và `report.json`.
Quy tắc và schema: [CHUNKING.md](CHUNKING.md).

## Server: API + web

```bash
bin/qdrant.sh &                                    # vector store (127.0.0.1:6333, dữ liệu ở var/qdrant)
bin/serve.sh --host 127.0.0.1 --port 8780 [--server-files /thư/mục/tài/liệu]
curl --fail http://127.0.0.1:8780/health/ready     # 503 khi đang warm-up, 200 khi sẵn sàng (~1 phút)
```

Dữ liệu chạy mặc định ở `var/engine-data` (đổi bằng `OCR_ENGINE_DATA`). Dừng bằng Ctrl+C trong terminal
của server. Web: [WEB_DEMO.md](WEB_DEMO.md). Qdrant chưa chạy thì OCR vẫn chạy bình thường, chỉ bước index
báo lỗi trong job (`index_state=failed`); chạy Qdrant rồi gọi index lại.

## Gọi API

Không có token. `Idempotency-Key` là khóa chống gửi trùng, bắt buộc, **không phải xác thực**. Body là file
nhị phân, không multipart:

```bash
curl --fail -X POST \
  -H 'Idempotency-Key: document-123-revision-1' \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @/data/a.pdf \
  'http://127.0.0.1:8780/v1/ocr/jobs?filename=a.pdf&document_id=123&parse_method=auto'
curl --fail http://127.0.0.1:8780/v1/ocr/jobs/JOB_ID            # trạng thái
curl --fail http://127.0.0.1:8780/v1/ocr/jobs/JOB_ID/result     # kết quả (?include_content=false)
curl --fail http://127.0.0.1:8780/api/jobs/JOB_ID/chunks        # chunk (endpoint của web, ngoài OpenAPI)
curl --fail -X POST http://127.0.0.1:8780/v1/search -H 'Content-Type: application/json' \
  -d '{"query": "giống lúa nào có hàm lượng polyphenol cao nhất", "limit": 5}'   # tìm chunk
```

Job xong được tự index vào Qdrant (`index_state`: `pending → indexing → indexed`); thêm `&index=false` khi
gửi để bỏ qua, `POST /v1/ocr/jobs/JOB_ID/index` để index lại. Chi tiết: [RETRIEVAL.md](RETRIEVAL.md).

Trạng thái: `queued → processing → storing → completed`, hoặc `failed`, `canceled`. Cùng key + cùng file và
tuỳ chọn trả lại job cũ; khác payload trả 409. Mất phản hồi upload thì gửi lại đúng key đó.
Chỉ hủy được job `queued`. Đầy đủ: [API.md](API.md), client mẫu: [examples/client.py](../examples/client.py).

## Index và tìm kiếm bằng CLI

```bash
.venv/bin/python -m ocr_index index data/runs/a-ocr --document-id a      # GPU; ghi vào Qdrant
.venv/bin/python -m ocr_index search "câu hỏi" --limit 5 [--mode hybrid|dense|sparse]   # CPU
.venv/bin/python -m ocr_index stats
```

Không index bằng CLI trên GPU khi server đang chạy.

## Định dạng và giới hạn

| Input | Xử lý |
|---|---|
| PDF | `auto` (lấy text layer nếu có, còn lại OCR) hoặc ép `ocr` |
| PNG, JPEG, JP2, WebP, GIF, BMP, TIFF | OCR; từ chối ảnh nhiều frame |
| DOCX, PPTX, XLSX | Đọc native, không OCR ảnh nhúng, không có bbox |
| TXT (UTF-8) | Chuẩn hóa xuống dòng và NFC |
| DOC, PPT, XLS, RTF, ODT… | Không hỗ trợ |

File tối đa 250 MiB, PDF 200 trang, ảnh 80 megapixel; Office ZIP tối đa 10.000 entry, giải nén 1 GiB.
32 job chờ, 60 phút mỗi job. `auto` đọc đúng không chứng minh VietOCR đọc đúng: thử thêm `ocr`.

## Lỗi thường gặp

| Hiện tượng | Xử lý |
|---|---|
| `/health/ready` 503 lâu | Đang warm-up hoặc worker lỗi: xem `var/engine-data/worker.log` |
| HTTP 400/403 khi gọi từ máy khác | Chính sách Host/Origin: dùng SSH tunnel hoặc cấu hình theo [OPERATIONS.md](OPERATIONS.md) |
| HTTP 409 | Idempotency-Key đã gắn với payload khác |
| Lệnh trong `.venv/bin` báo không tìm thấy interpreter | Thư mục đã đổi chỗ: xem "Chuyển thư mục" trong [INSTALL.md](INSTALL.md) |
| Checkpoint/model sai SHA-256 | Chép lại model, không bỏ qua kiểm tra |
| Torch không thấy CUDA | Kiểm tra driver, GPU được cấp, chạy `bin/engine.sh doctor` trên đúng máy |
| Chữ đầu trang bị xám, thiếu trong Markdown | Là header bị loại; xem [KNOWN_ISSUES.md](KNOWN_ISSUES.md) mục 1 |
| DOCX không có khung/crop | Đúng thiết kế (đọc native) |
| Chunk có `tokenCounter` = `estimate(...)` | Không tìm thấy tokenizer BGE-M3; xem [INSTALL.md](INSTALL.md) |
| `index_state=failed`, "Connection refused" | Qdrant chưa chạy: `bin/qdrant.sh`, rồi `POST /v1/ocr/jobs/{id}/index` |
| `/v1/search` trả 503 | Thiếu `models/bge-m3` hoặc Qdrant không chạy; xem `search.error` trong `/api/health` |
