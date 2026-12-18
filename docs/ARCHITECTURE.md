# Kiến trúc

Hệ thống gồm Service 1 (OCR + index, tài liệu này), Service 2 qa (truy hồi, rerank, trả lời bằng LLM), Service 3
chat và mini_backend tạm thay backend lớn. Kiến trúc cả bộ, hợp đồng API giữa các service và kế hoạch:
[SERVICES.md](SERVICES.md); vận hành: [OPERATIONS.md](OPERATIONS.md).

## Phạm vi (Service 1)

Một service chạy trên một máy GPU, nhận tài liệu và trả văn bản OCR có cấu trúc, chia chunk, embedding
bằng BGE-M3 và lưu vào Qdrant. Tìm kiếm cho chat do qa đảm nhận (chạy Service 1 với `--search off`).

- Nhận nguyên tài liệu, gọi `do_parse` của MinerU một lần; MinerU tự chia window/batch, giữ thứ tự trang,
  xử lý bảng, công thức. Không có hàng đợi theo trang bên ngoài.
- `backend=pipeline`, `lang=vi`; VietOCR chỉ thay bước nhận dạng dòng chữ, giữ nguyên layout và detector.
- Không token/đăng nhập; chỉ chạy localhost hoặc mạng nội bộ kiểm soát được.
- SQLite và đĩa local chỉ để quản lý hàng đợi, phục hồi và kết quả tạm; vòng đời lưu trữ thuộc về bên gọi.
- Không PostgreSQL/Redis/RabbitMQ/MinIO; không tải URL do bên gọi gửi; không đổi DOCX sang PDF.
- Vector store là Qdrant chạy bằng file nhị phân của user thường, chỉ nghe 127.0.0.1 (không Docker).

## Luồng xử lý

```text
Bên gọi / Web
    ↓ file + Idempotency-Key
API process (FastAPI, server.py; không import Torch)
    ↓ hàng đợi FIFO bền vững (SQLite WAL, store.py) + file job trên var/engine-data
GPU worker thường trực (worker.py; một tiến trình, giữ model giữa các job, warm-up 5/5 dòng)
    ↓ runtime.py: tự xoay trang (orientation.py, CPU) → nắn phẳng ảnh cong (dewarp.py, CPU)
    ↓ do_parse(tài liệu, pipeline, vi, bảng/công thức)
MinerU: layout → detector → crop dòng → VietOCR → formatter
    ↓ ghi kết quả atomic + manifest.json
API: trạng thái, kết quả, artifact
    ↓ GET /api/jobs/{id}/chunks
ocr_chunking: chuẩn hóa → chia chunk (BGE-M3 token) → units
    ↓ (GPU worker, ngay sau khi job completed; index=false để bỏ qua)
ocr_index: BGE-M3 fp16 trên GPU → dense 1024 + sparse → Qdrant (collection ocr_chunks)
    ↑ POST /v1/search: API embed câu hỏi bằng BGE-M3 trên CPU → Qdrant hybrid (RRF)   [→ chat: chưa làm]
```

Supervisor trong API giữ một GPU process; heartbeat 5 s trong worker. Claim/chuyển trạng thái atomic và
khóa độc quyền server/GPU chống hai instance trên cùng thư mục dữ liệu. Job quá 60 phút hoặc mất heartbeat
60 s: kill và xác nhận worker đã chết rồi mới đưa lại hàng đợi; worker chết thì retry 1 lần. Nếu worker chết
sau khi đã đổi tên kết quả nhưng trước khi ghi DB, lần sau kiểm tra marker/checksum rồi nhận lại kết quả cũ.
Không cam kết exactly-once cho tính toán, nhưng kết quả `completed` ổn định. Preview của web chạy subprocess
PDFium/Poppler riêng, không dùng GPU.

Chunk được tính khi gọi endpoint (cache trong bộ nhớ 16 kết quả), chỉ đọc thư mục kết quả. CLI
`python -m ocr_chunking` cho cùng kết quả và ghi thêm file.

Index chạy trong GPU worker, xen giữa các job OCR (index trước, vài trăm ms mỗi tài liệu). Lỗi index
(Qdrant tắt, thiếu model) không bao giờ làm hỏng job OCR, chỉ ghi `index_state=failed`. Truy vấn chạy trên
CPU trong API process để tìm kiếm vẫn trả lời khi GPU đang OCR; đây là chỗ duy nhất API import Torch
(nạp nền lúc khởi động, khoảng 2.2 GB RAM). Chi tiết: [RETRIEVAL.md](RETRIEVAL.md).

## Bản đồ mã nguồn

| Đường dẫn (trong `src/`) | Vai trò |
|---|---|
| `mineru_vietocr_engine/cli.py` | CLI `run`/`doctor`, kiểm tra input/model, cấu hình offline, manifest |
| `mineru_vietocr_engine/runtime.py` | Runtime tài liệu dùng lại model, inspection, ghi kết quả atomic |
| `mineru_vietocr_engine/server.py` | HTTP: upload, trạng thái, kết quả, artifact, chunk, web tĩnh |
| `mineru_vietocr_engine/serve.py` | Entrypoint server/supervisor (`mineru-vietocr-serve`) |
| `mineru_vietocr_engine/worker.py` | GPU process: warm-up, xử lý job, heartbeat |
| `mineru_vietocr_engine/store.py` | SQLite: idempotency, trạng thái, claim, phục hồi |
| `mineru_vietocr_engine/settings.py` | Cấu hình từ biến môi trường |
| `mineru_vietocr_engine/orientation.py` | Phát hiện và xoay trang lệch 90°/180°/270° |
| `mineru_vietocr_engine/dewarp.py` | Đo độ cong và nắn phẳng ảnh (UVDoc ONNX, CPU) |
| `ocr_chunking/normalize.py` | Chuẩn hóa văn bản, dựng unit, đếm token; CLI và `chunk_result()` cho server |
| `ocr_index/embedder.py` | BGE-M3 dense + sparse chỉ bằng transformers (như FlagEmbedding) |
| `ocr_index/store.py` | Collection Qdrant, ghi/thay point theo tài liệu, tìm dense/sparse/hybrid |
| `ocr_index/pipeline.py` | Kết quả OCR → chunk → embedding → Qdrant; `search()`; CLI `python -m ocr_index` |
| `web_demo/static/` | Giao diện web (đối chiếu hai cột, tab Chunk) |
| `web_demo/preview_runner.py` | Render preview PDF/DOCX/ảnh trong subprocess |
| `web_demo/crop_recorder.py` | `CropRecorder`: lưu ảnh dòng đưa vào VietOCR khi inspection |
| `mineru/cli/common.py` | `do_parse`, định tuyến và xuất kết quả MinerU |
| `mineru/backend/pipeline/model_init.py` | Tạo detector (ngưỡng box khối text 0.3) và gắn VietOCR khi `vi` |
| `mineru/model/ocr/vietocr_recognizer.py` | Adapter VietOCR: ảnh RGB, batch, NFC, điểm tin cậy |
| `mineru/model/ocr/pytorch_paddle.py` | Detector/crop, dùng recognizer được gắn vào |
| `mineru/backend/pipeline/pipeline_middle_json_mkcontent.py` | Xuất Markdown/content list |

Hợp đồng recognizer: dãy ảnh → `(list[(text, score)], elapsed_seconds)`, giữ đúng số lượng và thứ tự crop.
Không tự sửa dấu bằng heuristic; checkpoint không nhận từ HTTP. Chi tiết tích hợp:
[design/VIETOCR_INTEGRATION.md](design/VIETOCR_INTEGRATION.md); sơ đồ PlantUML trong
[design/diagrams/](design/diagrams/).

## Bố cục khi chạy

Thư mục gốc repo đồng thời là "bundle root" của engine (`OCR_ENGINE_BUNDLE`, `--bundle-root`):
model đọc từ `models/`, ảnh warm-up từ `examples/`. `bin/serve.sh` và `bin/engine.sh` tự đặt các biến này.

| Đường dẫn | Nội dung |
|---|---|
| `models/mineru-pipeline`, `models/vietocr` | Model chính (SHA-256 trong `config/models.sha256`) |
| `models/doc_ori`, `models/dewarp` | Model xoay trang, nắn phẳng (tải bằng `bin/fetch-*.sh`) |
| `models/bge-m3` | Model embedding BGE-M3 (`bin/fetch-embedding-model.sh`) |
| `var/engine-data/` | `engine.sqlite3`, `jobs/{id}/` (input, kết quả, log), `worker.log`, khóa |
| `var/qdrant/` | Dữ liệu Qdrant (`storage/`, `snapshots/`); cấu hình ở `config/qdrant.yaml` |
| `data/` | Mẫu thử và kết quả đo của `tools/eval` (không phải dữ liệu service) |

Input và kết quả job nằm trong `var/engine-data` tới khi người vận hành xử lý; service không tự xóa và không
phải kho lưu trữ lâu dài.
