# MinerU–VietOCR Engine Server 1.0.0 — không Docker

Gói chỉ phục vụ OCR, API và web-demo. Không triển khai MinIO, database nghiệp vụ,
RabbitMQ, webhook hay embedding. Hệ thống của bạn tự nhận/lưu kết quả qua API.

Kiến trúc lấy cách phân vai API/engine worker của
[vLLM](https://docs.vllm.ai/en/latest/design/arch_overview/) làm tham khảo:
API process → hàng đợi tài liệu cục bộ → một GPU worker thường trực → kết quả API.
Runtime là **PyTorch**, không phải vLLM/PagedAttention hoặc OpenAI chat API.
VietOCR VGG Transformer pretrained không thay bằng VLM và không fine-tune.
MinerU vẫn tự batch/window/trang/thứ tự/formatter; mỗi job gọi `do_parse` một lần.

## Cài trên server Ubuntu mới

- Ubuntu 24.04 x86_64, Python 3.12, NVIDIA RTX 3090 24 GB.
- Bundle CUDA 13.0/Torch 2.11.0+cu130 yêu cầu driver NVIDIA Linux ≥ 580 theo
  [NVIDIA CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
  Kiểm tra `nvidia-smi`; không cần cài CUDA toolkit riêng. Nếu driver cũ hơn,
  quản trị viên phải cập nhật driver trước; installer không tự thay driver.
- Cài OS dependencies: `sudo apt install python3.12 python3.12-venv libgl1 libglib2.0-0`.
  `poppler-utils` là tùy chọn để xem trước PDF; có PDFium fallback.
- Dành tối thiểu 25 GB cho archive, giải nén và venv; thêm dung lượng tài liệu/kết quả.
- Gói chứa models/checkpoint/wheels, cài bằng `--no-index`, worker không tải model mạng.
  Kiểm tra SHA256SUMS của archive từ nguồn tin cậy rồi mới giải nén/chạy.

```bash
tar -xzf mineru-vietocr-server-1.0.0-ubuntu24.04-x86_64-cu130.tar.gz
cd mineru-vietocr-server-1.0.0-ubuntu24.04-x86_64-cu130
./bin/verify.sh
./bin/install.sh
./bin/serve.sh --host 127.0.0.1 --port 8765
```

Mở http://127.0.0.1:8765; **không token, không đăng nhập** theo yêu cầu.
Thêm `--server-files /thư/mục` để web chọn được file đã nằm sẵn trên server (xem docs/OPERATIONS.md).
Ảnh chụp/scan bị lộn ngược hoặc nằm ngang được **tự xoay thẳng** trước OCR (mặc định bật,
`--auto-rotate off` để tắt). Web hiện "Đã tự xoay …°", chi tiết trong `manifest.orientation`.
Ảnh chụp trang giấy bị **cong** được **nắn phẳng** sau bước xoay, trước OCR (mặc định bật, chỉ ảnh,
chạy CPU; `--dewarp off` để tắt). Bản đã sửa lưu thành `corrected.jpg` trong kết quả; web hiện
"Đã nắn phẳng", chi tiết trong `manifest.dewarp`.
Startup warm-up bắt buộc
khớp chính xác 5/5 dòng fixture tiếng Việt; `/health/ready` trả 503 trước khi đạt.
Không chạy Uvicorn `--reload` hoặc nhiều workers, không chạy CLI OCR đồng thời
với server trên cùng GPU. Mặc định một tiến trình GPU, window 16, batch 64,
beamsearch false, language vi, table/formula true.

Có thể chạy local CLI không API: `./bin/engine.sh run --input /path/file.pdf --output /path/new-result`.
Web-demo nằm trong chính server, không cần khởi động dịch vụ web thứ hai.
Đối chiếu PDF gốc/layout/span và crop thực tế VietOCR; DOCX vẫn Office native,
không có khoanh vùng và không OCR ảnh nhúng.

## Gọi API từ hệ thống khác

```bash
curl --fail -H 'Idempotency-Key: document-123-revision-1' \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @/path/file.pdf \
  'http://127.0.0.1:8765/v1/ocr/jobs?filename=file.pdf&document_id=123&parse_method=auto'
# Dùng job_id trả về:
curl --fail \
  'http://127.0.0.1:8765/v1/ocr/jobs/JOB_ID'
curl --fail \
  'http://127.0.0.1:8765/v1/ocr/jobs/JOB_ID/result'
```

Client Python mẫu (không tích hợp lưu trữ):
`./.venv/bin/python examples/client/client.py /path/file.pdf --key document-123-revision-1`.
Đọc [API](engine/API.md), [vận hành](engine/OPERATIONS.md),
[kiến trúc](engine/ARCHITECTURE.md), [kiểm thử](engine/VALIDATION.md).
Trong bundle các file này ở `docs/`, ví dụ `docs/API.md`.

Chỉ bind loopback theo mặc định. Khi nối từ máy khác, ưu tiên reverse proxy HTTPS
trên mạng nội bộ; cấu hình allowed hosts và firewall. Engine không xác thực:
bất kỳ client nào kết nối được đều có thể xem lịch sử/kết quả và tạo job.
Không public trực tiếp lên Internet. Xác thực/phân quyền nếu cần thuộc tầng ngoài.
