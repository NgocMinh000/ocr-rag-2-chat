# Kiểm thử engine server

Unit/contract tests: `PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider
tests/test_engine_server.py tests/test_portable_engine.py tests/test_web_demo.py`.
Cover API không xác thực/Origin/Host, validation/idempotency, concurrent claim/cancel,
queue durability/recovery, artifact whitelist/checksum and runtime passthrough.
OpenAPI upload ghi rõ binary body và required Idempotency-Key.

Mỗi lần startup thật phải warm-up fixture tiếng Việt khớp5/5. Chạy GPU smoke bằng
API trên bundle đã cài; PDF auto/forceOCR, ảnhOCR, DOCXnative/TXTpassthrough.
Hai tài liệu liên tiếp phải có cùng worker_pid/model_instance_id, khác job_id,
không khởi tạo model lại. Kiểm tra SHA/size mọi artifact, UTF8NFC, không �/□.
Kill worker đang xử lý rồi xem attempt2/recovery; duplicateupload cùngkey không
tăng attempts/kết quả. Web upload PDF và DOCX không đăng nhập, xemgốc/layout/span/
crop/text dưới; DOCX không khoanhvùng.

## Kết quả thực tế ngày 2026-10-01

- 31 unit/regression tests passed; một cảnh báo deprecation TestClient/httpx,
  không có test failure. API process import không nạp Torch.
- Cài từ wheelhouse hoàn toàn offline vào venv mới: Python3.12.3,
  Torch2.11.0+cu130, MinerU3.4.0, VietOCR0.3.13.
- GPU kiểm thử: RTX4060 Laptop8GB. Warmup5/5dòng bắt buộc đã qua.
- Bản không xác thực: ảnhfixtureOCR:5/5,1.816s; PDFauto:5/5,1.850s;
  PDFforceOCR:5/5,2.092s; DOCXnative:5/5,0.105s (thời gian sauwarmup).
- Cùng workerPID/model_instance_id qua bốn tài liệu; duplicate cùngkey trả
  đúngjobcũ/attempt1. Mọi artifact và manifest SHA/size đều kiểm tra qua downloadAPI.
- Kill đúngworker giữa PDFscan3trang: tựrestart và hoàn tất attempt2/PIDmới.
- Web upload PDFforceOCR: hoàn tất2.07s,5crop/layout/span;
  DOCXnative:0.107s, gốc dựng trong iframe, kết quả5/5, không tạo bbox/crop.
- ReportJSON tại `outputs/engine-server-smoke/validation-no-auth.json` ở workspace phát triển;
  input/results local không đưa vào transfer archive.

Các con số là đo trên fixture nhỏ, không phải SLA/benchmark tài liệu thực.
Không suy diễn test trên RTX4060 thành soak200trang/benchmarkRTX3090. Máy đích
RTX3090 chưa có trong môi trường này; driver và workload acceptance vẫn cần test
trên server khi triển khai. Không đặt SLA hoặc cam kết OCR đúng mọi tài liệu.
