# Cài đặt

## Yêu cầu

- Ubuntu 24.04 x86_64 (glibc ≥ 2.34), Python 3.12 với `python3.12-venv`, `libgl1`, `libglib2.0-0`.
  `poppler-utils` tùy chọn cho preview PDF (thiếu thì dùng PDFium có sẵn).
- NVIDIA GPU từ Volta (V100) trở lên, driver hỗ trợ CUDA 12.6. Torch cu126 mang sẵn runtime CUDA,
  không cần cài CUDA toolkit.
- Khoảng 10 GB cho `.venv` và `models/`, cộng dung lượng cho `var/` (job, kết quả).
- Mạng tới PyPI, download.pytorch.org và Hugging Face lúc cài (model xoay trang, nắn phẳng).
- Thư mục chạy trên đĩa local hỗ trợ fsync và atomic rename (SQLite WAL); không dùng NFS/SMB cho `var/`.

```bash
cat /etc/os-release; ldd --version | head -n1; python3.12 --version; nvidia-smi
```

Trên cụm Slurm phải kiểm tra trên chính compute node được cấp GPU (`srun --gres=gpu:1 ...`); login node
thường không có GPU và có thể khác OS/driver.

## Model

`models/` không nằm trong git. Hai model chính phải chép sẵn vào đúng chỗ và khớp
[config/models.sha256](../config/models.sha256):

```text
models/mineru-pipeline/   model MinerU (layout, MFR, det, bảng) — 2.6 GB
models/vietocr/           vgg_transformer.pth (checkpoint VietOCR)
```

Hai model phụ do `bin/install.sh` tự tải (ghim commit Hugging Face, kiểm SHA-256):

```text
models/doc_ori/   PP-LCNet_x1_0_doc_ori (tự xoay trang)       bin/fetch-orientation-model.sh
models/dewarp/    PP-OCRv5 det + UVDoc grid (nắn phẳng ảnh)   bin/fetch-dewarp-models.sh
```

Máy offline: `ORIENTATION_MODEL_FILE=/đường/dẫn/inference.onnx` và `DEWARP_MODELS_DIR=/thư/mục`
(chứa `det.onnx`, `uvdoc_grid.onnx`).

Phần tìm kiếm cũng do `bin/install.sh` tải (ghim phiên bản, kiểm SHA-256):

```text
models/bge-m3/     BAAI/bge-m3 commit 5617a9f (2.2 GB): model, sparse_linear.pt, tokenizer   bin/fetch-embedding-model.sh
models/bge-reranker-v2-m3/  BAAI/bge-reranker-v2-m3 commit 953dc6f (2.3 GB), cho qa   bin/fetch-reranker-model.sh
.venv/bin/qdrant   Qdrant v1.20.3, bản musl tĩnh (bản gnu cần glibc 2.43)                    bin/fetch-qdrant.sh
```

Máy offline: `BGE_M3_DIR=/thư/mục` (chứa các file trên) và `QDRANT_TARBALL=/đường/dẫn/qdrant-…-musl.tar.gz`.
Có token Hugging Face thì `fetch-embedding-model.sh` đọc từ `$HF_HOME/token`, không cần truyền tay.

## Cài

```bash
cd /đường/dẫn/ocr-rag-2-chat
bin/install.sh
```

Script kiểm SHA-256 model, tạo `.venv` (từ chối ghi đè `.venv` có sẵn), cài torch/torchvision cu126 rồi cài
repo dạng editable (`pip install -e .[pipeline]`) với phiên bản ghim trong
[config/constraints.txt](../config/constraints.txt); VietOCR cài `--no-deps` vì pin Pillow cũ của nó.
Cuối cùng tải model phụ và chạy `bin/engine.sh doctor`. Không tự `pip install -U`.
Đổi index torch bằng `TORCH_INDEX=...` nếu GPU cần bản CUDA khác (phải ghim lại constraints).

Kiểm tra:

```bash
bin/engine.sh doctor         # GPU, model, SHA-256, phiên bản
bin/smoke.sh                 # OCR ảnh mẫu, so 5/5 dòng tiếng Việt (không chạy khi server đang chạy)
.venv/bin/python -m pytest   # unit test, không cần GPU
```

Token cho chunk đếm bằng tokenizer BGE-M3: mặc định lấy `models/bge-m3/tokenizer.json`; đổi bằng
`OCR_ENGINE_CHUNK_TOKENIZER=/đường/dẫn/tokenizer.json` (server) hoặc `--tokenizer` (CLI). Không có thì
tìm trong cache Hugging Face (`$HF_HOME/hub/models--BAAI--bge-m3`).
Thiếu tokenizer thì ước lượng số từ × 1.6 và ghi rõ trong kết quả (`tokenCounter`).

## Chuyển thư mục hoặc chuyển máy

`.venv` ghi đường dẫn tuyệt đối vào shebang của các lệnh trong `.venv/bin`. Sau khi đổi tên/chuyển thư mục
trên cùng máy, sửa đường dẫn cũ thành mới:

```bash
OLD=/đường/dẫn/cũ/.venv; NEW="$PWD/.venv"
grep -rlI --exclude-dir=site-packages "$OLD" .venv | xargs -r sed -i "s#$OLD#$NEW#g"
.venv/bin/pip install --no-deps --no-build-isolation -e .   # ghi lại đường dẫn editable
```

Sang máy khác thì không chép `.venv`: chép repo và `models/` rồi chạy lại `bin/install.sh`.
`var/` chỉ chép khi cần giữ lịch sử job (dừng server trước).

## Phát triển

- Mã nguồn ở `src/`, cài editable: sửa xong chỉ cần khởi động lại server, không build wheel.
- `.venv/bin/python -m pytest` chạy toàn bộ `tests/`; test đánh dấu `model` cần `models/doc_ori`,
  `models/dewarp` và tự bỏ qua khi thiếu.
- OpenAPI: `.venv/bin/python tools/export_engine_openapi.py docs/openapi.json` sau khi đổi API.
- Thêm thư viện: thêm vào `pyproject.toml`, ghim phiên bản trong `config/constraints.txt`.
- Không chạy CLI/GPU test cùng lúc với server đang dùng GPU.
