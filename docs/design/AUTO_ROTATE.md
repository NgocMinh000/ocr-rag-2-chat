# Kế hoạch: tự xoay thẳng trang bị xoay (phương án A)

> Tài liệu thiết kế viết trước khi gom repo ocr-rag-2-chat (15/12/2026). Đường dẫn đã đổi sang bố cục mới (`models/`, `src/`, `experiments/`); các nhắc tới `engine/SHA256SUMS`, `install-v100.sh` và gói bàn giao là lịch sử — hiện dùng `config/models.sha256` và `bin/install.sh`.

Trạng thái: **đã triển khai** (giai đoạn 0–4). Kiểm tra bằng mắt trên trình duyệt (giai đoạn 3) còn chờ người dùng. Nhánh: `server-v100`.

## 1. Bối cảnh và mục tiêu

MinerU 3.4 chỉ xoay ảnh theo thẻ EXIF. Ngoài ra MinerU chỉ xoay từng vùng bảng (0°/90°/270°). Nếu cả trang bị chụp
hoặc scan lộn ngược hay nằm ngang, trang đó vẫn được đưa thẳng vào OCR và kết quả gần như toàn chữ rác.

Đo trên MDPBench tiếng Việt (Word F1 so với ground truth):

| Ảnh | Không xoay | Xoay tay trước khi OCR |
|---|---|---|
| exampaper_1 (lộn ngược) | 9.8% | 72.6% |
| slide_11 (lộn ngược) | 0.0% | 81.9% |
| financialreport_47 (nằm ngang, chụp nghiêng) | 0.0% | 24.0% |

**Mục tiêu:** tự phát hiện trang bị xoay 90°, 180° hoặc 270° rồi xoay thẳng lại trước khi MinerU xử lý. Đổi lại:

- Không bao giờ xoay nhầm trang vốn đã thẳng. Chỉ tiêu: **0 ca** trên bộ đánh giá.
- Thời gian xử lý tăng không quá 1%.
- Khi tắt tính năng, kết quả phải **giống hệt từng byte** so với hiện tại.

**Ngoài phạm vi:** chỉnh nghiêng nhỏ, làm phẳng ảnh cong hoặc nhăn (UVDoc), xoay từng dòng chữ trong trang. Những
việc này để sang hạng mục khác.

## 2. Cơ sở lựa chọn (tóm tắt nghiên cứu)

- **Cách các công cụ khác làm:**
  - PaddleOCR 3.x (DocPreprocessor) và Kreuzberg đều dùng **PP-LCNet_x1_0_doc_ori**: model phân loại 4 hướng
    0°/90°/180°/270°, bản ONNX 6.8 MB, giấy phép Apache-2.0.
  - OCRmyPDF dùng Tesseract OSD với ngưỡng bảo thủ, nhưng Tesseract hay trả sai góc.
  - docTR và các VLM lớn chỉ đạt khoảng 34–65% ở bài toán 4 hướng.
  - Bài báo "Seeing Straight" (arXiv 2511.04161) đạt khoảng 97%, nhưng chưa công bố trọng số.
- **Kreuzberg softmax hai lần:** graph ONNX đã kết thúc bằng một lớp `Softmax`, nhưng Kreuzberg vẫn softmax thêm lần
  nữa. Vì vậy mức tin cậy ~45% và ngưỡng 0.35 của họ không dùng lại được. Ở đây chỉ dùng **một lần softmax**, do model
  đã tự làm.
- **Đo thực tế trên tiếng Việt** (`experiments/benchmarks/probe_orientation.py`, `probe_photos.py`):

| Cách chạy | 200 ca xoay nhân tạo | 120 ảnh chụp thật | Độ tin cậy thấp nhất | ms/trang (CPU) |
|---|---|---|---|---|
| A1: một vùng cắt 224 ở giữa (cách chính thức) | 100% | 119/120 (xoay nhầm 1 ảnh thẳng, tin cậy 0.39) | 0.39 | 19 |
| **A4: 8 ô nhiều chữ + ô giữa** | **100%** | **120/120** | **0.76** | **50** |
| A6: A4 + chạy lại trên ảnh xoay sẵn 4 hướng | 100% | 120/120 | 0.66 | 209 |

  → **Chọn A4.** A6 không chính xác hơn mà chậm gấp 4 lần. Độ tin cậy cao nhất của model chỉ khoảng 0.93 do cách
  huấn luyện (label smoothing), nên ngưỡng phải đặt theo thang này.
- **Quy ước góc** (đã kiểm chứng): model trả `270` khi trang bị xoay 90° **ngược** chiều kim đồng hồ. Gọi góc model trả
  về là `d`.
  - Để sửa ảnh: xoay ngược chiều kim đồng hồ `d` độ (`PIL.Image.rotate(d, expand=True)`).
  - Để sửa PDF: `/Rotate` tính theo chiều kim đồng hồ, nên cộng thêm `(360 − d) % 360`.

## 3. Thiết kế

### 3.1 Luồng xử lý

```
runtime.process / cli._run
  └─ prepare_input(snapshot, suffix, parse_method)        ← MỚI: hàm dùng chung cho cả server và CLI
       ├─ pdf_bytes = read_fn(...)                        (ảnh → PDF 1 trang, đã xoay theo EXIF)
       ├─ if auto_rotate and needs_ocr(...):
       │     pages = render_thumbnails(pdf_bytes, short=448)
       │     results = orienter.predict(pages)            (onnxruntime CPU, 9 ô/trang)
       │     decisions = [decide(r) for r in results]
       │     pdf_bytes = apply_rotations(pdf_bytes, decisions)   (chỉ đổi khi có trang cần xoay)
       └─ return pdf_bytes, orientation_report
  └─ do_parse(pdf_bytes_list=[pdf_bytes], ...)            (MinerU giữ nguyên, không sửa)
  └─ manifest["orientation"] = orientation_report
```

### 3.2 Khi nào cần dò hướng (`needs_ocr`)

| Đầu vào | Có dò không |
|---|---|
| Ảnh (png/jpg/tif/…) | Có |
| PDF, `parse_method=ocr` | Có, mọi trang |
| PDF, `parse_method=auto` | Gọi `mineru.utils.pdf_classify.classify(pdf_bytes)`: kết quả `"ocr"` thì dò mọi trang; `"txt"` thì không dò |
| docx/pptx/xlsx/txt | Không |
| `OCR_ENGINE_AUTO_ROTATE=off` | Không (giữ nguyên dữ liệu đầu vào, kết quả giống hệt từng byte) |

Lưu ý: MinerU cũng tự gọi `classify` một lần để chọn cách xử lý. Mình gọi lại một lần nữa trên cùng dữ liệu,
nên kết quả nhất quán. Chi phí: khoảng vài chục ms.

### 3.3 Dựng ảnh nhỏ và chọn ô

- Dựng trang bằng pypdfium2 với cạnh ngắn = 448 px. pdfium tự áp dụng `/Rotate` sẵn có của trang, nên model nhìn
  thấy đúng như người xem.
- Chia lưới các ô 224×224 phủ kín trang. Điểm "nhiều chữ" của một ô = tỉ lệ điểm ảnh tối (giá trị xám < 128). Ô có
  tỉ lệ ≥ 0.5 bị gán điểm 0, vì đó thường là ảnh chụp hoặc nền tối chứ không phải chữ. Chọn 8 ô điểm cao nhất, cộng
  thêm ô giữa: khi cạnh ngắn được thu về 256 thì cắt ô 224 ở giữa, giống cách chạy chính thức.
- Tiền xử lý: RGB, /255, chuẩn hóa theo mean/std ImageNet, đưa về dạng NCHW. Cả 9 ô của một trang đi chung một lần
  chạy model.

### 3.4 Gộp kết quả và quyết định (`decide`, hàm thuần)

- Gộp xác suất của 9 ô: lấy trung bình các log xác suất rồi chuẩn hóa lại thành phân phối. Gọi kết quả là `p[0°,90°,180°,270°]`.
- `d = argmax(p)`, `conf = p[d]`. Mặc định của các tham số (đặt được qua cấu hình): `MIN_CONF = 0.6`, `MIN_MARGIN = 0.3`.

| Điều kiện | Kết quả |
|---|---|
| `d == 0` | `rotated=0` |
| `d != 0` và `conf ≥ MIN_CONF` và `p[d] − p[0] ≥ MIN_MARGIN` | `rotated=d` |
| còn lại | `rotated=0`, `warning="uncertain"` |
| không chọn được ô nào có chữ (trang trắng) | `rotated=0`, `warning="no_text"` |

Lý do chọn ngưỡng: trên 320 ca đã đo, mọi ca đúng có độ tin cậy ≥ 0.76, còn ca sai duy nhất (cách A1) chỉ có 0.39.
Ngưỡng 0.6 nằm giữa hai mức này nên còn khoảng an toàn ở cả hai phía.

### 3.5 Xoay trang (`apply_rotations`)

- **Không có trang nào cần xoay:** trả lại nguyên `pdf_bytes` ban đầu, không ghi lại file.
- **Có trang cần xoay:** dùng `pypdf`, đã được khóa phiên bản `pypdf==6.14.2` và là dependency của MinerU.
  Với mỗi trang cần xoay: `page.rotate((360 − d) % 360)`. Hàm này cộng dồn vào `/Rotate` sẵn có. Cách này không dựng
  lại ảnh nên không giảm chất lượng.
- **Ảnh:** đi cùng đường với PDF, vì `read_fn` đã chuyển ảnh thành PDF 1 trang. Không cần xử lý riêng.
- **Phương án dự phòng** (nếu thử nghiệm ở mục 4, giai đoạn 0 cho thấy MinerU xử lý `/Rotate` sai): dựng lại đúng
  trang đó thành ảnh đã xoay (200 dpi, giống MinerU), rồi thay vào PDF. Chỉ áp dụng cho trang đi qua OCR, nên không mất
  text layer.

### 3.6 Bổ sung vào `manifest.json`

```json
"orientation": {
  "enabled": true,
  "model": "PP-LCNet_x1_0_doc_ori",
  "model_sha256": "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92",
  "strategy": "tiles8+center",
  "min_confidence": 0.6, "min_margin": 0.3,
  "skipped_reason": null,
  "pages": [
    {"page": 1, "rotated": 180, "confidence": 0.91,
     "probs": {"0": 0.02, "90": 0.03, "180": 0.91, "270": 0.04}, "warning": null}
  ]
}
```

- `skipped_reason` nhận một trong các giá trị: `"disabled"`, `"text_layer"`, `"office"`, `"error: …"`.
- `pages` chỉ ghi những trang có `rotated != 0` hoặc có `warning`, để manifest không phình to với PDF dài.

### 3.7 Web

- **Thông tin job:** thêm "· Đã tự xoay 180°" (nếu có nhiều trang thì ghi "Đã tự xoay 3 trang"). Nếu có trang gắn cờ
  `uncertain`, hiện cảnh báo "Không chắc hướng trang N".
- **Khung trang gốc:** `preview_runner` nhận thêm tham số góc xoay của từng trang, đọc từ manifest:
  - PDF: dựng ảnh với `page.render(rotation=…)`.
  - Ảnh: `Image.rotate`.

  Nhờ vậy trang gốc khớp với ảnh khoanh vùng layout/span, vốn được vẽ trên trang đã xoay. File gốc tải về vẫn giữ
  nguyên.
- **Cache xem trước:** tên file cache phải chứa góc xoay, để không dùng lại ảnh cũ chưa xoay.

### 3.8 Cấu hình và đóng gói

| Mục | Giá trị |
|---|---|
| `OCR_ENGINE_AUTO_ROTATE` | `on` (mặc định) / `off` |
| `OCR_ENGINE_AUTO_ROTATE_MIN_CONF`, `…_MIN_MARGIN` | 0.6 / 0.3 |
| Tham số khi khởi động server | `serve.sh --auto-rotate on|off` |
| Tham số CLI | `engine.sh run --auto-rotate on|off` |
| Tham số theo từng job (API) | `?auto_rotate=false` (mặc định theo cấu hình server). Đưa vào fingerprint của idempotency, giống `parse_method` |
| File model | `models/doc_ori/inference.onnx` + `models/doc_ori/SHA256SUMS` |
| Nguồn tải | `https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx` |

- **Git:** `models/` nằm trong `.gitignore`. **Không sửa `engine/SHA256SUMS`.**
- **`install-v100.sh`:** thêm bước tải model và kiểm tra sha256. Lỗi thì dừng cài đặt.
- **`doctor`:** kiểm tra có file model, sha256 đúng, và chạy được một lần với onnxruntime.
- **Dependency:** không thêm gói nào mới. `onnxruntime==1.27.0`, `pypdfium2==4.30.0` và `pypdf==6.14.2` đều đã có
  trong lock file.

### 3.9 Khởi động và warm-up

- `DocumentEngine.__init__` tạo `PageOrienter` một lần. Thiết lập ONNX session trên CPU, `intra_op_num_threads=4`,
  `GraphOptimizationLevel.ORT_ENABLE_ALL`.
- `warmup()`: ngoài bài kiểm tra 5/5 dòng chữ tiếng Việt như hiện nay, thêm một kiểm tra hướng: ảnh mẫu
  `examples/mineru_vi_test.png` được xoay 180° và 90° trong bộ nhớ, `PageOrienter` phải trả đúng 180 và 90, và ảnh gốc
  phải ra 0. Sai thì server không báo sẵn sàng, giống quy tắc warm-up hiện tại.
- **Lỗi khi đang chạy một job** (ví dụ onnxruntime lỗi): ghi `skipped_reason="error: …"` rồi xử lý tiếp như khi tắt
  tính năng, không làm hỏng job.

## 4. Các giai đoạn triển khai

### Giai đoạn 0: thử nghiệm `/Rotate` (khoảng 0.5 ngày, làm trước khi viết code chính)

- Tạo một PDF scan từ ảnh exampaper_1 lộn ngược, đặt `/Rotate=180` bằng pypdf, rồi chạy `engine.sh run --parse-method ocr`.
- Làm tương tự với trường hợp 90° (financialreport_47 `right`, đặt `/Rotate=270`).
- Kiểm tra:
  1. Ảnh trang mà MinerU dựng ra (trong `layout.pdf` và các crop VietOCR) phải thẳng.
  2. Bbox trong `content_list.json` phải trùng với nội dung khi vẽ đè lên trang đã xoay.
  3. `layout.pdf` và `span.pdf` không bị lệch khung (MinerU đã có `draw_bbox` xử lý `/Rotate`).
  4. `pypdfium2 page.get_size()` trả kích thước trước hay sau khi xoay, để `render_thumbnails` và `preview_runner` tính đúng.
- **Tiêu chí xong:** Word F1 bằng mức xoay tay (±1 điểm) và bbox khớp. Nếu không đạt thì chuyển sang phương án dự
  phòng ở mục 3.5, và ghi lại lý do.

**Kết quả (2026-12-04): đạt, dùng `/Rotate`, không cần phương án dự phòng.**

| Ảnh | Góc model trả về → `/Rotate` | Word F1 với `/Rotate` | Xoay tay | Không xoay |
|---|---|---|---|---|
| exampaper_1 (lộn ngược) | 180 → 180 | 72.1% | 72.6% | 9.8% |
| slide_11 (lộn ngược) | 180 → 180 | 84.0% | 81.9% | 0.0% |
| financialreport_47 (nằm ngang) | 90 → 270 | 23.1% | 24.0% | 0.0% |

- Bbox trong `content_list.json` (thang 0–1000) vẽ đè lên trang đã xoay khớp với nội dung. `layout.pdf` và
  `span.pdf` của MinerU được vẽ đúng trên trang đã xoay, không lệch khung.
- `pypdfium2 page.get_size()` trả kích thước **sau** khi áp `/Rotate` (1474×1106 → 1106×1474 với `/Rotate=270`), và
  `page.render()` cũng dựng ảnh theo hướng đã xoay.
- `pypdf page.rotate()` cộng dồn nhưng có thể để lại `/Rotate=360`; module ghi thẳng `(rotation + 360 − d) % 360`.

### Giai đoạn 1: module `orientation.py` (khoảng 1 ngày)

File mới: `src/mineru_vietocr_engine/orientation.py`.

| Thành phần | Mô tả |
|---|---|
| `class PageOrienter(model_path, sha256, min_conf, min_margin, threads)` | Nạp ONNX, kiểm tra sha256 |
| `PageOrienter.predict_images(images: list[PIL.Image]) -> list[np.ndarray(4)]` | Chọn ô (mục 3.3), chạy model và gộp xác suất |
| `select_tiles(img, short=448, size=224, keep=8) -> list[Image]` | Hàm thuần, có test riêng |
| `decide(probs, min_conf, min_margin) -> Decision(rotated, confidence, warning)` | Hàm thuần |
| `render_thumbnails(pdf_bytes, short=448) -> list[Image]` | Dùng pypdfium2 |
| `apply_rotations(pdf_bytes, decisions) -> bytes` | Dùng pypdf. Không có gì cần xoay thì trả lại đúng object `pdf_bytes` ban đầu |
| `orient_pdf(pdf_bytes, orienter, *, needs) -> (bytes, report)` | Hàm ghép các bước trên |

- **Tiêu chí xong:** test đơn vị ở mục 5.1 qua hết. Script đo `probe_orientation.py` khi chạy qua module mới (thay cho
  code nghiên cứu) cho kết quả giống hệt bảng ở mục 2.

### Giai đoạn 2: tích hợp vào runtime và CLI (khoảng 1 ngày)

- `runtime.py`:
  - Thêm hàm `prepare_input` (mục 3.1).
  - `process()` dùng `prepare_input` và ghi `orientation` vào manifest.
  - `details()` thêm `auto_rotate` và `orientation_model_sha256`.
  - `warmup()` thêm kiểm tra hướng (mục 3.9).
- `cli.py`:
  - `_run` dùng chung `prepare_input` (hiện CLI tự gọi `read_fn` và `do_parse` riêng).
  - Thêm tham số `--auto-rotate`.
  - `doctor` kiểm tra model.
- `settings.py`, `serve.py`, `worker.py`:
  - Thêm cấu hình mới và truyền sang worker qua biến môi trường, giống `OCR_ENGINE_BATCH_SIZE`.
- `server.py`: tham số `auto_rotate` theo từng job, đưa vào fingerprint idempotency và vào bảng `store` (cột mới,
  mặc định NULL nghĩa là theo cấu hình server). Hàm migrate trong `store` phải tương thích với `engine.sqlite3` hiện
  có (dùng `ALTER TABLE ADD COLUMN` khi cột chưa tồn tại).
- **Tiêu chí xong:**
  - Test ở mục 5.2 qua hết.
  - Chạy lại 3 ảnh xoay qua engine: Word F1 tăng như đo tay.
  - Tắt tính năng: `document.md` của 20 ảnh MDPBench và 10 PDF giống hệt từng byte so với bản trước.

### Giai đoạn 3: web (khoảng 0.5 ngày)

- `app.js`: hiện nhãn xoay và cảnh báo (mục 3.7).
- `server.py` và `preview_runner.py`: xem trước theo góc trong manifest, kèm cache theo góc.
- **Tiêu chí xong:** với ảnh exampaper_1 lộn ngược, trang gốc và ảnh khoanh vùng cùng thẳng, cuộn đồng bộ khớp nhau.
  Kiểm tra bằng API và bằng mắt trên trình duyệt (bạn thực hiện).

### Giai đoạn 4: đóng gói, tài liệu, đo lại (khoảng 0.5 ngày)

- `install-v100.sh` tải model. `.gitignore` thêm `models/`.
- `README.md`, `OPERATIONS.md`, `engine.env.example`: mô tả tính năng, cách tắt, ý nghĩa các trường trong manifest.
- Chạy lại toàn bộ phần đánh giá ở mục 5.3 và ghi kết quả vào `OPERATIONS.md`.

**Tổng ước tính: khoảng 3.5 ngày công.** Mỗi giai đoạn là một commit riêng trên `server-v100`.

## 5. Kiểm thử và tiêu chí nghiệm thu

### 5.1 Test đơn vị (không cần GPU, không cần model thật, trừ khi ghi rõ)

- `decide`: biên ngưỡng (conf = 0.6 ± ε, margin = 0.3 ± ε), `d=0`, phân phối đều, trang không có chữ.
- `select_tiles`: trang trắng trả về chỉ ô giữa. Trang có nửa trên là ảnh đen thì các ô đen bị loại. Khổ ngang và
  khổ dọc đều đúng kích thước.
- `apply_rotations`:
  - Cộng dồn `/Rotate` (trang vốn có 90 cộng thêm 180 ra 270).
  - PDF nhiều trang chỉ đổi đúng trang cần xoay.
  - Không có gì cần xoay thì trả lại đúng object `pdf_bytes` ban đầu.
- `PageOrienter` với model thật, đánh dấu `@pytest.mark.model` và tự bỏ qua nếu thiếu file: ảnh mẫu xoay 4 hướng
  phải ra đúng 4 góc.

### 5.2 Test tích hợp (dùng engine giả, như `test_web_demo.py`)

- Ảnh lộn ngược: dữ liệu truyền vào `do_parse` có `/Rotate=180`, và manifest ghi `rotated=180`.
- PDF có text layer ở chế độ `auto`: không gọi `PageOrienter`, `skipped_reason="text_layer"`.
- Tắt tính năng: dữ liệu truyền vào `do_parse` giống hệt từng byte với khi chưa có tính năng.
- `PageOrienter` báo lỗi: job vẫn `completed`, `skipped_reason` bắt đầu bằng `"error"`.
- Idempotency: cùng file nhưng khác `auto_rotate` thì trả 409.
- Xem trước: trang có `rotated=180` thì ảnh trả về đã xoay, và cache tách riêng theo góc.

### 5.3 Đánh giá đầu-cuối (chạy thật trên GPU)

| Bộ dữ liệu | Chỉ tiêu |
|---|---|
| 200 ca xoay nhân tạo + 120 ảnh chụp MDPBench VI (chỉ chạy bước dò hướng) | Độ chính xác ≥ 99%, **xoay nhầm trang thẳng = 0** |
| 3 ảnh MDPBench bị xoay (chạy đầu-cuối) | Word F1 ≥ mức xoay tay − 1 điểm (72.6 / 81.9 / 24.0%) |
| 17 ảnh MDPBench vốn thẳng + 10 PDF tiếng Việt đã test trước đây | `document.md` giống hệt từng byte so với `68b2340` |
| Thời gian | Mỗi trang OCR tăng ≤ 100 ms. Tổng thời gian 20 ảnh tăng ≤ 1% |

### 5.4 Kết quả nghiệm thu

Đo trên Tesla V100, 2026-12-04 (CLI, `--auto-rotate on`):

| Bộ dữ liệu | Kết quả |
|---|---|
| 200 ca xoay nhân tạo + 120 ảnh chụp MDPBench VI (chỉ bước dò hướng) | 200/200, 120/120; xoay nhầm trang thẳng: 0; độ tin cậy thấp nhất 0.76 |
| 3 ảnh MDPBench bị xoay, Word F1 tự xoay / xoay tay / không xoay | exampaper_1 72.1 / 72.6 / 9.8; slide_11 84.0 / 81.9 / 0.0; financialreport_47 23.1 / 24.0 / 0.0 |
| 17 ảnh MDPBench vốn thẳng + 6 PDF tiếng Việt (3 scan 20 trang, 3 có text layer) | `document.md` giống hệt từng byte với bản `68b2340`: 23/23; không trang nào bị xoay |
| Thời gian dò hướng | 0.12–0.27 s mỗi ảnh, 0.05–0.13 s mỗi trang PDF; tổng 8.9 s trên ~950 s (≈0.9%) |

Ghi chú so với kế hoạch:
- 4 PDF còn lại (tt04, tt07, tt08, vinamilk) chưa chạy lại vì người dùng dừng lượt đo giữa chừng.
- Chọn ô: ô tối (tỉ lệ ≥ 0.5) có điểm 0 nhưng vẫn được dùng để lấp đủ 8 ô như cách A4 đã đo. Nếu loại hẳn,
  ảnh chụp thiếu sáng chỉ còn ô giữa (như A1) và độ tin cậy thấp nhất giảm còn 0.54. Chỉ ô trắng hoàn toàn bị bỏ;
  trang không còn ô nào thì gắn `no_text`.
- `skipped_reason` có thêm giá trị `"text_passthrough"` cho TXT; manifest có thêm `checked_pages` và `seconds`.

## 6. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| MinerU xử lý `/Rotate` sai (lệch bbox) | Phát hiện ở giai đoạn 0, chuyển sang phương án dựng lại trang (mục 3.5) |
| Xoay nhầm trang thẳng trên dữ liệu chưa gặp | Ngưỡng bảo thủ, cờ `uncertain`, tắt được cho từng job. Theo dõi trường `orientation` trong manifest |
| Trang có rất ít chữ hoặc chủ yếu là hình (slide, truyện tranh) | Đã có trong bộ đo (slide_8, comicbook) và đều đúng. Trang trắng có cờ `no_text` và giữ nguyên |
| Model tải về bị thay đổi hoặc mất | Ghim theo commit trên Hugging Face, kiểm tra sha256. `doctor` và warm-up chặn nếu sai |
| Ảnh vừa xoay vừa nghiêng hoặc cong (như financialreport_47) | Ngoài phạm vi. Xoay đúng nhưng F1 vẫn thấp, cần UVDoc ở hạng mục sau |

## 7. Việc tiếp theo sau khi xong (không thuộc plan này)

1. Làm phẳng ảnh chụp cong hoặc nhăn bằng UVDoc (DocPreprocessor của PaddleOCR). Đây là nguyên nhân chính khiến ảnh
   chụp chỉ đạt 50–80% F1.
2. Thêm phương pháp B (kiểm chứng bằng VietOCR) cho các trang bị gắn cờ `uncertain`, nếu thực tế xuất hiện nhiều.
3. Tìm hiểu lỗi bảng không kẻ khung bị gộp và lệch dòng (financialreport_47) đã ghi nhận trong lần đánh giá MDPBench.
