# Kế hoạch: tích hợp nắn phẳng trang cong (dewarp) vào engine

> Tài liệu thiết kế viết trước khi gom repo ocr-rag-2-chat (15/12/2026). Đường dẫn đã đổi sang bố cục mới (`models/`, `src/`, `experiments/`); các nhắc tới `engine/SHA256SUMS`, `install-v100.sh` và gói bàn giao là lịch sử — hiện dùng `config/models.sha256` và `bin/install.sh`.

Trạng thái: **đã triển khai** (giai đoạn 0–4), quyết định của người dùng 2026-12-07: bật mặc định; auto-rotate
chạy trước và kết quả của nó là đầu vào của bước nắn; model cài đầy đủ trong engine, chạy ONNX trên CPU.
Kiểm tra web bằng mắt trên trình duyệt còn chờ người dùng. Nhánh: `server-v100`, đặt trên commit auto-rotate `6f8e980`.
Các điểm triển khai khác với bản plan ban đầu: mục 9.
Bổ sung 2026-12-08: **nắn 2 lượt** (bước [7], mục 3.2 và 6.5) cho ảnh lượt 1 còn sót cong cục bộ.
Bổ sung 2026-12-08: ngưỡng det OCR khối text **0.3** (MinerU gốc 0.5, mục 6.6) cho ảnh chụp mờ/bóng.
Module gốc và kết quả đánh giá độc lập: `experiments/dewarp/` (`docs/RESULTS.md`,
`docs/THRESHOLDS.md`).

## 1. Mục tiêu

Ảnh chụp đưa vào engine có thể vừa bị xoay 90°/180°/270° vừa bị cong. Engine phải:

1. Xoay thẳng trang (auto-rotate, đã có).
2. Nắn phẳng trang nếu đo được là cong và nắn có lợi (dewarp, mới).
3. Đưa thẳng ảnh đã sửa vào MinerU, không ghi ra file trung gian.
4. Lưu một bản đã sửa (`corrected.jpg`) trong kết quả job. Đây đúng là ảnh MinerU đã OCR, nên bbox trong
   `content_list.json` khớp với nó.

Ràng buộc (giữ nguyên từ yêu cầu ban đầu):

- Chỉ áp dụng cho ảnh chụp, và chỉ khi đo được độ cong. Bật/tắt được theo server và theo từng job.
- Không đụng PDF có text layer. Trang phẳng giữ nguyên.
- Chạy trên CPU (onnxruntime), không chiếm GPU.

Kết quả đánh giá độc lập (100 ảnh MDPBench VI, lượt R2b): ảnh cong +17.4 điểm Word F1 (67.6 → 85.0), 0 ảnh giảm
quá 2 điểm, 0/20 trang số bị đụng, TEDS +7.2.

**Ngoài phạm vi:** nắn trang của PDF scan (xem mục 8), sửa phối cảnh ảnh chụp màn hình, bắt ca kiểu slide_8 bằng
tín hiệu layout của MinerU.

## 2. Phát hiện khi đọc mã engine (ảnh hưởng thiết kế)

- **MinerU nhận ảnh dưới dạng PDF chứa JPEG.** `read_fn` → `images_bytes_to_pdf_bytes`: mở ảnh, áp EXIF, chuyển
  RGB, rồi `Image.save(format="PDF", resolution=200, quality=95, subsampling=0)`. MinerU dựng lại trang ở 200 dpi
  (cạnh dài tối đa 3500 px). Như vậy:
  - Pipeline hiện tại đã có đúng một lần nén JPEG q95. Ảnh nắn đi qua cùng bước này thì không mất thêm chất lượng
    so với ảnh không nắn.
  - Lượt R2b trong lab cũng đi đúng đường này (PNG đã nắn → server → JPEG q95 trong PDF), nên kết quả lab áp dụng
    được cho engine.
- **Không cần ghi PNG.** Đóng gói ảnh 2984×4096 vào PDF (JPEG q95) mất 0.13 s, so với 0.8–0.9 s khi ghi PNG ở module
  độc lập. Đây là phần làm tiêu chí tốc độ trượt trong lab.
- **Bản đã sửa không tốn thêm gì.** Đã kiểm: chuỗi JPEG nằm trong PDF giống hệt từng byte với
  `Image.save(format="JPEG", quality=95, subsampling=0)`. Mã hóa JPEG một lần, dùng bytes đó cho cả PDF đưa vào
  MinerU lẫn file `corrected.jpg`.
- **Dewarp cần ảnh đã thẳng.** Model dò chữ và UVDoc chỉ được đánh giá trên ảnh thẳng. Auto-rotate hiện sửa hướng
  bằng `/Rotate` trên PDF, nên dewarp không thấy được pixel đã xoay. Với ảnh cần sửa, engine phải xoay pixel trước
  rồi mới nắn (mục 3.1).
- **Thư viện:** engine venv đã có `onnxruntime 1.27.0`, `opencv-python 4.13`, `numpy 2.3.5`. Không thêm dependency
  lúc chạy. Riêng việc sinh `uvdoc_grid.onnx` cần gói `onnx`, mà engine venv chưa có (mục 3.6).

## 3. Thiết kế

### 3.1 Luồng xử lý

```
runtime.process / cli._run
  └─ prepare_input(snapshot, suffix, parse_method, orienter, dewarper, auto_rotate, dewarp)
       ├─ pdf_bytes = read_fn(snapshot)                        (không đổi)
       ├─ orient_pdf(...)  → quyết định hướng từng trang        (không đổi)
       ├─ if ảnh raster and dewarp and dewarper:               ← MỚI
       │     img = decode_like_mineru(snapshot)                (EXIF + RGB, đúng như read_fn)
       │     if rotated: img = img.rotate(d, expand=True)      (xoay pixel thay vì /Rotate)
       │     out, rep = dewarper.run(img)                      (cổng D → C → mất chữ → nắn → D′)
       │     img = out or img
       │     if rotated or out:
       │         jpeg = encode_jpeg_q95(img)                   (một lần mã hóa)
       │         pdf_bytes = jpeg_to_pdf(jpeg, 200 dpi)        (cùng tham số với read_fn)
       │         corrected = jpeg                              → lưu corrected.jpg
       └─ return pdf_bytes, orientation_report, dewarp_report, corrected
  └─ do_parse(pdf_bytes_list=[pdf_bytes], ...)                 (MinerU giữ nguyên)
  └─ manifest["dewarp"], manifest["corrected"], artifact corrected.jpg / corrected.pdf
```

Quy tắc:

| Đầu vào | Xoay | Nắn | Dữ liệu vào MinerU | Bản đã sửa |
|---|---|---|---|---|
| Ảnh, không cần xoay, không nắn | – | – | `read_fn` như cũ, **giống hệt từng byte** | không có |
| Ảnh, cần xoay và/hoặc nắn, `dewarp=on` | pixel | nếu qua cổng | PDF dựng từ JPEG đã sửa | `corrected.jpg` |
| Ảnh, cần xoay, `dewarp=off` | `/Rotate` như cũ | – | như bản hiện tại, **giống hệt từng byte** | `corrected.jpg` (xoay pixel, chỉ để lưu) |
| PDF scan (`classify=ocr`) | `/Rotate` như cũ | không (ngoài phạm vi) | như cũ | `corrected.pdf` nếu có trang xoay |
| PDF có text layer, Office, TXT | không | không | như cũ | không có |

- Auto-rotate bật nhưng trang bị gắn cờ `uncertain` hoặc `no_text`: không nắn, `skipped_reason="orientation_uncertain"`.
  Ảnh có thể đang nằm ngang mà model không chắc.
- Auto-rotate tắt: vẫn nắn, coi như người dùng đã bảo đảm ảnh thẳng.
- Nắn lỗi (onnxruntime, ảnh hỏng…): ghi `skipped_reason="error: …"`, xử lý tiếp như khi tắt. Không làm hỏng job.
- **Thay đổi duy nhất với hành vi hiện tại khi `dewarp=on`:** ảnh chỉ cần xoay (không nắn) chuyển từ `/Rotate`
  sang xoay pixel. Chất lượng tương đương (cùng một lần nén JPEG), nhưng không còn giống hệt từng byte. Giai đoạn 0
  kiểm F1 không đổi quá ±1 điểm trên 3 ảnh xoay đã đo.

### 3.2 Module `dewarp.py`

Chép từ lab sang `src/mineru_vietocr_engine/dewarp.py`, **không đổi thuật toán và ngưỡng**:

| Ngưỡng (khóa) | Giá trị | Ý nghĩa |
|---|---|---|
| `d_need` | 0.02 | D dưới mức này → `flat`, dừng |
| `c_min` | 15‰ | C dưới mức này → `not_curved`, dừng |
| `m_max` | 4 | nới lưới tối đa 4 ô để không mất chữ, không đủ → `content_loss` |
| `lost_char_frac` | 0.25 | vùng chữ bị coi là mất khi phần ngoài biên > `max(2, 0.25·độ dày²)` |
| `safety_margin` | 4 | luôn nới thêm 4 ô |
| `gain_tol` | 0.15 | D′ > D + 0.15 → `no_gain`, dùng ảnh gốc |
| `max_passes` | 2 | (bổ sung 2026-12-08) ảnh đã nắn được chạy lại đủ các cổng trên; còn cong thì nắn tiếp |
| `refine_safety_margin` | 1 | lề an toàn của lượt 2: lượt 1 đã giữ đủ chữ, lề 4 ô chỉ làm trang nhỏ đi |

- Thay đổi so với lab:
  - `Dewarper.run` nhận `PIL.Image` RGB hoặc mảng numpy, trả mảng; bỏ `dewarp_image(bytes)` (không cần trong engine).
  - Ngưỡng không mở qua biến môi trường. Muốn đổi ngưỡng phải đánh giá lại trên calib/test.
  - Import lười (numpy, cv2, onnxruntime), giống `orientation.py`, để `settings`/test nhẹ.
- Kích thước ảnh ra giữ `MAX_SIDE=4096` như lúc đánh giá (MinerU tự thu về 3500 khi dựng trang).

### 3.3 Bản đã sửa (`corrected.*`)

- **Ảnh:** `corrected.jpg`, JPEG q95, đúng từng byte với ảnh nằm trong PDF đưa vào MinerU.
- **PDF scan có trang xoay:** `corrected.pdf`, đúng là PDF đã thêm `/Rotate` đưa vào MinerU.
- Chỉ có khi thật sự có thay đổi. Ghi vào `artifacts` của manifest (sha256, size), tải qua
  `/v1/ocr/jobs/{id}/artifacts/corrected.jpg` như các artifact khác.
- File gốc người dùng tải lên giữ nguyên, không bị ghi đè.

### 3.4 Bổ sung vào `manifest.json`

```json
"dewarp": {
  "enabled": true,
  "grid_model_sha256": "125957d5469208fb2fe9b6b5b598d848a6b6b7522082edd6748840f120fa60db",
  "det_model_sha256": "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
  "thresholds": {"d_need": 0.02, "c_min": 15, "m_max": 4, "safety_margin": 4, "gain_tol": 0.15, "lost_char_frac": 0.25,
                 "max_passes": 2, "refine_safety_margin": 1},
  "skipped_reason": null,
  "seconds": 1.87,
  "pages": [{"page": 1, "applied": true, "reason": "dewarped", "d": 0.391, "c": 28.8, "d_after": 0.0,
             "margin": 4, "in_size": [3072, 4096], "out_size": [2984, 4096], "passes": 1,
             "refine": [{"reason": "flat", "d": 0.0, "c": null, "d_after": null, "margin": null}]}]
},
"corrected": {"artifact": "corrected.jpg", "rotated": 90, "dewarped": true}
```

- `skipped_reason`: `"disabled"`, `"not_image"` (PDF), `"office"`, `"text_passthrough"`, `"orientation_uncertain"`,
  `"error: …"`.
- `reason` của trang: `flat`, `not_curved`, `content_loss`, `no_gain`, `dewarped`.
- `corrected` là `null` khi không có thay đổi.
- `passes`, `refine` (bổ sung 2026-12-08): số lượt nắn đã áp dụng và kết quả từng lượt sau; `d_after`, `out_size`
  là của ảnh cuối cùng, `d`, `c`, `margin` là của lượt 1.

### 3.5 Cấu hình và API

| Mục | Giá trị |
|---|---|
| `OCR_ENGINE_DEWARP` | `on` (mặc định) / `off` |
| `OCR_ENGINE_DEWARP_THREADS` | 4 |
| `serve.sh --dewarp on|off`, `engine.sh run --dewarp on|off` | như `--auto-rotate` |
| Tham số theo job | `?dewarp=false`; đưa vào fingerprint idempotency (chỉ khi có truyền, như `auto_rotate`) |
| `store` | schema 3: cột `jobs.dewarp` (NULL = theo server), migrate bằng `ALTER TABLE ADD COLUMN` |
| `details()` | thêm `dewarp`, hai SHA model |

### 3.6 Model và đóng gói

| File | Nguồn | SHA-256 |
|---|---|---|
| `models/dewarp/uvdoc_grid.onnx` | sinh từ `PaddlePaddle/UVDoc_onnx` @ `3bcf535…` (SHA gốc `54cab30d…`) | `125957d5…a60db` |
| `models/dewarp/det.onnx` | `PaddlePaddle/PP-OCRv5_mobile_det_onnx` @ `e6f4fa85…` | `a4319856…e61d` |

- Giấy phép Apache-2.0 cả hai; bổ sung `THIRD_PARTY_NOTICES.md`.
- `bin/fetch-dewarp-models.sh`, theo mẫu `fetch-orientation-model.sh`:
  1. Tải hai file theo commit HF đã ghim, kiểm SHA.
  2. Sinh `uvdoc_grid.onnx` bằng `tools/make_grid_model.py` (cắt graph tại tensor `p2o.pd_op.add.41.0`) trong một
     venv tạm có `onnx==1.23.2` (bản đã cho đúng SHA), rồi kiểm SHA `125957d5…`. Xóa venv tạm.
  3. Chế độ offline: `DEWARP_MODELS_DIR=/path` chép sẵn hai file đã sinh (ví dụ từ thư mục `models/` của lab), vẫn kiểm SHA.
- `install-v100.sh` gọi script này. `doctor` kiểm file, SHA và chạy thử một lần.
- `models/` đã nằm ngoài git. **Không sửa `engine/SHA256SUMS`.**

### 3.7 Khởi động và warm-up

- `DocumentEngine.__init__` tạo `Dewarper` một lần (kiểm SHA khi nạp), kể cả khi mặc định server là `off`, để job
  vẫn bật được. Nếu `OCR_ENGINE_DEWARP=on` mà nạp lỗi → server không khởi động.
- `warmup()`: ảnh mẫu `examples/mineru_vi_test.png` phải ra `flat` (không bị nắn). Thêm một trang cong tổng hợp
  (ảnh mẫu uốn bằng `cv2.remap` theo hình sin) phải ra `dewarped` và D′ < D. Nếu giai đoạn 0 cho thấy trang tổng hợp
  không vượt cổng D, chỉ giữ kiểm tra `flat` cộng chạy thử UVDoc.
- RAM worker tăng khoảng 1.1 GB (đo peak RSS 1145 MB trong lab).

### 3.8 Web

- Khung "trang gốc": nếu job có `corrected.jpg`/`corrected.pdf` thì hiển thị bản đã sửa (khớp với ảnh khoanh vùng
  layout/span). Bỏ xoay tức thời `rotate_png` cho ảnh đã có bản sửa; PDF vẫn xoay theo manifest như hiện tại.
- Thông tin job: "· Đã nắn phẳng" cạnh "· Đã tự xoay 90°". Nút tải "Bản đã chỉnh sửa".
- Cache xem trước: khóa theo tên artifact.

## 4. Thời gian xử lý dự kiến (CPU, 4 luồng)

Tính từ số đo lab, bỏ phần PNG:

| Trường hợp | Các bước | Ước tính |
|---|---|---|
| Ảnh phẳng (`flat`) | giải mã ảnh ~0.15 + det 0.37 | ~0.5 s |
| Dừng ở `not_curved`/`content_loss` | + UVDoc 0.27 | ~0.8 s |
| Được nắn | + remap 0.65 + det lại 0.34 + JPEG/PDF 0.13 | ~1.9 s |

Cộng vào thời gian xử lý của job (worker chạy tuần tự, GPU rảnh trong lúc này). So với thời gian OCR một ảnh trên
V100 (vài giây đến vài chục giây), ảnh phẳng tăng khoảng 0.5 s.

## 5. Các giai đoạn triển khai

### Giai đoạn 0: kiểm tra trước (khoảng 0.5 ngày)

1. `jpeg_to_pdf` của mình cho PDF giống hệt `images_bytes_to_pdf_bytes` trên 20 ảnh phẳng (cùng pixel đầu vào).
2. Ảnh chỉ xoay: xoay pixel so với `/Rotate`, Word F1 trên exampaper_1, slide_11, financialreport_47 lệch ≤ 1 điểm.
3. `fetch-dewarp-models.sh` sinh lại đúng SHA `125957d5…` từ HF.
4. Trang cong tổng hợp cho warm-up có vượt cổng D không.

### Giai đoạn 1: module `dewarp.py` (khoảng 0.5 ngày)

- Chép và chỉnh như mục 3.2. Chuyển 15 test của lab sang `tests/test_dewarp.py`.
- **Xong khi:** test qua hết; chạy module mới trên 100 ảnh test cho cùng `reason`, D, C, D′ như `runs/gate-R2b-test.jsonl`.

### Giai đoạn 2: runtime, CLI, server, store (khoảng 1–1.5 ngày)

- `runtime.prepare_input` theo mục 3.1; ghi `dewarp`, `corrected`, artifact.
- `cli.py`: `--dewarp`, `doctor`. `settings.py`, `serve.py`, `worker.py`, `server.py`, `store.py` như mục 3.5.
- Test tích hợp (engine giả):
  - Ảnh cong: dữ liệu vào `do_parse` là PDF dựng từ ảnh nắn; `corrected.jpg` giống hệt JPEG trong PDF.
  - Ảnh xoay 90° và cong: xoay trước, nắn sau; manifest ghi cả hai.
  - Ảnh phẳng, `dewarp=off`, PDF text layer, Office: dữ liệu vào `do_parse` giống hệt từng byte bản hiện tại, không có `corrected`.
  - Hướng `uncertain`: không nắn, `skipped_reason="orientation_uncertain"`.
  - `Dewarper` lỗi: job vẫn `completed`, `skipped_reason` bắt đầu bằng `"error"`.
  - Idempotency: cùng file, khác `dewarp` → 409. Migrate `store` từ schema 2.

### Giai đoạn 3: web (khoảng 0.5 ngày)

- Như mục 3.8. **Xong khi:** ảnh cong + xoay hiển thị bản đã sửa khớp khung layout (bạn kiểm bằng mắt trên trình duyệt).

### Giai đoạn 4: đóng gói, tài liệu, đánh giá đầu-cuối (khoảng 1 ngày)

- Script tải model, `install-v100.sh`, `README.md`, `OPERATIONS.md`, `API.md`, `engine.env.example`.
- Chạy đánh giá mục 6.3, ghi kết quả vào `OPERATIONS.md` và mục 6.4 của plan này.

**Tổng: khoảng 3.5–4 ngày công.** Đề xuất mỗi giai đoạn một commit trên `server-v100` (chỉ commit/push khi bạn đồng ý).
Giai đoạn 4 cần dừng server đang chạy để đo trên GPU.

## 6. Kiểm thử và tiêu chí nghiệm thu

### 6.1 Test đơn vị

15 test của lab (cổng, hình học lưới, mất chữ, hợp đồng không raise, SHA, ảnh thật) + `jpeg_to_pdf` giống
`read_fn`, xoay pixel đúng chiều theo quy ước góc của `orientation.py`.

### 6.2 Test tích hợp

Như giai đoạn 2.

### 6.3 Đánh giá đầu-cuối (V100, CLI và server)

| Bộ dữ liệu | Chỉ tiêu |
|---|---|
| 100 ảnh test MDPBench VI, **ảnh gốc chưa xoay**, `auto_rotate=on`, `dewarp=on` | Word F1 từng nhóm khớp lab R2b ±1 điểm (B50 85.0, P29 81.5, D20 90.4); 0 ảnh giảm > 2 điểm so với R0; 0/20 trang số bị nắn |
| Cùng 100 ảnh, `dewarp=off` | `document.md` giống hệt từng byte với bản `6f8e980` |
| 17 ảnh thẳng + 6 PDF đã dùng cho auto-rotate (3 scan, 3 text layer) | PDF: giống hệt từng byte, `dewarp.skipped_reason="not_image"`; ảnh phẳng: giống hệt từng byte |
| 3 ảnh xoay (exampaper_1, slide_11, financialreport_47) | F1 ≥ kết quả auto-rotate − 1 điểm (72.1 / 84.0 / 23.1); financialreport_47 cong nên kỳ vọng tăng |
| `corrected.jpg` | Có đúng khi có thay đổi; vẽ bbox `content_list.json` lên ảnh khớp nội dung (kiểm bằng mắt 5 ảnh) |
| Thời gian | Ảnh phẳng tăng p95 ≤ 1.0 s; ảnh được nắn tăng p95 ≤ 3.0 s (dự kiến ~1.9 s) |
| Bộ nhớ | RSS worker tăng ≤ 1.5 GB |

### 6.4 Kết quả nghiệm thu

Đo trên Tesla V100 + CPU, 2026-12-07, qua server (mặc định `auto_rotate=on`, `dewarp=on`), 100 ảnh test MDPBench VI
gửi **nguyên bản chưa xoay** (`experiments/dewarp/scripts/run_e2e.sh`, `compare_e2e.py`):

| Tiêu chí | Kết quả | Đạt |
|---|---|---|
| Quyết định nắn từng ảnh giống module đã đánh giá (lab R2b) | 100/100 (B: 40 nắn, 7 flat, 2 content_loss, 1 no_gain; P: 2 nắn; D: 0 nắn) | ✅ |
| Word F1 50 ảnh cong | R0 67.6 → **85.0 (+17.4)**, bằng lab R2b (85.0) | ✅ |
| Word F1 29 ảnh chụp phẳng | 79.0 → 81.5 (+2.6), bằng lab | ✅ |
| 20 trang số | 90.4 → 90.4, 0 trang bị nắn | ✅ |
| Ảnh giảm > 2 điểm so với R0 | B: 0. P: 1 ảnh (slide_11 chụp màn hình, −2.4) **không bị nắn** (`flat`); chênh lệch do R0 của lab xoay bằng pixel còn engine xoay bằng `/Rotate` | ✅ (không do nắn) |
| TEDS 17 ảnh cong có bảng | 34.1 → 39.6 (+5.5; lab R2b 41.3) | ✅ |
| Ảnh vừa xoay vừa cong | 21 ảnh được auto-rotate xoay; 7 trong số đó được nắn sau khi xoay (exampaper_1, financialreport_47, slide_10, slide_9) | ✅ |
| `corrected.jpg` | có đúng ở mọi ảnh được xoay hoặc nắn, không có ở ảnh còn lại | ✅ |
| Thời gian bước nắn (gồm giải mã ảnh, mã hóa JPEG/PDF) | được nắn: p50 2.12 s, **p95 2.33 s**, max 2.38 s; phẳng/không cong: p50 0.65 s, **p95 0.94 s**, max 1.26 s; tổng 129 s trên 777 s thời gian job | ✅ (lab: 3.13 s, trượt) |
| Bộ nhớ | peak RSS worker 3.46 GB (MinerU + torch + 3 model ONNX) | ✅ |
| Test | 96 test đơn vị/tích hợp qua, gồm 3 test nắn dùng model thật (cũ: 66) | ✅ |

- Lệch F1 từng ảnh so với lab R2b nằm trong −5.8…+3.7 điểm (textbook_43 bend-in indoor −5.8, financialreport_47
  bend-out +3.7), trung bình theo nhóm bằng nhau. Nguyên nhân: lab nắn trên PNG đã xoay sẵn, engine nắn trên ảnh
  giải mã trực tiếp; pixel khác rất ít nhưng MinerU nhạy với khác biệt nhỏ ở vài ảnh.
- Kiểm tra web bằng mắt trên trình duyệt: chờ người dùng.

### 6.5 Nắn 2 lượt (2026-12-08)

**Vấn đề.** Xem lại 42 ảnh được nắn: UVDoc một lượt gỡ được độ cong lớn nhưng ở trang cong mạnh còn sót cong cục bộ
(lề gợn sóng, góc trang còn xéo). Đo lại trên ảnh đã nắn, 7 ảnh vẫn có C ≥ 15‰. Một nhóm khác (khoảng 5 ảnh:
academicpaper_18, financialreport_47 bend-out, textbook_25/26/27 outdoor) đã phẳng (C < 15‰) nhưng D′ vẫn 0.13–0.25
vì mờ, bóng, chữ nhỏ; nắn thêm không giúp được nhóm này (mục 8).

**Cách làm.** `dewarp.run_passes`: chạy lại toàn bộ [1]–[6] trên ảnh vừa nắn, ở chế độ `on`, với lề an toàn
`refine_safety_margin = 1` ô. Lượt 2 dừng ở cổng nào thì giữ ảnh lượt 1. Tối đa 2 lượt.

**Thử trên lab** (lượt 2 lề 4 ô, OCR qua engine): 7 ảnh được nắn lượt 2, Word F1 trung bình +2.9 điểm. Engine dùng
lề 1 ô cho kết quả ngang hoặc tốt hơn (textbook_27: 76.4 so với 79.6) và trang không bị nhỏ dần qua mỗi lượt.

**Nghiệm thu** (server, mặc định, 100 ảnh test gửi nguyên bản chưa xoay; `experiments/dewarp/scripts/compare_passes.py`,
lượt `E2E2` so với `E2E` ở mục 6.4):

| Tiêu chí | Kết quả |
|---|---|
| Quyết định lượt 1 | giống 100/100 |
| Lượt 2 | 42 ảnh được nắn: 6 nắn thêm lượt 2; 36 dừng ở cổng (24 `flat`, 12 `not_curved`), giữ ảnh lượt 1 |
| Ảnh không nắn lượt 2 (94) | Word F1 giống hệt từng ảnh (Δ = 0) |
| Word F1 50 ảnh cong | 85.0 → **85.4** (+0.4); 29 ảnh chụp phẳng 81.5 → 81.5; 20 trang số 90.4 → 90.4 |
| 6 ảnh nắn 2 lượt | 85.9 → **89.5** (+3.6): textbook_27 blur +7.8, slide_10 +5.9, exampaper_1 +5.0, financialreport_47 bend-in +3.8, magazine_34 +1.5, report_30 bend-out −2.1 |
| Ảnh giảm > 2 điểm so với 1 lượt | 1 (report_30 bend-out, 93.8 → 91.6); xem bằng mắt ảnh lượt 2 thẳng hơn, không mất chữ ở mép |
| TEDS 17 ảnh cong có bảng | 39.6 → 39.6 |
| Thời gian bước nắn | nắn 2 lượt: p50 2.09 → 3.38 s (p95 3.95 s); lượt 2 dừng ở cổng: p50 2.12 → 2.53 s; không nắn: không đổi |
| Tổng thời gian job 100 ảnh | 777 → 808 s (+4 %) |
| Test | 103 test đơn vị/tích hợp qua (thêm 7 test nhiều lượt) |

- report_30 bend-in: lượt 2 dừng ở `not_curved` vì C còn lại đúng sát ngưỡng (15.0‰, lab 15.01‰).
- Không thêm ngưỡng riêng để loại report_30 bend-out: D′ sau lượt 1 của nó (0.031) gần bằng exampaper_1 (0.038,
  +5.0 điểm), chỉ 7 ảnh thì không đủ để chọn ngưỡng.

### 6.6 Ngưỡng det OCR 0.3 cho ảnh mờ/bóng (2026-12-08)

**Vấn đề.** Nhóm ảnh đã phẳng nhưng vẫn khó đọc (mục 6.5) mất chữ vì det OCR của MinerU bỏ các dòng có điểm box
< `det_db_box_thresh` = 0.5 (đúng phần D đo). Thử khử bóng (chia nền) và cắt + phóng to vùng chữ trên 8 ảnh khó: không
tăng điểm. Hạ ngưỡng nhận dạng (`OcrConfidence.min_confidence` 0.5 → 0.3): không đổi gì.

**Cách làm.** Ngưỡng box của det OCR cho khối text: 0.5 → **0.3**, sửa trong bản MinerU đóng gói
(`mineru/backend/pipeline/model_init.py`, `TEXT_DET_DB_BOX_THRESH`), đổi được bằng `MINERU_OCR_DET_DB_BOX_THRESH`.
OCR bảng truyền 0.5 riêng nên không đổi. Ngưỡng nhị phân hoá DB là 0.3 nên 0.2 cho kết quả như 0.3.

**Kết quả** (server, nắn 2 lượt; lab `runs/OCR100-b3`, `runs/CLEAN-b3`, `scripts/compare_clean.py`):

| Tập | 0.5 | 0.3 |
|---|---|---|
| 8 ảnh khó (mờ, bóng, chữ nhỏ) | 84.7 | 87.1 |
| 50 ảnh cong (B) | 85.4 | **89.0** (9 ảnh tăng > 2 điểm, 0 ảnh giảm > 2; slide_8 → 100) |
| 29 ảnh chụp phẳng (P) | 81.5 | 82.1 |
| 20 trang số test (D) | 90.4 | 90.4 (giống hệt từng byte 20/20) |
| Precision B | 0.909 | 0.900 |
| 20 trang số calib | 90.04 | 90.02 (18/20 giống hệt; textbook_42 mất 2 từ, 91.3 → 90.7) |
| 10 PDF, 173 trang, ép OCR toàn trang; F1 so với lớp text | 88.73 | 88.73 (161/173 trang giống hệt; nhiều nhất −6/848 từ) |
| Thời gian job | | khoảng +2 % |

PDF có lớp text chạy `parse_method=auto` lấy chữ trực tiếp, không qua det OCR, nên không chịu ảnh hưởng.

## 7. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Nắn làm cắt chữ trên dữ liệu chưa gặp | Cổng mất chữ + lề an toàn 4 ô; tắt được theo job; theo dõi `dewarp.pages` trong manifest. Nên thử trên ảnh thật của bạn trước khi dùng rộng |
| Lề an toàn được chọn sau khi xem tập test | Đã ghi trong `THRESHOLDS.md`; đánh giá đầu-cuối chạy lại toàn bộ |
| Ảnh chỉ xoay đổi từ `/Rotate` sang xoay pixel | Kiểm ở giai đoạn 0; nếu F1 lệch > 1 điểm thì giữ `/Rotate` cho ảnh không nắn |
| `onnx` khác phiên bản sinh grid model khác SHA | Ghim `onnx==1.23.2` trong venv tạm; chế độ offline chép file có sẵn |
| Worker tốn thêm ~1.1 GB RAM và ~2 s CPU mỗi ảnh cong | Chấp nhận; tắt bằng `OCR_ENGINE_DEWARP=off` nếu máy thiếu RAM |
| Ảnh vừa nghiêng phối cảnh vừa cong | UVDoc xử lý được một phần; phối cảnh thuần không được nắn (`not_curved`) |
| Lượt 2 lề 1 ô cắt chữ ở mép | Lượt 2 vẫn qua cổng mất chữ [3] (lề tối thiểu + 1 ô); đã xem bằng mắt các ảnh nắn 2 lượt |
| Ngưỡng det 0.3 nhận thêm box rác (nền, hoa văn) | Precision B chỉ giảm 0.909 → 0.900; trang sạch gần như không đổi (mục 6.6); quay về bằng `MINERU_OCR_DET_DB_BOX_THRESH=0.5` |
| Lượt 2 làm giảm điểm ảnh đã tốt | 1/6 ảnh giảm 2.1 điểm trên tập test; theo dõi `refine` trong manifest; muốn bỏ thì đặt `Thresholds.max_passes = 1` (hằng số trong mã, không có biến môi trường) |

## 8. Việc sau (không thuộc plan này)

1. Nắn trang của PDF scan (sách scan bị cong gáy): dựng trang ở 200 dpi, nắn, thay trang bằng ảnh. Cần bộ đánh giá
   riêng vì chưa đo.
2. Ca kiểu slide_8 (D = 0 nhưng MinerU không ra chữ): dùng tín hiệu layout của MinerU, ước lợi thêm khoảng 2.8 điểm trên B50.
3. Chạy dò chữ/nắn của job sau trong lúc GPU xử lý job trước (pipelining) nếu thời gian chờ thành vấn đề.
4. Ảnh đã phẳng nhưng vẫn khó đọc (mờ, bóng đổ, chụp xa chữ nhỏ; mục 6.5): đã hạ `det_db_box_thresh` xuống 0.3
   (mục 6.6). Khử bóng đơn giản và cắt + phóng to không giúp; còn lại: khử bóng bằng model (ví dụ DocRes ONNX),
   độ phân giải det cho ảnh chụp.

## 9. Sai khác so với plan khi triển khai

| Mục | Plan | Đã làm | Lý do |
|---|---|---|---|
| 3.1 ảnh chỉ bị xoay, `dewarp=on` | chuyển sang xoay pixel | **giữ `/Rotate` như bản auto-rotate** (giống hệt từng byte); `corrected.jpg` dựng riêng từ pixel đã xoay, chỉ để lưu | Đầu vào MinerU chỉ đổi khi ảnh thật sự được nắn; bỏ được rủi ro F1 lệch trên ảnh chỉ xoay, nên giai đoạn 0 không cần đo mục 2 |
| 3.4 `manifest.corrected` | `{"artifact", "rotated", "dewarped"}` | `{"artifact", "rotated_pages": [...], "dewarped_pages": [...]}` | Dùng chung cho PDF nhiều trang |
| 3.4 `skipped_reason` | không nói tới lỗi auto-rotate | auto-rotate lỗi cũng tính là `orientation_uncertain` | Không biết hướng trang thì không nắn |
| 3.7 warm-up | trang uốn hình sin, biên độ chưa chọn | `dewarp.bend(amplitude=0.35)` | Ảnh mẫu là dải 5 dòng 1400×500: biên độ ≤ 0.2 vẫn ra `flat`, 0.3 ra `dewarped` (D 0.25 → 0) |
| 3.2 module | đổi `Dewarper.run` nhận PIL | `Dewarper.run` giữ nguyên (BGR), thêm `dewarp_pil()` bọc ngoài; bỏ `decode`/`dewarp_image` của lab | Giữ nguyên thuật toán đã đánh giá |
| 3.6 cài model | — | đã chạy cả hai đường: offline (`DEWARP_MODELS_DIR`) và online (HF + venv tạm `onnx==1.23.2`): SHA `125957d5…` khớp | |
| 6.3 `dewarp=off` giống hệt từng byte | chạy lại GPU trên 100 ảnh | kiểm bằng test: đầu vào `do_parse` giống hệt bản cũ khi tắt, khi ảnh phẳng, với PDF/Office/TXT (`test_engine_server.py`) | MinerU xác định; đầu vào giống hệt thì kết quả giống hệt |
| det OCR khối text | giữ MinerU (0.5) | `det_db_box_thresh` 0.3 (bổ sung 2026-12-08, mục 6.6) | Giữ được dòng chữ mờ/bóng; trang sạch gần như không đổi |
| 3.2 số lượt nắn | một lượt | tối đa 2 lượt (bổ sung 2026-12-08, mục 6.5) | UVDoc một lượt để sót cong cục bộ ở trang cong mạnh |
