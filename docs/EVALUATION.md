# Đánh giá chất lượng và tốc độ

Công cụ ở `tools/eval/`, chạy bằng `.venv` từ thư mục gốc repo. Dữ liệu thử nằm trong `data/` (ngoài git).
Không chạy OCR bằng CLI khi server đang dùng GPU.

| Công cụ | Việc |
|---|---|
| `run_ocr_batch.sh IN OUT` | OCR từng file trong `IN` bằng CLI (`--parse-method ocr --debug`), bỏ qua file đã xong |
| `eval_gt.py --gt GT --units DIR` | So văn bản thân bài của chunk với ground truth MDPBench: CER, CER bỏ dấu, F1 từ |
| `make_viewer.py` | Trang HTML đối chiếu ảnh trang, khung chunk, văn bản thô và sau chuẩn hóa (+ CER/F1 nếu có GT) |
| `profile_ocr.py` | Thời gian từng bước OCR với model đã nạp sẵn (giống GPU worker) |

Ví dụ trên 10 trang mẫu:

```bash
tools/eval/run_ocr_batch.sh data/samples/viedoc data/runs/viedoc/ocr
.venv/bin/python -m ocr_chunking data/runs/viedoc/ocr/*/ --out data/runs/viedoc/chunks
.venv/bin/python tools/eval/eval_gt.py --gt data/samples/viedoc/mdpvi_gt.json --units data/runs/viedoc/chunks
.venv/bin/python tools/eval/make_viewer.py data/runs/viedoc/ocr/*/ --units data/runs/viedoc/chunks \
    --dest data/runs/viedoc/viewer --src-dir data/samples/viedoc --gt data/samples/viedoc/mdpvi_gt.json
python3 -m http.server -d data/runs/viedoc/viewer 8000
```

CER tính trên chuỗi đã chuẩn hóa, gộp khoảng trắng; thứ tự đọc khác đáp án cũng làm CER tăng, nên CER là cận
trên của lỗi nhận dạng. F1 từ (so túi từ) ít phụ thuộc thứ tự đọc hơn. Không tính bảng và header/footer.

## Dữ liệu mẫu (`data/samples/`)

| Thư mục | Nội dung |
|---|---|
| `viedoc/` | 10 ảnh trang digital tiếng Việt từ VieDocOCR-Benchmark (tập `mdpvi`, nguồn MDPBench, Apache-2.0): bài báo, sách, đề thi, báo cáo tài chính, slide, sách giáo khoa; `mdpvi_gt.json` là ground truth dạng OmniDocBench |
| `fulldoc/` | `ctu_6782.pdf`: bài báo 11 trang của Tạp chí Khoa học ĐH Cần Thơ; `ctu_6782.textlayer.json` (lớp chữ gốc của PDF, dùng làm đáp án) và `ctu_6782.pagesizes.json` |

## Kết quả (V100, 10–15/12/2026, chunk `ocr-chunk-v2`)

10 trang digital (OCR ép `ocr`), chấm bằng `eval_gt.py`:

| Trang | Ký tự GT | CER | F1 từ |
|---|---:|---:|---:|
| vi_academicpaper_17 | 2775 | 29.8% | 97.8% |
| vi_academicpaper_21 | 2246 | 1.0% | 97.9% |
| vi_book_49 | 843 | 10.8% | 93.1% |
| vi_exampaper_0 | 850 | 12.9% | 93.3% |
| vi_exampaper_3 | 1296 | 45.1% | 83.8% |
| vi_slide_11 | 403 | 16.1% | 89.0% |
| vi_slide_35 | 1094 | 6.1% | 96.7% |
| vi_textbook_38 | 1889 | 19.4% | 91.2% |
| vi_textbook_42 | 848 | 19.9% | 91.9% |
| **Trung bình theo ký tự** | 12244 | 18.8% | **93.9%** |

`vi_financialreport_46` không đo: chữ của trang nằm trong bảng. CER cao của `academicpaper_17` chủ yếu do thứ tự
đọc khác đáp án (F1 từ vẫn 97.8%); `exampaper_3` thấp cả hai chỉ số.

PDF thật 11 trang (`ctu_6782.pdf`, OCR ép `ocr`, so với lớp chữ của PDF): F1 từ 94.9%, CER 10.4%.

Thời gian (`profile_ocr.py`, lượt 2 khi model đã nạp, 10 trang): trung bình 7.1 s/trang (4.1–12.5 s).
Nạp model 16 s, warm-up 59 s (một lần khi khởi động server). Phần lớn thời gian là VietOCR:

| Bước | Trung bình (s/trang) |
|---|---:|
| Xoay trang + nắn phẳng (CPU) | 0.88 |
| Render trang thành ảnh | 0.40 |
| Layout (PP-DocLayout) | 0.14 |
| Nhận dạng công thức | 0.15 |
| Bảng (phân loại, hướng, cấu trúc) | 0.06 |
| Phát hiện dòng chữ (det) | 0.36 |
| **VietOCR nhận dạng dòng** | **4.54** |
| Dựng middle.json | 0.06 |

Số liệu cũ hơn: tự xoay trang và nắn phẳng ở [design/AUTO_ROTATE.md](design/AUTO_ROTATE.md),
[design/DEWARP.md](design/DEWARP.md); so sánh VietOCR với recognizer gốc ở
[design/VIETOCR_INTEGRATION.md](design/VIETOCR_INTEGRATION.md) và [results/](results/).
