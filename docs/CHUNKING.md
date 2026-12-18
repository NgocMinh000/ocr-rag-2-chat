# Chuẩn hóa và chia chunk (`ocr-chunk-v2`)

Mã: `src/ocr_chunking/normalize.py` — bản duy nhất, dùng chung cho CLI, server (tab Chunk của web,
`GET /api/jobs/{id}/chunks`) và công cụ đánh giá `tools/eval`.

```bash
.venv/bin/python -m ocr_chunking <thư mục kết quả engine>... --out <thư mục> [--tokenizer tokenizer.json]
```

Đầu vào là `content_list.json` (không phải `document.md`): cùng nội dung nhưng còn trang, bbox, loại khối
và header/footer. `manifest.json` cho `sourceKey` (sha256 file gốc); `debug/middle.json` (CLI chạy với
`--debug`) cho kích thước trang, thiếu thì bbox giữ thang 0–1000. Server không lưu `debug/`, nên chunk của
server luôn ở thang 0–1000 và web đặt khung theo phần trăm.

Đầu ra mỗi tài liệu: `document.normalized.md`, `units.jsonl`, `report.json`. Server trả cùng các unit trong
JSON, không ghi file.

Token đếm bằng tokenizer **BGE-M3** (`tokenizer.json`: `--tokenizer`, biến `OCR_ENGINE_CHUNK_TOKENIZER` cho
server, `NORMALIZE_TOKENIZER` cho CLI, hoặc tự tìm trong `$HF_HOME/hub/models--BAAI--bge-m3`). Thiếu tokenizer
thì ước lượng số từ × 1.6; `tokenCounter` trong kết quả ghi rõ cách đếm.

## Quy tắc chuẩn hóa văn bản

- Unicode NFC, bỏ ký tự điều khiển/zero-width, NBSP → space.
- Thống nhất vị trí dấu thanh vần mở `oa/oe/uy` về kiểu truyền thống (`hoà→hòa`, `khoẻ→khỏe`, `thuý→thúy`;
  giữ `quý`, `hoàng`), như `underthesea.text_normalize`. Câu truy vấn khi tìm kiếm cũng phải qua cùng bước này.
- Bỏ escape markdown (`\-` → `-`), nối ngắt dòng cứng trong khối, gộp khoảng trắng,
  bỏ khoảng trắng trước dấu câu đóng / sau dấu mở. Không chèn khoảng trắng (giữ số `10.785.161.656`).
- LaTeX giữ nguyên, chỉ nén khoảng trắng và bỏ `\left`/`\right`.
- Bảng HTML → lưới (xử lý rowspan/colspan) → mỗi hàng `Tiêu đề: giá trị; ...`;
  bảng ngang ≤3 hàng (bảng biến thiên) dùng cột đầu làm nhãn.
- Header/footer/số trang: không thành unit; header được giữ trong `metadata.pageHeaders`.
- Không sửa lỗi nhận dạng (`?` là ký tự VietOCR không nhận được) — chỉ đếm trong `quality`.

## Quy tắc chia unit (`ocr-chunk-v2`)

- Đơn vị gốc là layout block; tiêu đề gắn vào khối ngay sau (cùng trang).
- Cấp tiêu đề suy từ số mục (`3.1.` → cấp 2) → `metadata.sectionPath`.
- Khối < 40 token gộp với khối liền kề **cùng trang, cùng cột, cùng `sectionPath`**.
- Khối > 380 token cắt theo câu, overlap 1 câu; không cắt sau `3.1.`, `TP.`.
- Bảng chia theo nhóm hàng, mỗi chunk lặp lại caption (hoặc tên mục).
- Bỏ unit ≤ 3 từ mà không có chữ, như số lẻ (ghi vào `report.json:skippedUnits`).
- Bỏ unit trùng `contentHash` trong cùng tài liệu.
- MinerU nối đoạn văn chạy sang cột sau vào khối trước và để lại khối rỗng có bbox: bbox đó được gắn vào
  unit của khối trước (`metadata.bboxes`, `metadata.continuationBlocks`); `bbox` chính vẫn là hộp của khối gốc.

## Schema unit

| Trường | Ghi chú |
| --- | --- |
| `unitId` | uuid5(`sourceKey:ocr:page:blockIdx[+...]:chunk`) — deterministic |
| `text` | văn bản hiển thị |
| `embedText` | văn bản đưa vào model = `sectionPath` (2 cấp cuối) + `text` |
| `pageIndex`, `pageWidth`, `pageHeight`, `bbox`, `coordinateSystem=pixel` | bbox trên **ảnh đã nắn** (`corrected.jpg`), tỉ lệ theo kích thước trang |
| `kind` | `text`, `title`, `table`, `equation`, `image_caption`, `chart_caption` |
| `readingOrder`, `chunkIndex`, `chunkCount`, `parentBlockId`, `contentHash` | |
| `metadata` | `sectionPath`, `pageHeaders`, `blockIndices`, `bboxes`, `tokens` (`text`, `embed`, `counter`), `quality`, `lowQuality`, `engine`, `policy` |

## Vấn đề còn mở

- Trang thưa chữ (slide, trang sách giáo khoa có nhiều hình) vẫn ra chunk rất ngắn (dưới 40 token) vì không
  có khối cùng mục/cùng cột để gộp, ví dụ `vi_slide_11`, `vi_textbook_42`. Quyết định 18/12/2026: **giữ nguyên**
  quy tắc. Trên 11 tài liệu mẫu, 20/29 chunk ngắn thuộc riêng `vi_textbook_42` (chữ rời của sách tập đánh vần, gộp
  cũng không thành câu); phần còn lại (8,5% số chunk) là nội dung đứng riêng. Service qa gộp chunk liền kề khi
  dựng prompt (xem [SERVICES.md](SERVICES.md) mục 6).
- Công thức hóa học/ký hiệu lạ VietOCR không nhận được thành `?` (ví dụ DPPH); chỉ được đếm trong `quality`.
- Chunk từ server dùng thang bbox 0–1000 vì job server không giữ `debug/middle.json`.
