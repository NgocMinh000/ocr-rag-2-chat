# API contract v1

**Không yêu cầu token hoặc đăng nhập**, theo cấu hình được người dùng chọn.
Chỉ triển khai trong localhost/mạng nội bộ tin cậy; không có tenant/user ACL.
Readiness chỉ trả ready/unavailable.
OpenAPI tại `/openapi.json`; `/docs` dùng CDN nên cần mạng cho giao diện Swagger,
engine/web-demo vẫn hoạt động offline. Đây là document API, không chat completion.

## Upload

`POST /v1/ocr/jobs?filename=file.pdf&document_id=123&parse_method=auto&inspection=false`

Body **binary nguyên file**, Content-Type application/octet-stream; không JSON,
không multipart và không URL/MinIO key. `Idempotency-Key` bắt buộc 1–200 ASCII
không khoảng trắng. Cùng key/file/options trả job cũ HTTP 200, khác payload 409.
HTTP 202 và Location/status_url/result_url khi tạo mới. Khi upload timeout hoặc
mất phản hồi, gửi lại cùng key; không tạo key mới tùy tiện. filename/document_id
được dùng như metadata, không làm đường dẫn trên server.

`parse_method`: auto hoặc ocr. Mặc định PDF auto; ảnh luôn ocr. DOCX/PPTX/XLSX
luôn Office native; TXT UTF-8/BOM passthrough NFC/newline. Table/formula bật,
lang vi/checkpoint cố định; caller không đổi model. `inspection=true` lưu
layout/span PDF và crop/index phục vụ đối chiếu; mặc định API false, web true.
Inspection không thay output/thuật toán OCR, giới hạn crop 1.000 ảnh / 64 MiB.

`auto_rotate=true|false` (tùy chọn): tự phát hiện trang bị xoay 90°/180°/270° và xoay thẳng
trước OCR. Bỏ trống thì theo cấu hình server (`OCR_ENGINE_AUTO_ROTATE`, mặc định bật).
Chỉ áp dụng cho trang đi qua OCR: ảnh, PDF ở `parse_method=ocr`, PDF scan ở `auto`.
PDF có text layer, DOCX/PPTX/XLSX và TXT không bị đụng tới. Khi truyền, tham số nằm trong
fingerprint idempotency: cùng key nhưng khác `auto_rotate` trả 409.

`dewarp=true|false` (tùy chọn): nắn phẳng ảnh chụp trang giấy bị cong, chạy **sau** bước tự xoay
(ảnh đã thẳng mới được nắn). Bỏ trống thì theo cấu hình server (`OCR_ENGINE_DEWARP`, mặc định bật).
Chỉ áp dụng cho ảnh (PNG/JPEG/…); PDF, DOCX/PPTX/XLSX và TXT không bị đụng tới. Ảnh chỉ được nắn khi
đo được trang cong và nắn có lợi; ảnh phẳng giữ nguyên từng byte. Tham số nằm trong fingerprint
idempotency như `auto_rotate`.

`index=true|false` (tùy chọn): sau khi OCR xong, chia chunk, embedding BGE-M3 và ghi vào Qdrant. Bỏ trống thì
theo cấu hình server (`OCR_ENGINE_INDEX`, mặc định bật). Tham số nằm trong fingerprint idempotency.

### Gửi file có sẵn trên server

`POST /v1/ocr/jobs/from-server?path=/abs/path/file.pdf&document_id=…&filename=Tên hiển thị.pdf&index=true`

Không có body: Service 1 tự đọc file ở `path`, file phải nằm trong `OCR_ENGINE_SERVER_FILE_ROOTS` (cờ
`--server-files`; ngoài thư mục đó trả 403). Các tham số khác và `Idempotency-Key` như upload thường.
`filename` (tùy chọn) là tên hiển thị lưu vào job và payload Qdrant, mặc định tên file trên đĩa; đuôi phải trùng
đuôi file trên đĩa (khác → 400). mini_backend dùng route này: file lưu theo `document_id`, tên gốc đi qua
`filename`. Web demo dùng bản cũ `/api/jobs/from-server` (cùng xử lý).

Hỗ trợ PDF, PNG/JPEG/JPG/JP2/WebP/GIF/BMP/TIFF/TIF, DOCX/PPTX/XLSX, TXT.
Không DOC/PPT/XLS/RTF/ODT; không Office conversion qua LibreOffice.
Giới hạn: 250 MiB, PDF 200 trang, ảnh 80 megapixel, ảnh nhiều frame bị từ chối.
Office ZIP tối đa 10.000 entry, giải nén 1 GiB, ratio 1000, không encrypted.
Không OCR lại ảnh nhúng Office. Input hỏng được nhận job rồi fail INVALID_INPUT
hoặc ENGINE_ERROR; quá dung lượng/extension bị từ chối ngay.

## Truy vấn và hủy

- `GET /v1/models`: model/capabilities cố định.
- `GET /v1/ocr/jobs?limit=100&offset=0`: lịch sử engine (không tenant).
- `GET /v1/ocr/jobs/{id}`: trạng thái, metadata, attempt/error, manifest khi completed.
- `POST /v1/ocr/jobs/{id}/cancel`: queued mới hủy được; processing/storing/completed
  trả 409. Cancel lặp lại canceled trả 200. Không giết GPU giữa OCR.
- `GET /v1/ocr/jobs/{id}/log`: 16 KB log cuối.
- `POST /v1/ocr/jobs/{id}/index`: index (lại) vào Qdrant, trả 202. Job đã xong: vào hàng đợi index; job
  chưa xong: index khi hoàn tất (kể cả khi đã gửi `index=false`); job failed/canceled: 409.

Job có thêm `index_requested` (giá trị `index` lúc gửi, `null` = theo server), `index_state` và `index_info`.
`index_state`: `null` (chưa completed) → `pending` → `indexing` → `indexed` | `failed`, hoặc `skipped`
(không yêu cầu index), hoặc `deleted` (chunk đã bị xóa bằng `DELETE /v1/documents/{document_id}`). `index_info` khi indexed: `points`, `pages` (số trang của tài liệu), `collection`, `embed_model`, `policy`,
`token_counter`, `embed_seconds`, `seconds`; khi failed: `error`. Lỗi index không đổi `status` của job.

## Xóa tài liệu khỏi chỉ mục

`DELETE /v1/documents/{document_id}` xóa mọi chunk của `document_id` khỏi Qdrant. Job, file input và kết quả OCR
giữ nguyên (service không tự xóa dữ liệu job); các job `completed` của tài liệu chuyển `index_state=deleted`, và
`POST /v1/ocr/jobs/{id}/index` index lại được. Trả:

```json
{"document_id": "6f1c…", "deleted_points": 58, "jobs": 1, "jobs_marked": 1}
```

404 khi không có job nào mang `document_id` đó và Qdrant cũng không có chunk của nó (chunk index bằng CLI, không có
job, vẫn xóa được). 409 khi còn job của tài liệu đang `queued`/`processing`/`storing` hoặc đang chờ/đang index
(`pending`/`indexing`): index chạy sau lúc xóa sẽ ghi chunk trở lại, nên gọi lại khi xong. 503 khi Qdrant không
trả lời; khi đó không có gì bị đánh dấu. Gọi lại khi đã xóa trả `deleted_points: 0`.

## Tìm kiếm

`POST /v1/search` với JSON `{"query": "...", "limit": 10, "mode": "hybrid", "document_ids": null}`.
`limit` 1–50; `mode`: `hybrid` (dense + sparse, gộp Reciprocal Rank Fusion), `dense` (ngữ nghĩa), `sparse`
(trọng số từ của BGE-M3); `document_ids` giới hạn trong các tài liệu đó (tối đa 100). Câu hỏi được chuẩn
hóa như văn bản (NFC, dấu thanh oa/oe/uy) trước khi embed. Trả:

```json
{"query": "...", "mode": "hybrid", "took_ms": 120.4,
 "results": [{"id": "…", "score": 0.75, "document_id": "ctu_6782", "job_id": "…", "filename": "ctu_6782.pdf",
              "unit_id": "…", "kind": "text", "text": "…", "page": 4, "bbox": [x0, y0, x1, y1],
              "page_width": 595, "page_height": 842, "section_path": ["3. KẾT QUẢ VÀ THẢO LUẬN"],
              "page_headers": ["Tạp chí Khoa học Đại học Cần Thơ"], "chunk_index": 0, "chunk_count": 1,
              "low_quality": false}]}
```

`page` đếm từ 0; `bbox` theo cùng hệ tọa độ với chunk (`GET /api/jobs/{id}/chunks`). Điểm hybrid là điểm RRF,
chỉ dùng để xếp hạng, không so được giữa các mode. `page_headers` là header của trang (không được embed, chunk
index trước 18/12/2026 không có trường này cho tới khi index lại). 503 khi model BGE-M3 hoặc Qdrant không sẵn
sàng; 422 khi tham số sai; 404 khi server chạy với `OCR_ENGINE_SEARCH=off` (tìm kiếm do service qa đảm nhận,
xem [SERVICES.md](SERVICES.md)). Một `document_id` chỉ giữ chunk của lần index gần nhất (OCR lại cùng `document_id` sẽ thay).

Trạng thái: queued → processing → storing → completed; lỗi → failed;
queued → canceled. `storing` chỉ hoàn thiện file output cục bộ, không upload hệ
thống lưu trữ. Worker chết/OOM được khởi động lại và retry **một lần**, có thể
thấy processing → queued. Timeout 60 phút fail JOB_TIMEOUT, không retry vô hạn.
Client polling 2–5 giây; không có page progress hoặc completion webhook/event.

## Kết quả

`GET /v1/ocr/jobs/{id}/result` trả 409 khi chưa completed. Response schema_version=1:
job_id/document_id/processor/status, markdown, content_list, manifest,
manifest_sha256, manifest_url và artifacts[{name,size,sha256,url}].
URL **tương đối**; client ghép với base URL engine đã cấu hình, không cần Bearer.
`include_content=false` chỉ lấy manifest/artifact metadata; dùng cho kết quả lớn
(inline markdown+content_list giới hạn 32 MiB; quá trả 413).

`GET /v1/ocr/jobs/{id}/artifacts/{name}?download=true` cho tên trong manifest:
document.md, content_list.json, content_list_v2.json nếu MinerU tạo, images/*,
inspection/* nếu bật, manifest.json. Không cho arbitrary filesystem path.
Manifest chứa source SHA256, processor, parse_method thực tế, checkpoint SHA,
MinerU/VietOCR/Torch, GPU worker PID/model_instance_id, thời gian và SHA/size từng
artifact. Manifest upload/download không tự lưu vào hệ thống khác; caller tự xử lý.

`manifest.orientation` ghi lại việc tự xoay:

```json
"orientation": {
  "enabled": true, "model": "PP-LCNet_x1_0_doc_ori", "model_sha256": "af9a0a4f…",
  "strategy": "tiles8+center", "min_confidence": 0.6, "min_margin": 0.3,
  "skipped_reason": null, "checked_pages": 1, "seconds": 0.07,
  "pages": [{"page": 1, "rotated": 180, "confidence": 0.91,
             "probs": {"0": 0.02, "90": 0.03, "180": 0.91, "270": 0.04}, "warning": null}]
}
```

- `rotated`: số độ trang đã được xoay ngược chiều kim đồng hồ trước OCR. Bbox trong
  `content_list.json` và `layout.pdf`/`span.pdf` tính theo trang **đã xoay**. File gốc giữ nguyên.
- `pages` chỉ liệt kê trang có `rotated ≠ 0` hoặc có `warning`. `warning="uncertain"`: model không
  đủ chắc chắn nên giữ nguyên hướng gốc. `warning="no_text"`: trang trắng.
- `skipped_reason`: `null` (đã dò), `"disabled"`, `"text_layer"` (PDF có text layer ở `auto`),
  `"office"`, `"text_passthrough"`, hoặc `"error: …"`. Lỗi khi dò hướng không làm hỏng job:
  tài liệu được xử lý như khi tắt tính năng.

`manifest.dewarp` ghi lại việc nắn phẳng, `manifest.corrected` mô tả bản đã sửa:

```json
"dewarp": {
  "enabled": true, "grid_model_sha256": "125957d5…", "det_model_sha256": "a4319856…",
  "thresholds": {"d_need": 0.02, "c_min": 15.0, "m_max": 4, "safety_margin": 4, "gain_tol": 0.15, "lost_char_frac": 0.25,
                 "max_passes": 2, "refine_safety_margin": 1},
  "skipped_reason": null, "seconds": 3.38,
  "pages": [{"page": 1, "applied": true, "reason": "dewarped", "d": 0.391, "c": 28.8, "d_after": 0.001,
             "margin": 4, "in_size": [3072, 4096], "out_size": [2984, 4096], "passes": 2,
             "refine": [{"reason": "dewarped", "d": 0.04, "c": 20.9, "d_after": 0.001, "margin": 1}],
             "seconds": 3.1}]
},
"corrected": {"artifact": "corrected.jpg", "rotated_pages": [], "dewarped_pages": [1]}
```

- `reason`: `dewarped` (đã nắn), `flat` (MinerU không bỏ sót chữ, không cần nắn), `not_curved` (trang
  không cong, ví dụ chỉ chụp nghiêng), `content_loss` (nắn có thể cắt mất chữ ở mép), `no_gain` (ảnh nắn
  không tốt hơn). `d`/`d_after`: tỉ lệ chữ bị bỏ sót trước khi nắn / trên ảnh cuối cùng; `c`: độ cong (‰).
- `passes`: số lượt nắn đã áp dụng (0, 1 hoặc 2). Ảnh đã nắn được kiểm lại một lượt nữa với đủ các cổng; còn
  cong (C ≥ 15‰) thì nắn tiếp. `refine`: kết quả từng lượt sau (`reason` như trên); lượt 2 dừng ở cổng thì giữ
  ảnh lượt 1. `d`, `c`, `margin` của trang là của lượt 1.
- `skipped_reason`: `null`, `"disabled"`, `"not_image"`, `"office"`, `"text_passthrough"`,
  `"orientation_uncertain"` (không chắc hướng trang nên không nắn), hoặc `"error: …"`. Lỗi khi nắn
  không làm hỏng job: ảnh được xử lý như khi tắt tính năng.
- `corrected`: có khi trang được xoay và/hoặc nắn, `null` nếu không đổi gì. Ảnh: `corrected.jpg` (JPEG q95);
  nếu trang được nắn thì đây đúng từng byte là ảnh MinerU đã OCR, nên bbox trong `content_list.json` khớp
  với nó. PDF scan có trang bị xoay: `corrected.pdf` (đúng PDF đã đưa vào MinerU). Tải như mọi artifact.

Kiểm tra SHA256/size sau tải artifact. Manifest là completion marker, không có
manifest “completed” cho OCR lỗi. Kết quả UTF-8 NFC; giữ cấu trúc nội dung MinerU,
không sửa dấu tiếng Việt bằng heuristic.

## HTTP / error_code

400 metadata/key/method/empty sai; 403 Origin sai;
409 idempotency conflict/cancel conflict/result chưa xong;
413 input hoặc inline output quá lớn; 415 extension không hỗ trợ;
429 pending ≥32 hoặc ≥4 upload đồng thời; 503 warmup/worker chưa ready;
507 đĩa trống <2 GiB; 408 upload >300 giây. 404 job/artifact không tồn tại.
Lỗi job: INVALID_INPUT, SOURCE_CHANGED (checksum input đổi), GPU_OOM,
ENGINE_ERROR, WORKER_LOST, JOB_TIMEOUT. Không retry lỗi input; lỗi GPU/process
tối đa hai attempts tổng cộng. Nếu server restart, query cùng job_id trên cùng
data directory; không mất queue/idempotency khi khởi động lại.
