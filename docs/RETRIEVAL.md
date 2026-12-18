# Embedding và tìm kiếm

Chunk của mỗi job OCR được embedding bằng BGE-M3 và lưu vào Qdrant, để tìm đoạn liên quan tới một câu hỏi
(bước truy hồi của RAG). Mã ở `src/ocr_index/`.

## Thành phần

| Thành phần | Chọn | Lý do |
|---|---|---|
| Model | `BAAI/bge-m3` commit `5617a9f`, `models/bge-m3` | Đa ngôn ngữ, tiếng Việt tốt, cho cả dense lẫn sparse trong một lần chạy; tokenizer trùng với tokenizer dùng để chia chunk |
| Dense | Hidden state token CLS, chuẩn hóa L2, 1024 chiều, cosine | Như `BGEM3FlagModel` |
| Sparse | `relu(sparse_linear(hidden))` cho từng token, gộp theo token id lấy max, bỏ token đặc biệt | Như FlagEmbedding; bắt được từ khóa, mã số, tên riêng mà dense hay trượt |
| Vector store | Qdrant v1.20.3, file chạy tĩnh, user thường, 127.0.0.1:6333 | Không cần Docker/root; hỗ trợ sparse vector và hybrid RRF sẵn |
| Gộp kết quả | Reciprocal Rank Fusion của Qdrant (mỗi nhánh lấy `max(4×limit, 40)` ứng viên) | Không phải chỉnh trọng số giữa hai thang điểm khác nhau |

Embedding không dùng thư viện FlagEmbedding (kéo theo nhiều dependency); `embedder.py` viết lại đúng thuật toán
bằng transformers và đã đối chiếu với mã nguồn FlagEmbedding. GPU fp16 và CPU fp32 cho cùng vector
(cosine 1.0000 trên câu thử).

## Collection `ocr_chunks`

- Vector có tên `dense` (1024, cosine) và `sparse`. Payload lưu trên đĩa; index keyword trên `document_id`, `job_id`.
- Mỗi chunk một point, id = `uuid5(NAMESPACE, "{document_id}:{unitId}")`.
- Payload: `document_id`, `job_id`, `filename`, `unit_id`, `kind`, `text`, `page`, `bbox`, `bboxes`,
  `page_width`, `page_height`, `section_path`, `page_headers`, `reading_order`, `chunk_index`, `chunk_count`, `low_quality`,
  `policy`, `embed_model`.
- Văn bản đem embed là `embedText` của chunk (2 cấp mục cuối + text, xem [CHUNKING.md](CHUNKING.md)); `text` trong
  payload là phần hiển thị.
- Index lại một tài liệu: ghi point mới trước, rồi xoá point cũ của cùng `document_id` không còn trong lần mới,
  nên không có lúc tài liệu biến mất khỏi kết quả tìm kiếm. Một `document_id` chỉ giữ bản index gần nhất.

## Luồng trong service

1. Job OCR `completed` → `index_state=pending` (hoặc `skipped` nếu `index=false` / `OCR_ENGINE_INDEX=off`).
2. GPU worker ưu tiên index trước job OCR kế tiếp: `chunk_result` → BGE-M3 fp16 (batch 32) → Qdrant.
   Kết quả vào `index_info` của job; lỗi thì `index_state=failed`, job OCR vẫn `completed`.
3. `POST /v1/ocr/jobs/{id}/index` đưa job về `pending` để index lại. Worker khởi động lại thì job đang
   `indexing` dở quay về `pending`.
4. `POST /v1/search`: API embed câu hỏi bằng BGE-M3 trên CPU (4 luồng, nạp nền khi khởi động), rồi truy vấn
   Qdrant. Hợp đồng: [API.md](API.md#tìm-kiếm).

Web: ô "Tìm trong tài liệu đã index" ở cột trái; bấm một kết quả để mở job và tô chunk đó trong thẻ Chunk.

## Tài nguyên (V100, 2026-12-15)

| Hạng mục | Số đo |
|---|---|
| Nạp BGE-M3 trên GPU | ~7 s, ~1.1 GB VRAM; GPU worker tổng ~2.9 GB khi chạy (OCR + BGE-M3) |
| Embed 256 chunk ~80 token (fp16) | 0.46 s, đỉnh 1.24 GB VRAM |
| Index 11 tài liệu mẫu (128 chunk) | 0.04–0.77 s mỗi tài liệu; bài báo 11 trang (58 chunk) 0.41 s |
| Truy vấn qua API (embed CPU + Qdrant + HTTP) | trung vị ~200 ms |
| API process với BGE-M3 trên CPU | ~2.2 GB RAM |

Kết quả đánh giá chất lượng tìm kiếm: [EVALUATION.md](EVALUATION.md#tìm-kiếm).

## Giới hạn

- Chunk rất ngắn (ví dụ từng chữ trong trang sách tập đánh vần) vẫn thành point riêng. Đo 18/12/2026 trên 11 tài
  liệu mẫu: 29/128 chunk dưới 40 token, nhưng 20 trong số đó thuộc một trang tập đánh vần (`vi_textbook_42`, chữ rời
  như "MÙA", "NÓNG"); bỏ trang đó còn 9/106 (8,5%), đều là nội dung đứng riêng (dòng DOI, một câu hỏi của đề thi).
  Giữ nguyên quy tắc chunk; service qa gộp chunk liền kề cùng tài liệu khi đưa vào prompt.
- Header trang (`page_headers`: tên tạp chí, công ty và kỳ báo cáo, tên sách) nằm trong payload nhưng **không** được
  embed, nên câu hỏi chỉ khớp với header (ví dụ tên công ty của một bảng báo cáo tài chính) có thể không tìm ra
  chunk. Có embed header hay không sẽ đo ở bước 4 của [SERVICES.md](SERVICES.md).
- Xóa tài liệu: `DELETE /v1/documents/{document_id}` ([API.md](API.md#xóa-tài-liệu-khỏi-chỉ-mục)).
- Không có phân quyền theo tài liệu/người dùng: ai gọi được API thì tìm được mọi tài liệu đã index.
- Rerank và ngưỡng dẫn chứng nằm ở service qa (`/v1/retrieve`, [SERVICES.md](SERVICES.md)), không ở `/v1/search`;
  số đo: [EVALUATION.md](EVALUATION.md#rerank-và-ngưỡng-dẫn-chứng-service-qa).
