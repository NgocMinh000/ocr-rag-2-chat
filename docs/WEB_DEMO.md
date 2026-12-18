# Web kiểm tra

Giao diện local để upload PDF/DOCX/ảnh (hoặc chọn file trên server), xem kết quả tiếng Việt, content-list
JSON, file gốc, nhật ký, chunk và tải artifact. Server phục vụ web tại `/` (mã ở `src/web_demo/static/`);
không có backend riêng.

## Đối chiếu hai cột

- Trái: toàn bộ các trang PDF gốc cuộn liên tục, chọn trang, zoom 150%/200%.
  Ảnh trang chỉ được tải khi gần vùng đang xem; không chia nhỏ công việc OCR.
- Phải: cùng tài liệu với vùng khoanh **do chính MinerU vẽ**. Chọn **Layout**
  để xem khối nội dung và thứ tự đọc, hoặc **Span** để xem vùng chữ chi tiết.
  Hai khung cuộn riêng, có tùy chọn đồng bộ và tải PDF đã khoanh vùng.
- Kết quả Markdown/JSON toàn tài liệu nằm bên dưới. Mục thu gọn bổ sung lưu
  đúng ảnh dòng chữ đầu vào recognizer VietOCR, không phải crop suy đoán từ bbox.
- DOCX vẫn xử lý Office native, **không có layout/span theo trang** và không
  chuyển DOCX sang PDF. Bên trái dựng DOCX trong iframe sandbox để đọc cuộn,
  gồm bố cục, bảng và ảnh mà thư viện hỗ trợ; không đảm bảo giống Word từng pixel.
  DOCX quá 32 MiB nén / 64 MiB giải nén dùng preview văn bản dự phòng (tối đa
  1 triệu ký tự); nội dung OCR đầy đủ vẫn nằm trong artifact của engine.
- Preview DOCX không gọi mạng, không thực thi altChunk HTML, vô hiệu liên kết
  tài liệu; thư viện được pin và lưu trong `static/vendor/` kèm license.
- Phiên cũ chưa lưu layout/span phải upload/xử lý lại. Không tạo khung giả cho
  các phiên thiếu dữ liệu. PDF auto có text layer vẫn có layout/span dù không
  gọi VietOCR và do đó không có ảnh crop recognizer.

Server dùng `mineru_vietocr_engine/runtime.py` bật `f_draw_layout_bbox`/
`f_draw_span_bbox` khi inspection=true, sao chép layout/span và ghi crop bằng
CropRecorder trong `crop_recorder.py`. Không sửa `mineru/`.
Office native chủ động tắt hai cờ này trong MinerU; web giữ nguyên hành vi đó.
`preview_runner.py` render PDF bằng Poppler nếu có, hoặc PDFium có sẵn trong
venv; mỗi lần render được cô lập trong subprocess với timeout 30 giây.

Mỗi job có thư mục `inspection/` riêng: `layout.pdf`, `span.pdf`, `index.json`
và các `crop-*.png`. Crop giới hạn 1.000 ảnh / 64 MiB, crop vượt 8 MP được bỏ
qua; giới hạn chỉ áp dụng bản ghi chẩn đoán, không thay đổi đầu vào OCR. Crop
theo thứ tự gọi recognizer, không có ánh xạ số trang và có thể lặp do bảng.
`preview/` chứa cache ảnh xem trước; inspection thuộc manifest/checksum, preview không thuộc manifest. PDF gốc giữ nguyên, không ghi đè.

## Chạy

```bash
bin/serve.sh --host 127.0.0.1 --port 8780 [--server-files /thư/mục]
```

Mở **http://127.0.0.1:8780**, không token/không đăng nhập. Từ máy khác dùng SSH tunnel
`ssh -N -L 8780:127.0.0.1:8780 user@server`. Đây là công cụ kiểm tra local, không có tài khoản, không
đưa ra Internet.

## Hành vi

- PDF: chọn `auto` (text layer hoặc OCR) hoặc `ocr` (ép nhận dạng).
- DOCX: dùng `office_native` của MinerU; không OCR riêng ảnh nhúng trong Word.
- Tiếng Việt, table/formula, processing window 16 và VietOCR batch 64. Một job là một document.
- Một GPU worker thường trực, giữ model giữa các job, xử lý tuần tự document.
  Gọi Python `do_parse`; không chia page job hay sửa lõi MinerU.
- Tối đa250MiB/file,200trang/PDF,32job pending,4upload đồng thời,60phút/job.
- Kết quả hiển thị dưới dạng văn bản Markdown để kiểm tra dấu chính xác;
  HTML từ tài liệu không được thực thi. Tab JSON giữ cấu trúc MinerU.
- Lịch sử/file/artifact/log trong `OCR_ENGINE_DATA` (mặc định `var/engine-data`).
  Đây là dữ liệu engine local, không tích hợp kho lưu trữ bên ngoài.
- Job/queue tồn tại qua API restart; worker chết được retry một lần.
- Check GPU/models/checksum và warmup5/5dòng khi khởi động. Nếu chưa sẵn sàng,
  giao diện hiển thị lỗi và khóa việc nhận job mới. Khởi động lại sau khi sửa lỗi.

## Chunk để embedding

Thẻ "Chunk để embedding" dưới kết quả: ảnh từng trang có khung chunk bên trái, danh sách chunk
(loại, trang, số token, mục, ngữ cảnh embed, văn bản) bên phải; bấm khung hoặc thẻ để đối chiếu.
Dữ liệu từ `GET /api/jobs/{id}/chunks`, tính từ `content_list.json` lúc xem (cache trong bộ nhớ,
không ghi vào thư mục kết quả). Thuật toán: `src/ocr_chunking` (policy `ocr-chunk-v2`, xem
[CHUNKING.md](CHUNKING.md)). Token đếm bằng tokenizer BGE-M3 nếu tìm thấy
`tokenizer.json` (`models/bge-m3`, biến `OCR_ENGINE_CHUNK_TOKENIZER`, hoặc cache HuggingFace), không thì ước lượng.

## Tìm kiếm

Ô "Tìm trong tài liệu đã index" ở cột trái gọi `POST /api/search` (10 kết quả; chọn Kết hợp / Ngữ nghĩa /
Từ khóa). Mỗi kết quả ghi tên file, trang, điểm và đoạn đầu chunk; bấm để mở job và tô chunk đó trong thẻ
"Chunk để embedding". Dòng thông tin job ghi trạng thái index ("Đã index N chunk", "index lỗi", …).
Xem [RETRIEVAL.md](RETRIEVAL.md).

## Kiểm thử

- Unit test: `.venv/bin/python -m pytest tests/test_web_demo.py tests/test_engine_server.py`.
- Có GPU, server đang chạy: `.venv/bin/python tools/smoke_web_demo.py` tạo PDF/DOCX mẫu trong
  `data/runs/web-demo-fixtures` rồi gửi qua API, kiểm tra 5/5 dòng tiếng Việt, layout/span và DOCX native.
