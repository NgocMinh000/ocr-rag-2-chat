# Ngưỡng đã khoá (Giai đoạn 3, trước khi chạy test)

Ngày khoá: 2026-12-07. Các ngưỡng chỉ được chọn trên tập **calib** (60 ảnh: 25 cong, 15 chụp
không cong, 20 trang số). Tập test chưa được đo khi khoá. Sau khi khoá, không sửa các ngưỡng này.
Nếu buộc phải sửa thì ghi lý do ở đây và chạy lại toàn bộ test.

| Tham số | Giá trị | Căn cứ trên calib |
|---|---|---|
| `D_NEED` | **0.02** | D lớn nhất của 20 trang số là 0.0022, nên ngưỡng có biên an toàn khoảng 9 lần. Hạ xuống 0.01 chỉ thêm 1 ảnh (+0.5 điểm). Nâng lên 0.05 thì bỏ mất 2 ảnh có lợi (+8.9 và +2.7) |
| `C_MIN` | **15 ‰** | C lớn nhất của 20 trang số là 13.85. Ngưỡng 12 không cao hơn mức này |
| `M_MAX` | **4 ô** | Giữ như plan. 5 ca `content_loss`: 2 ca chặn đúng (số trang "26", chữ ở góc trên), 3 ca chặn thừa vì "chữ" nằm ngoài trang (phím bàn phím, taskbar màn hình, vật dụng ở mép ảnh). Chấp nhận chặn thừa để bảo đảm không cắt chữ |
| Bước [5] | **D′ ≤ D + 0.15** (`gain_tol`) | **Thay cho điều kiện D′ ≤ 0.5·D trong plan.** Điều kiện cũ chỉ chặn nhầm 2 ảnh có lợi: textbook_40 bend-out (+27.3) và exampaper_5 (+2.7), vì D′ kém tin cậy trên ảnh mờ. Calib không có ca nào mà bước [5] cứu được ảnh khỏi bị hại. Giữ lại làm lưới an toàn: mức tăng D′ lớn nhất quan sát được là 0.097 |

## Kết quả trên calib với bộ ngưỡng này

R0c là ảnh gốc, R1c là ảnh nắn ở chế độ force với remap riêng. Cả hai chạy qua server, `auto_rotate=off`.

- Trung bình Word F1 của 40 ảnh chụp: R0c **67.5**, R1c **79.2** (nắn mọi ảnh, trừ các ca `content_loss`).
- Cổng quyết định chọn nắn 20 ảnh: 16 cong, 4 chụp không cong, **0 trang số**.
  - Tổng ΔF1 là **+373 điểm**.
  - ΔF1 nhỏ nhất là **+0.9**, tức không ảnh nào bị giảm.
- Các ảnh cong không được nắn mà nắn sẽ có lợi:
  - slide_8 bend-in có D = 0, nhưng R0c chỉ đạt F1 0 còn R1c đạt 100. MinerU đọc bản gốc không ra chữ vì một lý do khác; D không phát hiện được trường hợp này.
  - textbook_42 (+0.9) và academicpaper_17 bend-in (+0.5): lợi ích rất nhỏ.
- Ca bị hại nặng nhất khi nắn force: textbook_40 ảnh không cong, giảm 42.8 điểm.
  - Ảnh có D = 0 nên cổng **không** nắn.
  - Nguyên nhân không phải do nắn sai hình học. MinerU xếp ảnh chụp trang web nằm trong trang vào loại "image+table" nên bỏ qua chữ bên trong.
- Ảnh chụp nghiêng màn hình exampaper_0_oblique: nắn force cho +11.1 nhưng D = 0 và C = 8.1. Riêng phần sửa phối cảnh, không phải cong, có thể là hướng nghiên cứu sau; nằm ngoài phạm vi plan này.

Dữ liệu chi tiết: `runs/calibration.json`, `runs/R0c`, `runs/R1c`, `runs/measure-calib.jsonl`,
`runs/sheets/calib-*.jpg`.

## Phụ lục 2026-12-07: sửa sau khi đã chạy cổng trên test (ghi theo đúng mục 4.4 bước 5)

Các ngưỡng `D_NEED`, `C_MIN`, `M_MAX`, `gain_tol` **không đổi**. Hai thay đổi dưới đây chỉ làm nắn
**ít mạnh tay hơn** (giữ thêm nền quanh trang), không làm cổng chọn thêm ảnh nào.

**Lý do.** Duyệt contact sheet của lượt R2 (cổng trên test, sinh lúc 11:05) thấy 2 ảnh bị cắt chữ dù
kiểm tra tự động báo 0 vùng mất:

- `slide_11`: mất chữ "C" đầu từ "CÁC".
- `slide_10`: mất phần trên của "MÀNG?" ở tiêu đề.

Nguyên nhân có hai lớp:

1. Quy tắc "vùng mất khi > 5 % pixel nằm ngoài biên" quá lỏng với dòng dài: mất trọn một chữ cái
   chỉ là ~4 % diện tích dòng.
2. Ngay cả quy tắc chặt hơn cũng không đủ, vì det **không phát hiện** được chữ cong mạnh và xoay ở
   mép trang, kể cả khi chạy 2560 px và ngưỡng xác suất 0.1. Chữ không được phát hiện thì không
   kiểm được. Đã thử thêm kiểm tra mép trên ảnh đã nắn, đếm mực và mặt nạ nền giấy: không cách nào
   tách được ca cắt thật khỏi vật thể ngoài trang.

**Thay đổi.**

| Tham số | Cũ | Mới |
|---|---|---|
| Vùng chữ bị mất | > 5 % pixel của vùng nằm ngoài biên | phần nằm ngoài > max(2, `lost_char_frac`·thick²) pixel det, `lost_char_frac = 0.25` (≈ 1/4 ký tự) |
| Lề an toàn | không có | `safety_margin = 4`: luôn nới thêm 4 ô lưới (≈ 9 % chiều cao, 13 % chiều rộng mỗi phía) ngoài m tối thiểu |

Kiểm bằng mắt: `slide_10` đủ chữ từ m ≥ 2; `slide_11` đủ "CÁC" ở m = 7 (3 + 4).

**Cái giá.** Ảnh đã nắn giữ một dải nền (bàn, tay, rìa trang cong) quanh trang. Ảnh to hơn nên
remap và det sau nắn chậm hơn một chút.

**Chạy lại.** Sinh lại toàn bộ đầu vào test thành lượt **R2b** (`scripts/make_gated.py R2b test`,
11:18), gửi lại server toàn bộ ảnh được nắn. R2 được giữ làm bằng chứng nhưng không dùng để nghiệm
thu. Phân bố `reason` của R2b: B 40 dewarped / 7 flat / 2 content_loss / 1 no_gain; P 2 dewarped /
22 flat / 5 not_curved / 1 content_loss; D 19 flat / 1 not_curved. Đã duyệt bằng mắt 7 contact sheet
`runs/sheets/test-R2b-*.jpg`: không thấy ca cắt chữ.

**Lưu ý trung thực.** `safety_margin` được chọn sau khi xem ảnh test, nên R2b không còn "mù" hoàn
toàn với test về mặt này. Giá trị 4 là lề cố định chọn theo một ca (slide_11), không tối ưu theo
điểm F1.
