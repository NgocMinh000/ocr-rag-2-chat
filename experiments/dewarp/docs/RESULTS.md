# Kết quả: nắn phẳng ảnh chụp bị cong (UVDoc ONNX, CPU)

Ngày: 2026-12-07.

## Thiết lập

- **Tập test:** 100 ảnh MDPBench tiếng Việt, gồm 50 ảnh chụp cong (B50), 30 ảnh chụp không cong
  (P30) và 20 trang số đối chứng (D20).
  - Ngưỡng chỉ được chọn trên tập calib riêng gồm 60 ảnh; xem `THRESHOLDS.md`.
  - Ảnh `financialreport_46` (nhóm P) chỉ có ground truth là bảng, nên không có Word F1. Nhóm P
    vì vậy tính trên 29 ảnh.
- **OCR:** engine MinerU+VietOCR chạy qua server, `parse_method=ocr`, `auto_rotate=off`. Ảnh xoay
  ngang đã được xoay thẳng trước bằng PageOrienter, cho cả R0 lẫn các lượt nắn.
- **Các lượt chạy:**

  | Lượt | Mô tả |
  |---|---|
  | R0 | Ảnh gốc đã xoay thẳng, không nắn |
  | R1 | Tham chiếu: Paddle nguyên bản, nắn mọi ảnh chụp, giữ kích thước, viền đen |
  | R2 | Cổng quyết định với quy tắc "mất chữ" cũ, không lề an toàn. Chỉ giữ làm bằng chứng vì có 2 ảnh bị cắt chữ |
  | **R2b** | **Bản đề xuất:** cổng quyết định, quy tắc "mất chữ" theo cỡ chữ, cộng `safety_margin = 4` |

  Ảnh không được nắn thì giữ nguyên bytes, nên dùng lại kết quả của R0.

## Số liệu chính (Word F1, điểm; Δ so với R0)

| Nhóm | n | R0 | R1 | R2 | **R2b** | Ảnh được nắn (R2b) | Ảnh giảm > 2 điểm (R1 / R2b) |
|---|---|---|---|---|---|---|---|
| B50 cong | 50 | 67.6 | 87.0 (+19.3) | 85.3 (+17.7) | **85.0 (+17.4)** | 40 | 5 / **0** |
| P29 không cong | 29 | 79.0 | 80.5 (+1.5) | 81.4 (+2.4) | **81.5 (+2.6)** | 2 | 7 / **0** |
| D20 trang số | 20 | 90.4 | — | 90.4 | **90.4 (±0)** | 0 | — / 0 |

- **TEDS** trên 17 ảnh B có bảng: R0 34.1, R1 41.4, **R2b 41.3 (+7.2)**.
- **Khoảng cách tới trang số cùng tài liệu** (33 ảnh B có bản số): R0 23.8 điểm, R1 6.6, R2 4.1,
  **R2b 5.2**. Phần lớn chữ bị mất do cong đã được lấy lại.
- **Theo nhóm ảnh B, R2b:**
  - textbook +23.9, academicpaper +19.5, exampaper +11.8, magazine +11.4, slide +7.0.
  - bend-in +18.4, bend-out +16.5.
- **Ảnh tăng nhiều nhất:**
  - textbook_43 (ảnh P bị det đánh rơi chữ) +74.4.
  - financialreport_47 bend-in +58.8.
  - academicpaper_19 bend-out +48.2.
  - slide_10 bend-in +43.8.

## Phân bố quyết định của R2b

| Nhóm | dewarped | flat | not_curved | content_loss | no_gain |
|---|---|---|---|---|---|
| B50 | 40 | 7 | 0 | 2 | 1 |
| P30 | 2 | 22 | 5 | 1 | 0 |
| D20 | 0 | 19 | 1 | 0 | 0 |

### 10 ảnh B không được nắn (Δ là mức thay đổi nếu nắn force như R1)

| reason | Ảnh | R0 | Δ nếu nắn | Đánh giá |
|---|---|---|---|---|
| flat | comicbook_14 bend-out | 61.8 | **−61.8** | Chặn đúng: nắn làm MinerU mất toàn bộ chữ |
| flat | magazine_34 bend-in outdoor | 85.4 | −6.6 | Chặn đúng |
| flat | exampaper_3 bend-in | 85.0 | −2.9 | Chặn đúng |
| no_gain | slide_11 bend-in | 90.5 | −3.6 | Chặn đúng; đây cũng là ảnh bị cắt chữ "C" ở R2 |
| flat | magazine_34 bend-in indoor | 84.1 | −0.3 | Trung tính |
| flat | slide_35 bend-out | 87.8 | +5.4 | Bỏ sót nhỏ |
| content_loss | slide_9 bend-in | 83.3 | +8.8 | Chặn để bảo đảm không cắt chữ (cố ý) |
| content_loss | academicpaper_21 bend-out | 85.2 | +11.9 | Như trên |
| flat | slide_8 bend-in | 58.8 | +41.2 | **Bỏ sót**, xem dưới |
| flat | slide_8 bend-out | 0.0 | **+100** | **Bỏ sót**, xem dưới |

- **slide_8** có D = 0: det không đánh rơi dòng nào, nhưng MinerU vẫn không đọc ra chữ.
  - Có lẽ layout xếp cả trang vào loại hình ảnh. Calib cũng có đúng ca này.
  - Cổng dựa trên D không thấy được trường hợp này. Muốn bắt được thì cần tín hiệu từ layout
    của MinerU; việc đó chỉ làm được khi đã tích hợp.
- Các ca bị chặn có lợi nhỏ hơn các ca bị chặn có hại. Riêng comicbook_14 đã bù hơn cả hai ca
  content_loss cộng lại.

### 2 ảnh P được nắn

- comicbook_13, chụp màn hình nghiêng: Δ 0.0.
- textbook_43 blur hold: Δ **+74.4**. Ảnh không cong theo nhãn, nhưng trang giấy đục lỗ bị võng và
  det đánh rơi 21 % chữ.

## Cái giá của lề an toàn (R2b so với R2)

- Mức tăng trung bình của B giảm từ +17.7 xuống +17.4. Khoảng cách tới trang số tăng từ 4.1 lên
  5.2 điểm.
- Chênh lệch từng ảnh dao động −15.8 đến +7.2 điểm theo cả hai chiều. Lớn nhất là textbook_43
  bend-in indoor (−15.8), vì phần nền và lỗ đục giữ lại quanh trang làm nhiễu layout.
- Bù lại, không ảnh nào bị cắt chữ. Đây là yêu cầu bắt buộc.

## Tiêu chí nghiệm thu (mục 7 của plan)

| # | Tiêu chí | Ngưỡng | Kết quả | Đạt |
|---|---|---|---|---|
| 1 | Hai model ONNX chạy CPU, SHA đã ghim | bắt buộc | onnxruntime 1.27.0; SHA ghim trong `models/SOURCES.md` và kiểm khi nạp | ✅ |
| 2 | Remap riêng tương đương Paddle | trung bình ≤ 1, p99 ≤ 4 | trung bình ≤ 0.50, p99 = 1.0 (10 ảnh) | ✅ |
| 3 | D20 không bị nắn, trả đúng bytes gốc | 20/20 | 20/20 (19 flat, 1 not_curved) | ✅ |
| 4 | P30: ảnh bị nắn không giảm > 1 điểm | 0 là mục tiêu | 2 ảnh, Δ +0.0 và +74.4 | ✅ |
| 5 | P30: F1 trung bình không giảm > 0.3 | ≥ −0.3 | +2.6 | ✅ |
| 6 | B50: tỉ lệ được nắn | ≥ 40/50 | 40/50, đạt sát ngưỡng; 10 ảnh còn lại xem bảng trên | ✅ |
| 7 | B50: F1 trung bình | ≥ +5 | **+17.4** | ✅ |
| 8 | B50: ảnh giảm > 2 điểm | ≤ 3 | 0 | ✅ |
| 9 | TEDS trên 17 ảnh B có bảng | không giảm | +7.2 | ✅ |
| 10 | Không mất chữ | 0, kể cả duyệt bằng mắt | Tự động 0. Đã duyệt bằng mắt 42/42 ảnh được nắn (`runs/sheets/test-R2b-*.jpg`). Lưu ý: lề an toàn được thêm sau khi R2 lộ 2 ca cắt chữ trên test | ✅ có lưu ý |
| 11 | Tốc độ CPU, 4 luồng | phẳng p95 ≤ 1.0 s; nắn p95 ≤ 3.0 s | phẳng p95 0.96 s; nắn p95 **3.13 s** (max 3.22 s) | ❌ sát ngưỡng |
| 12 | Bộ nhớ | peak RSS ≤ 1.5 GB | 1145 MB | ✅ |

### Tiêu chí 11: vì sao trượt và cách sửa

Đo khi server không chạy job (`scripts/time_test.py`, `runs/timing-test.jsonl`). p50 của ảnh được
nắn là 2.82 s, chia ra:

| Bước | Thời gian |
|---|---|
| det | 0.37 s |
| lưới UVDoc | 0.27 s |
| remap | 0.65 s |
| det sau nắn | 0.34 s |
| Đọc và ghi file | khoảng 1.2 s |

- Đọc ảnh vào: tập test dùng PNG đã xoay (decode 0.37 s), trong khi ảnh JPEG thật chỉ mất 0.11–0.15 s.
- Ghi ảnh ra: encode PNG mức nén 1 mất 0.8–0.9 s.

Phần model và remap là 1.6 s, nằm trong ngân sách. Phần thời gian vượt đến từ việc phải ghi ảnh ra
bytes, một yêu cầu của module đứng riêng. Khi tích hợp, truyền thẳng mảng ảnh cho MinerU, không
encode, sẽ bớt khoảng 0.9 s, nên p95 ước còn khoảng 2.2 s. Số 2.2 s là ước tính, chưa đo. Không nên
đổi sang JPEG có mất mát vì sẽ làm thay đổi pixel.

## Khuyến nghị

**Nên tích hợp, theo plan tích hợp riêng.** Lý do:

- Ảnh cong được +17.4 điểm F1 và +7.2 TEDS.
- Không ảnh nào giảm quá 2 điểm.
- Không trang số nào bị đụng.
- Ảnh chụp không cong gần như không bị đụng (2/30).

Các điểm cần đưa vào plan tích hợp:

1. **Vị trí trong pipeline:** sau bước auto-rotate, chỉ áp dụng cho đầu vào là ảnh raster. Bật hoặc
   tắt bằng `dewarp=on|off`, mặc định `on`. PDF có text layer không đi qua bước này.
2. **Truyền mảng ảnh thay vì bytes PNG** để đạt tiêu chí 11. Nếu bắt buộc phải truyền bytes thì
   dùng PNG mức nén 0 (khoảng 0.4–0.5 s, file to khoảng 3 lần) và đo lại.
3. **Chạy song song với GPU:** bước nắn chỉ dùng CPU, 4 luồng, khoảng 1.1 GB RAM. Nên chạy ở bước
   tiền xử lý của worker, không giữ GPU trong lúc nắn.
4. **Mở rộng sau (ngoài phạm vi):**
   - Bắt các ca kiểu slide_8 (D = 0 nhưng MinerU không ra chữ) bằng tín hiệu layout. Ước lợi thêm
     khoảng 2.8 điểm trung bình trên B50, gần như toàn bộ từ 2 ảnh slide_8.
   - Sửa phối cảnh cho ảnh chụp màn hình nghiêng.
5. **Rủi ro còn lại:**
   - Lề an toàn 4 ô được chọn theo một ca trên test.
   - Det không thấy chữ cong mạnh ở mép trang, nên kiểm tra mất chữ không chứng minh được tuyệt đối.
   - Nên chạy thêm trên dữ liệu thật của người dùng trước khi bật mặc định.

## Tái lập

```
tools/fetch_models.sh                                  # model + kiểm SHA
.venv/bin/python -m pytest -q                          # 15 test
.venv/bin/python -I scripts/make_gated.py R2b test     # sinh đầu vào R2b
scripts/run_server.sh R2b data/R2b-test runs/list-test.txt
<eval-venv>/python -I scripts/score.py R0 R1 R2 R2b
.venv/bin/python -I scripts/compare_runs.py R1 R2 R2b  # -> runs/compare-test.json
.venv/bin/python -I scripts/time_test.py               # tiêu chí 11-12
```
