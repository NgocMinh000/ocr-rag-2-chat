# Rebuild PDF (thử nghiệm, chưa tích hợp vào service)

Dựng lại PDF "sạch" từ kết quả OCR của engine: ảnh chụp xấu → trang trắng, chữ gõ lại bằng font, đúng bố cục.
Chạy bằng `.venv` của repo (reportlab, opencv, onnxruntime có sẵn). Đầu vào là thư mục kết quả CLI chạy với `--debug`.

## Tệp

| Tệp | Việc |
|---|---|
| `rebuild.py` | Dựng theo từng span của `debug/middle.json` (bản v2 + căn hàng) |
| `verify.py` | Kiểm tra PDF dựng lại không mất/thừa chữ so với OCR |
| `compare.py` | Ghép ảnh trang (trái) với PDF dựng lại (phải) thành PNG để soát bằng mắt |
| `fonts/` | Tinos Regular/Bold (OFL, metric như Times New Roman); chữ bảng/header tạm dùng DejaVu Sans của hệ thống |

Các bản v0/v1, kết quả `out*/` và ảnh mẫu đã xoá khi gom về repo `ocr-rag-2-chat` (15/12/2026); xem lại bằng git
không được vì lab này chưa từng nằm trong git.

```bash
# từ thư mục gốc repo
bin/engine.sh run --input ẢNH --output data/runs/rebuild/ocr/<mẫu> --parse-method ocr --debug
.venv/bin/python -I experiments/rebuild/rebuild.py data/runs/rebuild/ocr/<mẫu> data/runs/rebuild/<mẫu>.pdf --report data/runs/rebuild/<mẫu>.json
.venv/bin/python -I experiments/rebuild/verify.py data/runs/rebuild/ocr/<mẫu> data/runs/rebuild/<mẫu>.pdf
```

## Cách dựng (v2)

1. Mỗi span chữ đặt đúng toạ độ OCR (giữ xuống dòng, thụt lề, cột, đáp án A/B/C/D). Co giãn ngang 0.7–1.3
   cho khớp bề rộng gốc; dài hơn nữa thì thu cỡ chữ.
2. Cỡ chữ: tỉ lệ cỡ/chiều cao span hiệu chỉnh trên chính trang; mỗi khối một cỡ; thân bài gom về một cỡ chuẩn
   (khối trong 0.6–1.35 lần); tiêu đề ≥ thân bài, in đậm; chú thích 0.8–1; header/footer 0.7–1.
3. Bảng vẽ lại từ HTML, độ rộng cột theo độ dài chữ. HTML đáng ngờ (lẫn LaTeX, > 30 % hàng thiếu cột) hoặc phải
   thu chữ < 0.55 lần thân bài → dán ảnh bảng.
4. Công thức trong dòng/tách dòng, hình, biểu đồ: dán ảnh cắt từ trang.
5. Vùng MinerU bỏ sót: det PP-OCRv5 (ONNX, `models/dewarp/det.onnx` của engine) thấy chữ nhưng ≥ 60 % nằm
   ngoài mọi khối, trong khung nội dung → gom và dán ảnh cắt.
6. Căn hàng (thêm ngày 08/12): mọi span chữ và công thức trong dòng của một dòng MinerU đặt lên cùng một đường tâm
   (trung vị theo bề rộng các span chữ). Khối một dòng nằm cùng hàng (chồng dọc ≥ 50 %, không chồng ngang) dùng
   chung đường tâm. Thu cỡ span có sàn 0.8 x cỡ khối, còn lại bóp ngang. `--no-align` để tắt.
7. Vẽ hai lượt: đồ hoạ (bảng, hình, công thức tách dòng, vùng sót) trước, chữ sau. Phần ảnh hình trùng chữ/công thức
   của khối khác được tô trắng (sau khi làm trắng nền) để không lặp nội dung đã dựng lại.
8. Mảnh ảnh kiểu tài liệu (ít màu, phần lớn sáng) được làm trắng nền giấy; ảnh chụp/màu giữ nguyên.

## Lệch hàng: nguyên nhân và cách sửa

v2 đặt mỗi span theo bbox riêng do det trả về. Bbox của các span cùng dòng cao thấp khác nhau vì trang còn nghiêng/cong
sau nắn và vì dấu thanh, chân chữ (Ể, ữ, g, p) làm khung det cao lên hoặc thấp xuống; công thức trong dòng có khung cao
hơn chữ. Đo trên 11 trang: 13/25 dòng nhiều span lệch > 15 % chiều cao chữ, tối đa 44 % (dòng đầu textbook_26).
Sau căn hàng: lệch trong dòng = 0 theo cách dựng; verify vẫn 1.0 (10/11) và 0.9974 (financialreport_47).

## Kết quả trên 11 ảnh mẫu (08/12/2026)

- `verify.py`: recall ký tự 1.0 ở 10/11 trang, 0.9974 ở financialreport_47; precision 1.0 cả 11.
- Thời gian ~2 s/trang (gồm ~1 s nạp thư viện; dò vùng sót ~0.7 s); PDF 45–280 KB/trang.
- Đạt: bài báo hai cột, đề thi, báo cáo tài chính, sách, slide, trang toán (công thức và bảng toán dán ảnh).
- Giới hạn: lỗi OCR in ra nguyên văn; không có đậm/nghiêng trong thân bài; tạp chí nhiều ảnh nền (magazine_34)
  mất phần lớn hình vì MinerU không nhận ra vùng ảnh; làm trắng nền có thể làm nhạt ảnh chụp đen trắng
  (ảnh hạt gạo A trong academicpaper_16).
