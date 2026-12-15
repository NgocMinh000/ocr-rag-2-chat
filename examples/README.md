# examples/

| File | Dùng cho |
|---|---|
| `mineru_vi_test.png` | Ảnh kiểm thử nhỏ có chữ, dấu và số tiếng Việt: warm-up của server, `bin/smoke.sh`, unit test |
| `expected/mineru_vi_test.md` | 5 dòng chuẩn mà OCR phải ra đúng (so Unicode NFC) |
| `expected/mineru_vi_test_content_list.json` | Content list chuẩn; dùng trong test chunking |
| `client.py` | Python client mẫu cho API: upload, chờ, tải kết quả |

`bin/smoke.sh [thư mục kết quả]` OCR ảnh mẫu bằng CLI và báo lỗi nếu thiếu dòng nào hoặc có ký tự thay thế
`�`/ô vuông `□`. Không chạy khi server đang dùng GPU.
