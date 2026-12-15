# experiments/

Mã của các nhánh thử nghiệm, giữ để tham khảo và đo lại. **Không** phải một phần của service:
`src/` không import gì từ đây. Dữ liệu, kết quả chạy và venv riêng của các lab đã xoá khi gom về repo
này (15/12/2026); số liệu cuối cùng nằm trong `docs/`.

| Thư mục | Nội dung | Trạng thái |
|---|---|---|
| `rebuild/` | Dựng lại PDF sạch từ kết quả OCR (gõ lại chữ đúng bố cục) | Thử nghiệm, chưa vào service |
| `dewarp/` | Lab nắn phẳng ảnh chụp trang cong (UVDoc) | Đã vào service: `src/mineru_vietocr_engine/dewarp.py`, thiết kế ở `docs/design/DEWARP.md` |
| `benchmarks/` | Script đo batch VietOCR, xoay trang, MDPBench, ảnh chụp | Đã dùng để chốt cấu hình; kết quả ở `docs/design/` |

Script trong `dewarp/` và `benchmarks/` còn trỏ tới dữ liệu cũ (`/home/minhdn/ai/mineru-vietocr-test`,
`/home/minhdn/ai/mineru-vietocr-dewarp/data`) không còn tồn tại; muốn chạy lại phải tải lại dữ liệu
(xem `dewarp/scripts/fetch_mdpbench_vi.py`, `benchmarks/fetch_photos.py`) và sửa đường dẫn.
Đường dẫn engine đã đổi sang repo này.

Chạy bằng `.venv` của repo. Một số script cần thư viện của venv lab cũ (đã xoá), cài riêng khi dùng:
`rapidfuzz`, `apted` (`benchmarks/eval_mdpbench.py`, `diagnose_warp.py`), `onnx` (`dewarp/tools/make_grid_model.py`,
`dewarp/scripts/probe_*.py`).
