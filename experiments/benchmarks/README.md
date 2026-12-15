# Script benchmark cũ

| Script | Việc |
|---|---|
| `bench_batch.sh`, `compare_batch.py` | Đo batch size VietOCR (chốt batch 64) |
| `run_mdpbench.sh`, `eval_mdpbench.py` | Chạy và chấm MDPBench tiếng Việt |
| `runall.sh`, `evaluate.py` | Chạy CLI trên bộ PDF và so với lớp chữ PDF |
| `probe_orientation.py` | Đo model xoay trang |
| `survey.py`, `pick.py` | Khảo sát và chọn PDF mẫu |
| `fetch_photos.py`, `probe_photos.py` | Lấy và đo ảnh chụp thử |
| `diagnose_warp.py`, `probe_module.py` | Chẩn đoán trang cong, gọi thử module |

Đo chất lượng hiện hành dùng `tools/eval/` (CER, F1 từ, thời gian từng bước).
