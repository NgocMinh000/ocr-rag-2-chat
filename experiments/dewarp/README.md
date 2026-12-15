# Lab nắn phẳng ảnh (dewarp)

Thử nghiệm nắn phẳng ảnh chụp giấy tờ bị cong bằng UVDoc (ONNX, CPU) trước MinerU+VietOCR.
Tính năng chính thức: `src/mineru_vietocr_engine/dewarp.py`; thiết kế và số liệu cuối: `docs/design/DEWARP.md`.
`dewarp.py` ở đây là bản thử nghiệm.

- Kết quả và ngưỡng: `docs/RESULTS.md`, `docs/THRESHOLDS.md`
- Danh sách ảnh test: `testset/manifest.tsv` (ảnh đã xoá)
- Model: `tools/fetch_models.sh` (lab cũ để model trong `models/` cạnh script)
