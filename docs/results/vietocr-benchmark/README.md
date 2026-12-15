# Kết quả benchmark VietOCR

JSON metric tổng hợp từ lần đánh giá chọn recognizer (VietOCR `vgg_transformer` so với `vgg_seq2seq` và
recognizer gốc của MinerU). Dataset, crop, dự đoán từng dòng và checkpoint không nằm trong repo.
Phương pháp và kết luận: [design/VIETOCR_INTEGRATION.md](../../design/VIETOCR_INTEGRATION.md).

Chạy lại trên dữ liệu khác (chỉ để đánh giá ngoại tuyến; service luôn dùng checkpoint đã kiểm SHA-256):

```bash
.venv/bin/python tools/benchmark_vietocr.py --manifest /data/evaluation/test.tsv \
    --weights models/vietocr/vgg_transformer.pth --output-dir data/runs/vietocr-benchmark/<run-id>
```

TSV tối thiểu có cột `sample_id`, `crop_path`, `ground_truth`; có thêm `baseline_prediction` thì báo cáo tính
phần cải thiện so với baseline.
