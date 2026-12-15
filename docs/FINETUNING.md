# Quyết định không fine-tune

## Quyết định V1

Nhánh production này dùng **VietOCR 0.3.13 VGG Transformer pretrained**. Không
fine-tune VietOCR, không fine-tune Paddle và không chạy hybrid hai recognizer.
Đây là quyết định kiến trúc đã khóa, không phải một bước còn thiếu trước khi
triển khai dịch vụ.

Lý do:

- Fixture tích hợp hiện tại khớp chính xác 5/5 dòng tiếng Việt có dấu.
- Golden v1 đạt CER 1,23%, tốt hơn đáng kể so với Paddle baseline 12,47%.
- VietOCR đã giải quyết đúng lỗi mục tiêu là mất/sai dấu tiếng Việt mà không
  phải thay detector, layout, table, formula hoặc formatter của MinerU.
- Fine-tune làm phát sinh vòng đời dataset, huấn luyện, checkpoint và đánh giá
  riêng trong khi chưa có bằng chứng rằng chi phí đó cần thiết cho V1.

Worker production luôn khóa:

```text
backend=pipeline
lang=vi
VietOCR config=vgg_transformer
beamsearch=false
checkpoint pretrained có SHA-256 cố định
```

Caller không được chọn recognizer, checkpoint hoặc cấu hình fine-tune qua API.

## Các kết quả cần hiểu đúng

| Dataset | Paddle baseline CER | VietOCR pretrained CER | Exact line VietOCR |
|---|---:|---:|---:|
| Stage 6 test, 423 dòng | 12,97% | **3,96%** | **73,52%** |
| Golden v1, 824 dòng | 12,47% | **1,23%** | **64,68%** |

Stage 6 có digit-line accuracy giảm từ 95,32% xuống 88,30%. Điều này được giữ
như một giới hạn đã biết để theo dõi và bổ sung kiểm thử theo domain; nó không
thay đổi engine V1 và không tự động kích hoạt fine-tune.

## Cách xử lý lỗi phần dư

Với crop số đơn, ký hiệu, scan kém hoặc dòng quá dài:

1. Lưu mẫu lỗi đã được phép sử dụng và loại bỏ dữ liệu nhạy cảm.
2. Thêm fixture/regression test theo đúng loại lỗi.
3. Đo raw UTF-8 NFC từ Markdown/JSON, không đo từ ảnh visualization.
4. Điều chỉnh tiền xử lý hoặc giới hạn vận hành nếu thay đổi không làm lệch
   hợp đồng OCR nội bộ của MinerU.
5. Phát hành theo canary khi thay đổi checkpoint, dependency hoặc resource
   tuning; canary ở đây là chiến lược phát hành, không phải hybrid recognizer.

## Khi nào mới xem xét lại

Fine-tune chỉ được mở thành một nhánh R&D riêng khi có đồng thời:

- corpus lỗi production đủ lớn, có quyền sử dụng và có split chống leakage;
- metric mục tiêu cụ thể mà pretrained liên tục không đạt;
- tập test/golden độc lập cùng tiêu chí regression cho tiếng Việt, số, bảng và
  công thức;
- quy trình quản trị checkpoint, checksum, rollback và phê duyệt thay đổi.

Nếu các điều kiện trên xuất hiện, đó là một quyết định kiến trúc mới. Không đưa
checkpoint thử nghiệm vào model volume production và không thay cấu hình worker
hiện tại nếu chưa qua change control.

`config/vietocr_finetune_template.yml` và khả năng truyền `--weights` của
benchmark chỉ là công cụ nghiên cứu kế thừa, không được dịch vụ V1 sử dụng.
