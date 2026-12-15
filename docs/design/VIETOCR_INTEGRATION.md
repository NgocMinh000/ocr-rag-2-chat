# Báo cáo phân tích luồng xử lý OCR tiếng Việt

Ngày đóng gói: 2026-09-14  
Baseline: MinerU 3.4.0, route OCR `ch`  
Ứng viên: VietOCR 0.3.13, `vgg_transformer`

## 1. Kết luận điều tra

Baseline có hai lỗi độc lập:

1. Raw OCR text mất/sai dấu tiếng Việt mặc dù confidence cao.
2. Font visualization SimFang thiếu nhiều glyph tiếng Việt và có thể hiện ô
   vuông, nhưng đây không phải nguyên nhân làm raw text sai.

Vì raw recognition đã sai, chỉ thay font không giải quyết được. Điểm thay hợp lý
là recognizer; detector/layout vẫn giữ vì bbox hiện có được toàn bộ pipeline và
table consumer sử dụng.

## 2. Luồng trước và sau

Trước:

```text
Page -> layout -> Paddle detector -> crop -> Paddle ch recognizer
     -> merge bbox/text -> Markdown/JSON
```

Sau:

```text
Page -> layout -> Paddle detector -> crop -> VietOCR recognizer
     -> Unicode NFC -> merge bbox/text -> Markdown/JSON
```

Sự thay đổi không tác động schema output. Mỗi recognition result vẫn là
`(text, confidence)` và được ghép với bbox theo order.

## 3. Dữ liệu và phương pháp đo

| Bộ | Dòng đánh giá | Mục đích | SHA-256 manifest/GT |
|---|---:|---|---|
| Stage 6 test | 423 | Test khó, split theo nhóm tài liệu | `99951958f6cde418f80886d991f28e1ef8fe1ab62251eaee3eb4d1c2a9a190b4` |
| Golden v1 | 824 | Đánh giá cuối, không dùng train | `ed52fba7e10c57bae52d710e3b2b8b6bff8b308a7ff9217b9840fa86291d337f` |

Metric đọc raw UTF-8 đã NFC: CER, WER, exact-line, digit-line exact và throughput.

Checkpoint:

| Model | SHA-256 |
|---|---|
| VGG Transformer | `380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59` |
| VGG Seq2Seq | `0921503a41375a0584268e23ef3d414ea478a8fe8777865c7745d38f2d0bc5db` |

## 4. Kết quả

| Dataset | Engine | CER | WER | Exact line | Digit line | Dòng/s |
|---|---|---:|---:|---:|---:|---:|
| Stage 6 | Paddle baseline | 12,97% | 52,59% | 15,13% | **95,32%** | chưa đo lại |
| Stage 6 | VietOCR Transformer | **3,96%** | **6,65%** | **73,52%** | 88,30% | 12,25 |
| Stage 6 | VietOCR Seq2Seq | 6,08% | 10,53% | 53,90% | 86,55% | **41,96** |
| Golden v1 | Paddle baseline | 12,47% | 54,14% | 1,94% | **98,94%** | baseline đóng băng |
| Golden v1 | VietOCR Transformer | **1,23%** | **4,34%** | **64,68%** | 97,54% | 11,09 |

Transformer giảm CER tương đối 69,4% trên Stage 6 và 90,1% trên Golden. Đây là
cải thiện đủ lớn để chọn làm quality candidate. Seq2Seq nhanh hơn nhưng chất
lượng thấp hơn rõ rệt.

## 5. Phân tích lỗi phần dư

| Slice Stage 6 | Dòng | CER | Exact line |
|---|---:|---:|---:|
| `representative_random` | 214 | 2,59% | 77,10% |
| `structured_special` | 64 | 2,35% | 71,88% |
| `scan_degraded` | 67 | 5,41% | 59,70% |
| `hard_ocr` | 78 | 15,46% | 76,92% |
| confidence `<0,8` | 10 | 78,40% | 10,00% |
| confidence `>=0,8` | 413 | 3,25% | 75,06% |

Các failure đáng chú ý:

- Crop chỉ có `2`, `3`, `5`, `9` đôi khi bị đọc thành chữ.
- Ký hiệu `≤`, đơn vị `m³` và `kVA` có substitution.
- Dòng biểu mẫu nhiều dấu chấm và scan degraded có thể sinh chuỗi dài sai.
- Một số dòng rất dài chạm giới hạn resize width 512.

## 6. Đánh giá phương án

### VietOCR pretrained

Ưu điểm: đã tích hợp, cải thiện dấu rất lớn, rollback đơn giản. Nhược điểm:
Transformer chậm và digit-line regression trên test khó.

### Fine-tune Paddle (không chọn cho V1)

Có thể giữ throughput và ưu thế số, nhưng phải thay Vietnamese dictionary/head,
train/export rồi chuyển checkpoint sang format/kiến trúc PytorchOCR safetensors
mà MinerU đang dùng. Rủi ro tích hợp cao hơn.

### Fine-tune VietOCR (không chọn cho V1)

Dùng lại adapter, vocab và checkpoint hiện có nhưng vẫn tạo thêm vòng đời dữ
liệu/checkpoint. Kết quả pretrained hiện tại đã đáp ứng mục tiêu tiếng Việt nên
V1 không triển khai phương án này.

### Hybrid recognizer (không chọn cho V1)

Mô phỏng dùng Paddle khi chuỗi số của hai recognizer bất đồng đạt CER 3,81%,
exact-line 75,18% và digit-line 95,32%. Đổi lại phải nạp/chạy hai recognizer,
tăng VRAM và latency. Phương án này chưa bật mặc định.

## 7. Kết luận vận hành

VietOCR Transformer pretrained là recognizer production cho route `lang=vi`.
Không fine-tune và không chạy hybrid trong nhánh này. Các workload có trường số
quan trọng phải bổ sung regression fixture theo domain; mọi thay đổi model về
sau đi qua benchmark, canary phát hành và rollback thông thường.

Chi tiết sơ đồ nằm trong [diagrams/](diagrams/).
