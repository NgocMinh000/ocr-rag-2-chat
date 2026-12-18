# Đánh giá chất lượng và tốc độ

Công cụ ở `tools/eval/`, chạy bằng `.venv` từ thư mục gốc repo. Dữ liệu thử nằm trong `data/` (ngoài git).
Không chạy OCR bằng CLI khi server đang dùng GPU.

| Công cụ | Việc |
|---|---|
| `run_ocr_batch.sh IN OUT` | OCR từng file trong `IN` bằng CLI (`--parse-method ocr --debug`), bỏ qua file đã xong |
| `eval_gt.py --gt GT --units DIR` | So văn bản thân bài của chunk với ground truth MDPBench: CER, CER bỏ dấu, F1 từ |
| `make_viewer.py` | Trang HTML đối chiếu ảnh trang, khung chunk, văn bản thô và sau chuẩn hóa (+ CER/F1 nếu có GT) |
| `profile_ocr.py` | Thời gian từng bước OCR với model đã nạp sẵn (giống GPU worker) |
| `eval_retrieval.py --queries Q` | Gửi bộ câu hỏi tới `POST /v1/search` của server đang chạy; hit@k, recall@5, MRR@10 cho từng mode |

Ví dụ trên 10 trang mẫu:

```bash
tools/eval/run_ocr_batch.sh data/samples/viedoc data/runs/viedoc/ocr
.venv/bin/python -m ocr_chunking data/runs/viedoc/ocr/*/ --out data/runs/viedoc/chunks
.venv/bin/python tools/eval/eval_gt.py --gt data/samples/viedoc/mdpvi_gt.json --units data/runs/viedoc/chunks
.venv/bin/python tools/eval/make_viewer.py data/runs/viedoc/ocr/*/ --units data/runs/viedoc/chunks \
    --dest data/runs/viedoc/viewer --src-dir data/samples/viedoc --gt data/samples/viedoc/mdpvi_gt.json
python3 -m http.server -d data/runs/viedoc/viewer 8000
```

CER tính trên chuỗi đã chuẩn hóa, gộp khoảng trắng; thứ tự đọc khác đáp án cũng làm CER tăng, nên CER là cận
trên của lỗi nhận dạng. F1 từ (so túi từ) ít phụ thuộc thứ tự đọc hơn. Không tính bảng và header/footer.

## Dữ liệu mẫu (`data/samples/`)

| Thư mục | Nội dung |
|---|---|
| `viedoc/` | 10 ảnh trang digital tiếng Việt từ VieDocOCR-Benchmark (tập `mdpvi`, nguồn MDPBench, Apache-2.0): bài báo, sách, đề thi, báo cáo tài chính, slide, sách giáo khoa; `mdpvi_gt.json` là ground truth dạng OmniDocBench |
| `fulldoc/` | `ctu_6782.pdf`: bài báo 11 trang của Tạp chí Khoa học ĐH Cần Thơ; `ctu_6782.textlayer.json` (lớp chữ gốc của PDF, dùng làm đáp án) và `ctu_6782.pagesizes.json` |

## Kết quả (V100, 10–15/12/2026, chunk `ocr-chunk-v2`)

10 trang digital (OCR ép `ocr`), chấm bằng `eval_gt.py`:

| Trang | Ký tự GT | CER | F1 từ |
|---|---:|---:|---:|
| vi_academicpaper_17 | 2775 | 29.8% | 97.8% |
| vi_academicpaper_21 | 2246 | 1.0% | 97.9% |
| vi_book_49 | 843 | 10.8% | 93.1% |
| vi_exampaper_0 | 850 | 12.9% | 93.3% |
| vi_exampaper_3 | 1296 | 45.1% | 83.8% |
| vi_slide_11 | 403 | 16.1% | 89.0% |
| vi_slide_35 | 1094 | 6.1% | 96.7% |
| vi_textbook_38 | 1889 | 19.4% | 91.2% |
| vi_textbook_42 | 848 | 19.9% | 91.9% |
| **Trung bình theo ký tự** | 12244 | 18.8% | **93.9%** |

`vi_financialreport_46` không đo: chữ của trang nằm trong bảng. CER cao của `academicpaper_17` chủ yếu do thứ tự
đọc khác đáp án (F1 từ vẫn 97.8%); `exampaper_3` thấp cả hai chỉ số.

PDF thật 11 trang (`ctu_6782.pdf`, OCR ép `ocr`, so với lớp chữ của PDF): F1 từ 94.9%, CER 10.4%.

Thời gian (`profile_ocr.py`, lượt 2 khi model đã nạp, 10 trang): trung bình 7.1 s/trang (4.1–12.5 s).
Nạp model 16 s, warm-up 59 s (một lần khi khởi động server). Phần lớn thời gian là VietOCR:

| Bước | Trung bình (s/trang) |
|---|---:|
| Xoay trang + nắn phẳng (CPU) | 0.88 |
| Render trang thành ảnh | 0.40 |
| Layout (PP-DocLayout) | 0.14 |
| Nhận dạng công thức | 0.15 |
| Bảng (phân loại, hướng, cấu trúc) | 0.06 |
| Phát hiện dòng chữ (det) | 0.36 |
| **VietOCR nhận dạng dòng** | **4.54** |
| Dựng middle.json | 0.06 |

Số liệu cũ hơn: tự xoay trang và nắn phẳng ở [design/AUTO_ROTATE.md](design/AUTO_ROTATE.md),
[design/DEWARP.md](design/DEWARP.md); so sánh VietOCR với recognizer gốc ở
[design/VIETOCR_INTEGRATION.md](design/VIETOCR_INTEGRATION.md) và [results/](results/).

## Tìm kiếm

Bộ 40 câu hỏi tiếng Việt `data/eval/queries.jsonl` (ngoài git) trên 11 tài liệu mẫu (10 trang VieDoc +
`ctu_6782.pdf`, 128 chunk): 32 câu diễn đạt lại ý (paraphrase), 8 câu từ khóa. Mỗi câu ghi tài liệu và một
chuỗi mà chunk đúng phải chứa, nên chấm được cả khi chunk lại đổi `unitId`. Câu do người viết bộ đánh giá soạn
sau khi đọc các chunk, nên số đo lạc quan hơn câu hỏi thật của người dùng; dùng để so các mode và phát hiện
hồi quy, không phải ước lượng chất lượng ngoài thực tế.

```bash
bin/qdrant.sh &
OCR_ENGINE_DATA=$PWD/data/runs/eval-index/engine-data OCR_ENGINE_QDRANT_COLLECTION=eval_chunks \
  bin/serve.sh --host 127.0.0.1 --port 8780          # gửi 11 tài liệu, chờ index_state=indexed
.venv/bin/python tools/eval/eval_retrieval.py --queries data/eval/queries.jsonl --out data/eval/report.json
```

Kết quả 2026-12-15 (V100, BGE-M3 `5617a9f`, chunk `ocr-chunk-v2`, câu hỏi embed trên CPU):

| Mode | hit@1 | hit@5 | recall@5 | MRR@10 | Trung vị |
|---|---:|---:|---:|---:|---:|
| hybrid (RRF) | 0.800 | **1.000** | **1.000** | 0.887 | 204 ms |
| dense | **0.850** | 0.975 | 0.975 | **0.916** | 195 ms |
| sparse | 0.775 | 0.900 | 0.887 | 0.838 | 192 ms |

- Hybrid là mode duy nhất không trượt câu nào trong top 5; dense xếp đúng ở hạng 1 nhiều hơn một chút.
  Mặc định giữ `hybrid`.
- Sparse trượt các câu diễn đạt khác từ trong tài liệu ("năm yếu tố của ngũ hành", "mười thiên can"); với
  8 câu từ khóa cả ba mode đều hit@5 = 1.0.
- Dense trượt q02 (câu hỏi tóm tắt kết quả, chunk "TÓM TẮT" ở hạng 7, hạng 1 là đoạn "Tương quan…" cũng
  trả lời đúng ý). `vi_academicpaper_17` là một trang của chính bài `ctu_6782`, nên cả hai được chấp nhận.

## Rerank và ngưỡng dẫn chứng (service qa)

Bộ câu hỏi mở rộng ngày 18/12/2026 lên 65 câu (bản 40 câu giữ ở `data/eval/queries.v1.jsonl`): thêm 5 câu
`header` (chỉ rõ tên tạp chí, công ty và kỳ báo cáo, tên sách, vốn chỉ nằm ở header trang) và 20 câu `out_of_scope`
(`"answerable": false`, không có đáp án trong kho; 6 câu gần chủ đề để làm khó: tỷ giá Euro khi kho có slide về USD,
giống lúa ST25 khi kho có bài về màu gạo, hướng đặt bàn thờ khi kho có sách tử vi, doanh thu Vinamilk khi kho có báo
cáo tài chính…). Collection đánh giá được index lại để có `page_headers`.

```bash
.venv/bin/python tools/eval/index_eval_set.py --data data/runs/eval-index/engine-data --collection eval_chunks
QA_QDRANT_COLLECTION=eval_chunks bin/up.sh start qa        # chờ /health/ready
.venv/bin/python tools/eval/eval_retrieval.py --queries data/eval/queries.jsonl --target qa \
    --modes hybrid,hybrid+rerank --out data/eval/report-qa.json
```

Kết quả (V100, `bge-reranker-v2-m3` `953dc6f` fp16 trên GPU, 30 ứng viên, 45 câu có đáp án):

| Cấu hình | hit@1 | hit@5 | MRR@10 | Trung vị |
|---|---:|---:|---:|---:|
| hybrid (không rerank) | 0.800 | 1.000 | 0.893 | 190 ms |
| hybrid + rerank, văn bản `section` (mục + text) | **0.978** | 1.000 | **0.989** | 293 ms |
| hybrid + rerank, văn bản `text` | 0.978 | 1.000 | 0.989 | 295 ms |
| hybrid + rerank, văn bản `header` (header trang + mục + text) | 0.956 | 1.000 | 0.978 | 305 ms |

- Rerank đưa hit@1 từ 0.800 lên 0.978; chỉ q35 (vận chuyển thuốc qua màng) còn ở hạng 2. Rerank 30 ứng viên mất
  90–125 ms, chiếm ~1.5 GB VRAM.
- 5 câu `header` đều trong top 5 ngay cả khi không rerank: câu hỏi còn có từ khóa của nội dung. Thêm header vào
  văn bản rerank làm kém đi (một câu header tụt hạng, một câu có đáp án chỉ còn điểm 0.011), nên **không** đưa
  header vào văn bản rerank và **không** embed header; header chỉ đưa vào prompt (bước 5).
- Chọn `QA_RERANK_TEXT=section`: cùng độ đúng với `text` nhưng tách hai nhóm câu tốt hơn (dưới).

Điểm rerank cao nhất của mỗi câu (`section`): câu có đáp án thấp nhất **0.097** (h02, bảng số liệu tài chính),
10% thấp nhất ≤ 0.585, trung vị 0.987; câu ngoài phạm vi cao nhất **0.044** (o17, hướng đặt bàn thờ → đoạn ngũ
hành của sách tử vi), trung vị 0.002. Với `text`, một câu ngoài phạm vi lên 0.233.

| Ngưỡng `QA_EVIDENCE_THRESHOLD` | 0.01 | 0.02 | **0.05** | 0.1 | 0.2 | 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Câu có đáp án bị từ chối nhầm | 0 | 0 | **0** | 0.022 | 0.044 | 0.089 |
| Câu ngoài phạm vi bị từ chối đúng | 0.60 | 0.90 | **1.00** | 1.00 | 1.00 | 1.00 |

Chọn **0.05**: tách hết hai nhóm trên bộ này. Khoảng cách hẹp (0.044 với 0.097) và câu hỏi được soạn sau khi đọc
tài liệu, nên ngưỡng cần xem lại với câu hỏi thật ở bước 8; khi lệch, nên nghiêng về phía trả lời (LLM vẫn được
dặn nói "không đủ thông tin"). `QA_MIN_RERANK=0.02`: nguồn phụ dưới mức này không vào prompt (ví dụ câu về
anthocyanin: nguồn 1 được 0.991, các nguồn sau ≤ 0.029).

## Trả lời bằng LLM (service qa)

18/12/2026, `POST /v1/answer` với `options.debug=true`; Qwen3.5-4B fp16 (server `:8090`, transformers, không
stream), collection `eval_chunks`, rerank `section`, ngưỡng 0.05. 10 câu: 7 câu có đáp án lấy từ bộ đánh giá
(q01, q03, h01, h03 và ba câu về ngũ hành, Lê Hữu Trác, phổ EDX), 1 câu ngoài phạm vi (o15, tỷ giá Euro), 2 câu nối
tiếp có lịch sử (đại từ "ông ấy", "tương khắc thì sao?"). Script đo không nằm trong repo; lặp lại bằng cách gửi
các câu trên tới qa.

| | GPU rảnh | Service 1 đang OCR PDF 11 trang (`parse_method=ocr`, GPU 86–96%) |
|---|---:|---:|
| Trả lời đúng, có trích dẫn hợp lệ | 9/9 | 9/9 |
| Câu ngoài phạm vi bị từ chối (trước LLM) | 1/1, 0.3 s | 1/1, 0.3 s |
| Viết lại câu hỏi (2 câu), trung vị | 1.15 s | 0.95 s |
| Truy hồi (embed CPU + Qdrant), trung vị / lớn nhất | 191 / 326 ms | 214 / 593 ms |
| Rerank 30 ứng viên, trung vị / lớn nhất | 112 / 132 ms | 153 / 203 ms |
| LLM trả lời, trung vị / lớn nhất | 2.57 / 4.81 s | 2.45 / 4.81 s |
| Tổng, trung vị / lớn nhất | 3.56 / 5.08 s | 3.34 / 5.12 s |

- Prompt 650–2.630 token (ngân sách nguồn 2.500), câu trả lời 26–65 token; thời gian LLM tăng theo số token ra
  (~60 ms/token) nhiều hơn theo độ dài prompt. Không câu nào chạm `max_tokens`.
- Không câu nào thiếu trích dẫn hay trích số nguồn không tồn tại; số `[n]` trỏ đúng trang chứa đáp án (kể cả h01:
  bảng cân đối kế toán, trích nguồn [2] có header công ty).
- Câu nối tiếp: "Còn ông ấy được dẫn vào phủ chúa để làm gì?" → "Lê Hữu Trác được dẫn vào phủ chúa để làm gì?";
  "Vậy tương khắc thì sao?" → "Ngũ hành tương khắc thế nào?"; cả hai trả lời đúng.
- OCR chạy song song chỉ làm rerank chậm thêm ~40 ms; LLM không chậm đi rõ (V100 còn dư; LLM bị giới hạn bởi sinh
  từng token). Hàng đợi `queue` = 0 trong cả hai lượt vì không có người dùng khác của `:8090` lúc đo.
- Lỗi thấy được: câu "ngũ hành tương sinh" bỏ vế cuối "Thổ sinh Kim" dù nguồn (một bảng) có đủ. Chữ sai trong câu
  về quê Lê Hữu Trác là lỗi OCR có sẵn trong nguồn, LLM chép đúng nguồn.


## Hỏi đáp

18/12/2026, bước 8. `tools/eval/eval_qa.py` gửi từng câu của `data/eval/qa.jsonl` (ngoài git) tới `POST /v1/answer`
(JSON, `debug: true`), chấm tự động rồi ghi `report-*.json` và `grading-*.csv` (UTF-8 BOM, mở được bằng Excel) để
người chấm độ đúng. Qwen3.5-4B fp16 trên `:8090`, collection `eval_chunks` (11 tài liệu), `QA_ANALYZE=auto`.

```bash
.venv/bin/python tools/eval/eval_qa.py --url http://127.0.0.1:8782 --set data/eval/qa.jsonl \
  --out data/eval/report-answer.json --grading data/eval/grading-answer.csv [--only followup] [--label v2]
```

Bộ câu hỏi: 53 câu. 33 câu có đáp án (`answerable`), 10 câu nối tiếp có `history` (`followup`), 5 câu ngoài phạm vi
(`out_of_scope`: chủ đề không có trong kho), 5 câu "suýt trúng" (`near_miss`: hỏi một chi tiết mà tài liệu liên quan
không có, ví dụ diện tích BET của một mẫu chỉ có số EDX). Mỗi câu có `evidence` (đoạn văn trong chunk của đúng tài
liệu, đã kiểm tồn tại) và `keys` (regex các ý bắt buộc). **Lưu ý:** bộ câu hỏi do Claude soạn sau khi đọc tài liệu,
không phải người chưa đọc chunk như kế hoạch, nên cách hỏi gần với văn bản hơn câu hỏi thật; số đo dưới đây là cận
trên. Cần một bộ do người dùng thật soạn trước khi chốt chất lượng.

Chấm tự động: `answered` (status `answered`), `retrieved_doc` (đúng tài liệu trong `sources`), `cited_doc` (có trích
dẫn vào đúng tài liệu), `evidence` (một trích dẫn chứa đoạn `evidence`), `keys` (câu trả lời khớp mọi regex); với câu
ngoài phạm vi và suýt trúng: `refused` (status `insufficient_evidence` hoặc `clarify`).

| | v1 | v2 (sau sửa) |
|---|---:|---:|
| Có đáp án (33): trả lời / trích đúng tài liệu / đúng đoạn / đủ ý | 1.00 / 1.00 / 0.94 / 0.97 | 0.97 / 1.00 / 0.97 / 0.97 |
| Nối tiếp (10): trả lời / đúng đoạn / đủ ý | 0.90 / 0.90 / 0.80 | 1.00 / 1.00 / 0.90 |
| Ngoài phạm vi (5): từ chối | 1.00 (trước LLM) | 1.00 (trước LLM) |
| Suýt trúng (5): từ chối | 0.40 | 1.00 |
| Tổng p50 / p95 | 2.94 / 4.93 s | 2.91 / 6.32 s |
| LLM trả lời p50; viết lại câu hỏi p50 | 2.35 s; 1.27 s | 2.33 s; 1.18 s |

Prompt 532–3.078 token, câu trả lời 13–125 token (trung vị 35). Không lỗi, không câu nào chạm `max_tokens`.

Sửa giữa v1 và v2 (lỗi thấy ở v1):
- n07 **bịa**: hỏi diện tích BET, LLM trả "26,02 m²/g" là số %O của EDX. Thêm luật vào prompt: không lấy số của đại
  lượng khác; nếu nguồn chỉ có thông tin liên quan thì câu đầu nói rõ tài liệu không nêu.
- n08, n10: LLM nói "tài liệu không đề cập…" rồi vẫn trích dẫn, nên bị tính `answered`. `citations.soft_refusal`
  nhận dạng câu đầu kiểu "nguồn/tài liệu … không nêu/đề cập/cung cấp…" → `insufficient_evidence`, nhưng giữ văn bản
  của LLM và trích dẫn (người dùng thấy tài liệu có gì).
- f10: câu viết lại chép cả `[1]` từ lịch sử vào truy vấn. Bỏ `[n]` khỏi lịch sử gửi bước viết lại và khỏi kết quả.

Chấm tay v2 (Claude chấm, theo `grading-answer.csv`; đúng / đúng một phần / sai / bịa):
- Có đáp án: 31 đúng, 2 đúng một phần, 0 sai, 0 bịa.
  - a06: tự mâu thuẫn ("có tương quan… nhưng hoàn toàn không có sự tương quan"); chính tài liệu có câu mâu thuẫn
    ở mục 3.3.
  - a10: từ chối mềm kèm một phần thông tin; lý do chọn "Phước Ly có amylose trung bình" nằm ở chunk khác vì thứ tự
    đọc của OCR chen phần tài liệu tham khảo vào giữa đoạn.
- Nối tiếp: 9/10 đúng. f06 sai: kết luận "giảm" trong khi 207.756.025.134 > 202.353.239.327 (so sánh số lớn).
- Ngoài phạm vi + suýt trúng: 10/10 từ chối, câu từ chối mềm giải thích đúng tài liệu có gì và thiếu gì; 0 bịa.

`QA_ANALYZE=auto` so với `off` trên 10 câu nối tiếp (`report-answer-followup-off.json`):

| | auto | off |
|---|---:|---:|
| Đủ ý | 9/10 | 8/10 |
| Tổng p50 / lớn nhất | 3.75 / 7.39 s | 2.12 / 8.08 s |

Với `off`, f07 ("Ngoài chuyện lãi suất còn yếu tố nào khác?") bị từ chối vì truy hồi bằng câu mơ hồ không ra đúng đoạn; f06 sai như trên.
Giữ `auto`: thêm ~1.2 s cho câu có lịch sử, đổi lại câu nối tiếp mơ hồ vẫn tìm đúng.

Smoke đầu-cuối (`bin/smoke-chat.sh`, cả bộ qua `bin/up.sh`): upload `ctu_6782.pdf` → ready sau 20 s → trả lời
"Phước Ly và Ngự" [1][2] sau 2.9 s → ảnh trang 200 → dọn dẹp; tổng 25 s, OK.

Lỗi điển hình và việc tiếp:
- So sánh số lớn và suy luận nhiều bước (f06): mô hình 4B yếu; cân nhắc mô hình lớn hơn hoặc bật thinking cho câu
  có so sánh, đo lại độ trễ.
- Thông tin bị tách chunk do thứ tự đọc OCR (a10): xem lại thứ tự đọc quanh tài liệu tham khảo ở Service 1.
- Tài liệu tự mâu thuẫn (a06): LLM chép lại; chấp nhận, trích dẫn cho người dùng tự kiểm.
- Bộ câu hỏi do người thật soạn mà không đọc chunk; thêm câu hỏi về bảng số liệu tài chính và câu nhiều tài liệu.
