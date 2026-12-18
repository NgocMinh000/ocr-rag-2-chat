# Third-party notices

## MinerU

Phần runtime trong thư mục `mineru/` được sao chép từ MinerU 3.4.0 và giữ nguyên
các copyright header. Điều khoản phân phối của MinerU nằm trong `LICENSE.md`.

Upstream: <https://github.com/opendatalab/MinerU>

## VietOCR

Gói nguồn tích hợp VietOCR qua dependency `vietocr==0.3.13` và bundle hai file
cấu hình kiến trúc/vocab tương thích. Gói **portable engine** riêng có bundle
checkpoint pretrained `vgg_transformer.pth` để cài đặt offline.

Upstream: <https://github.com/pbcquoc/vietocr>

License: Apache License 2.0, xem
<https://github.com/pbcquoc/vietocr/blob/master/LICENSE>.

Checkpoint mặc định được tải từ URL do dự án VietOCR công bố và kiểm tra
SHA-256 trước khi đóng gói. Người vận hành
chịu trách nhiệm kiểm tra điều khoản áp dụng cho model artifact trong môi trường
triển khai của mình.

## PP-LCNet_x1_0_doc_ori (tự xoay trang)

Tính năng tự xoay trang dùng model phân loại hướng tài liệu `PP-LCNet_x1_0_doc_ori`
của PaddlePaddle, bản ONNX. Model được tải lúc cài đặt bằng
`bin/fetch-orientation-model.sh` vào `models/doc_ori/` và không nằm trong git.
Bản tải được ghim theo commit Hugging Face `7330ab7039123e46af2dc03154b9969aa412c61d`
và SHA-256 `af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92`.

Upstream: <https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx>

License: Apache License 2.0.

## UVDoc và PP-OCRv5 mobile det (nắn phẳng trang cong)

Tính năng nắn phẳng ảnh chụp trang cong dùng hai model ONNX chạy trên CPU, tải lúc cài đặt bằng
`bin/fetch-dewarp-models.sh` vào `models/dewarp/` và không nằm trong git:

- `uvdoc_grid.onnx`: sinh từ `PaddlePaddle/UVDoc_onnx` (`inference.onnx`, commit Hugging Face
  `3bcf535371727d11e783101f79a504c68848aae3`, SHA-256
  `54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6`) bằng cách cắt graph tại tensor lưới
  `p2o.pd_op.add.41.0` (bỏ Resize + GridSample cuối). SHA-256 bản đã cắt:
  `125957d5469208fb2fe9b6b5b598d848a6b6b7522082edd6748840f120fa60db`.
  Upstream: <https://huggingface.co/PaddlePaddle/UVDoc_onnx>. UVDoc gốc: Verhoeven và cộng sự,
  "UVDoc: Neural Grid-based Document Unwarping" (SIGGRAPH Asia 2023).
- `det.onnx`: `PaddlePaddle/PP-OCRv5_mobile_det_onnx` (commit `e6f4fa85f00e168c862bc462aebca69eef9b3d3d`,
  SHA-256 `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d`), chỉ dùng để đo chữ cho cổng
  quyết định, không thay bộ phát hiện chữ của MinerU.
  Upstream: <https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx>

License: Apache License 2.0 (cả hai bản phát hành của PaddlePaddle).

## BGE-M3 (embedding)

Model `BAAI/bge-m3` (Chen và cộng sự, "BGE M3-Embedding: Multi-Lingual, Multi-Functionality,
Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", 2024), tải lúc cài đặt bằng
`bin/fetch-embedding-model.sh` vào `models/bge-m3/`, không nằm trong git. Ghim commit Hugging Face
`5617a9f61b028005a4858fdac845db406aefb181`, SHA-256 từng file trong script. Cách tính dense/sparse trong
`src/ocr_index/embedder.py` viết lại theo FlagEmbedding (MIT), không chép mã.

Upstream: <https://huggingface.co/BAAI/bge-m3>, <https://github.com/FlagOpen/FlagEmbedding>

## bge-reranker-v2-m3 (rerank, service qa)

Model `BAAI/bge-reranker-v2-m3` (cross-encoder khởi tạo từ BGE-M3), tải lúc cài đặt bằng
`bin/fetch-reranker-model.sh` vào `models/bge-reranker-v2-m3/`, không nằm trong git. Ghim commit Hugging Face
`953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, SHA-256 từng file trong script. Chạy bằng transformers
(`AutoModelForSequenceClassification`, sigmoid của logit như FlagReranker), không chép mã FlagEmbedding.

License: Apache License 2.0. Upstream: <https://huggingface.co/BAAI/bge-reranker-v2-m3>

License: MIT.

## Qdrant (vector store)

File chạy Qdrant v1.20.3 (`qdrant-x86_64-unknown-linux-musl.tar.gz`, SHA-256
`3d0dc4b50492afa37fb4657a605211e86c8e4c9ba53f31161f72ed5c60fc24a2`) tải lúc cài đặt bằng `bin/fetch-qdrant.sh`
vào `.venv/bin/qdrant`, không nằm trong git. Client Python `qdrant-client` cài từ PyPI.

Upstream: <https://github.com/qdrant/qdrant>, <https://github.com/qdrant/qdrant-client>

License: Apache License 2.0.

## Python dependencies

Các thư viện Python (FastAPI, Uvicorn, PyTorch, transformers, tokenizers, qdrant-client, …) cài từ PyPI theo
`pyproject.toml` và `config/constraints.txt`; license của từng gói tiếp tục áp dụng.
