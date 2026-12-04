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
`bin/fetch-orientation-model.sh` vào `models-extra/doc_ori/` và không nằm trong git.
Bản tải được ghim theo commit Hugging Face `7330ab7039123e46af2dc03154b9969aa412c61d`
và SHA-256 `af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92`.

Upstream: <https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx>

License: Apache License 2.0.

## Service dependencies

Lớp dịch vụ khai báo các dependency runtime trong `service/pyproject.toml`, gồm
FastAPI, aio-pika, asyncpg, redis-py, boto3 và prometheus-client. Các container
PostgreSQL, RabbitMQ, Redis và MinIO sử dụng image upstream được pin trong
`deploy/compose.yaml`; license và thông báo của từng image tiếp tục áp dụng.
