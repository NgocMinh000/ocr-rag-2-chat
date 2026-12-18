#!/usr/bin/env python3
"""Index lại bộ tài liệu đánh giá từ một thư mục dữ liệu engine vào một collection Qdrant riêng (GPU).

  .venv/bin/python tools/eval/index_eval_set.py --data data/runs/eval-index/engine-data --collection eval_chunks \\
      [--embed-headers] [--device cuda:0]

Lấy mọi job completed của thư mục dữ liệu; document_id = tên file không đuôi (như lúc tạo bộ câu hỏi).
--embed-headers: thí nghiệm, đưa header trang vào văn bản đem embed (Service 1 không làm vậy).
Không chạy khi Service 1 đang OCR trên cùng GPU nếu VRAM chật (BGE-M3 fp16 ~1.1 GB).
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path

from ocr_index import IndexConfig, index_result


def with_headers(unit: dict) -> str:
    headers = (unit.get("metadata") or {}).get("pageHeaders") or []
    return "\n".join([" · ".join(headers), unit["embedText"]]) if headers else unit["embedText"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--embed-headers", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.collection == "ocr_chunks":
        parser.error("không ghi đè collection của service")
    os.environ["OCR_ENGINE_QDRANT_COLLECTION"] = args.collection
    config = IndexConfig.from_env()
    store, embedder = config.store(), config.embedder(args.device)
    with sqlite3.connect(args.data / "engine.sqlite3") as db:
        jobs = db.execute("SELECT id, filename, result_path FROM jobs WHERE status='completed' AND index_state='indexed' "
                          "ORDER BY created_at").fetchall()
    for job_id, filename, result_path in jobs:
        info = index_result(args.data / result_path, embedder=embedder, store=store, document_id=Path(filename).stem,
                            job_id=job_id, filename=filename, embed_text=with_headers if args.embed_headers else None)
        print(f"{filename}: {info['points']} point")
    print(f"{args.collection}: {store.count()} point")


if __name__ == "__main__":
    main()
