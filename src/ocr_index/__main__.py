"""CLI: index thư mục kết quả engine vào Qdrant, hoặc tìm kiếm.

  .venv/bin/python -m ocr_index index RESULT_DIR... [--document-id ID]   (GPU; không chạy khi server đang dùng GPU)
  .venv/bin/python -m ocr_index search "câu hỏi" [--limit 5] [--mode hybrid|dense|sparse] [--device cpu]
  .venv/bin/python -m ocr_index stats
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import IndexConfig, index_result, search
from .store import MODES


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index", help="index thư mục kết quả (content_list.json + manifest.json)")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--document-id", help="chỉ dùng khi index một thư mục; mặc định là tên thư mục")
    p.add_argument("--device", default="cuda:0")
    s = sub.add_parser("search", help="tìm chunk theo câu hỏi")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--mode", choices=MODES, default="hybrid")
    s.add_argument("--document-id", action="append", dest="document_ids")
    s.add_argument("--device", default="cpu")
    s.add_argument("--json", action="store_true")
    sub.add_parser("stats", help="số point trong collection")
    args = ap.parse_args(argv)
    config = IndexConfig.from_env()
    store = config.store()
    if args.command == "stats":
        print(json.dumps({"collection": config.collection, "url": config.qdrant_url, "points": store.count()}))
        return 0
    if args.command == "index":
        if args.document_id and len(args.results) > 1:
            ap.error("--document-id chỉ dùng với một thư mục")
        embedder = config.embedder(args.device)
        for result in args.results:
            if not (result / "content_list.json").is_file():
                print(f"bỏ qua {result}: không có content_list.json", file=sys.stderr)
                continue
            manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8")) if (result / "manifest.json").is_file() else {}
            info = index_result(result, embedder=embedder, store=store, document_id=args.document_id or result.name,
                                job_id=result.name, filename=(manifest.get("input") or {}).get("name") or result.name)
            print(f"{result.name}: {info['points']} point, embed {info['embed_seconds']} s")
        return 0
    embedder = config.embedder(args.device, threads=4 if args.device == "cpu" else None)
    hits = search(args.query, embedder=embedder, store=store, limit=args.limit, mode=args.mode, document_ids=args.document_ids)
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=1))
    for rank, h in enumerate(hits, 1):
        print(f"{rank}. [{h['score']:.4f}] {h['filename']} tr.{h['page'] + 1} ({h['kind']}): {h['text'][:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
