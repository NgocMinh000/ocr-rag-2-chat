"""Kết quả OCR → chunk (ocr_chunking) → embedding BGE-M3 → Qdrant; và tìm kiếm ngược lại.

Câu truy vấn đi qua cùng clean_text như văn bản (NFC, thống nhất dấu thanh oa/oe/uy) trước khi embed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ocr_chunking import chunk_result
from ocr_chunking.normalize import clean_text

from .embedder import BGEM3Embedder, Embedding
from .store import ChunkStore, point_id

EMBED_MODEL = "BAAI/bge-m3@5617a9f"


@dataclass(frozen=True)
class IndexConfig:
    model_dir: Path
    qdrant_url: str = "http://127.0.0.1:6333"
    collection: str = "ocr_chunks"
    batch_size: int = 32
    max_length: int = 512

    @classmethod
    def from_env(cls, bundle: Path | None = None) -> "IndexConfig":
        root = Path(bundle or os.environ.get("OCR_ENGINE_BUNDLE") or Path(__file__).resolve().parents[2])
        return cls(model_dir=Path(os.environ.get("OCR_ENGINE_EMBED_MODEL") or root / "models/bge-m3"),
                   qdrant_url=os.environ.get("OCR_ENGINE_QDRANT_URL", "http://127.0.0.1:6333"),
                   collection=os.environ.get("OCR_ENGINE_QDRANT_COLLECTION", "ocr_chunks"),
                   batch_size=int(os.environ.get("OCR_ENGINE_EMBED_BATCH_SIZE", "32")))

    def embedder(self, device: str, threads: int | None = None) -> BGEM3Embedder:
        return BGEM3Embedder(self.model_dir, device=device, batch_size=self.batch_size, max_length=self.max_length,
                             threads=threads)

    def store(self) -> ChunkStore:
        return ChunkStore(self.qdrant_url, self.collection)


def payload(unit: dict[str, Any], *, document_id: str, job_id: str, filename: str) -> dict[str, Any]:
    meta = unit.get("metadata") or {}
    return {
        "document_id": document_id, "job_id": job_id, "filename": filename,
        "unit_id": unit["unitId"], "kind": unit["kind"], "text": unit["text"],
        "page": unit["pageIndex"], "bbox": unit["bbox"], "bboxes": meta.get("bboxes"),
        "page_width": unit["pageWidth"], "page_height": unit["pageHeight"],
        "section_path": meta.get("sectionPath") or [], "page_headers": meta.get("pageHeaders") or [],
        "reading_order": unit["readingOrder"],
        "chunk_index": unit["chunkIndex"], "chunk_count": unit["chunkCount"],
        "low_quality": bool(meta.get("lowQuality")), "policy": meta.get("policy"), "embed_model": EMBED_MODEL,
    }


def page_count(result_dir: Path, pages_with_content: list[int]) -> int:
    """Số trang của tài liệu: content_list_v2.json của MinerU có một danh sách mỗi trang (kể cả trang trắng)."""
    try:
        per_page = json.loads((result_dir / "content_list_v2.json").read_text(encoding="utf-8"))
        if isinstance(per_page, list):
            return len(per_page)
    except (OSError, ValueError):
        pass
    return max(pages_with_content, default=-1) + 1


def index_result(result_dir: Path, *, embedder: BGEM3Embedder, store: ChunkStore, document_id: str, job_id: str,
                 filename: str, embed_text: Callable[[dict[str, Any]], str] | None = None) -> dict[str, Any]:
    """Index một thư mục kết quả engine; thay toàn bộ point cũ của document_id. Trả thông tin để lưu vào job.

    embed_text: chỉ dùng cho thí nghiệm (tools/eval), thay văn bản đem embed của mỗi unit; mặc định unit["embedText"].
    """
    started = time.monotonic()
    chunks = chunk_result(Path(result_dir))
    units = chunks["units"]
    vectors = embedder.encode([(embed_text or (lambda u: u["embedText"]))(u) for u in units]) if units else []
    embed_seconds = time.monotonic() - started
    items = [(point_id(document_id, u["unitId"]), v, payload(u, document_id=document_id, job_id=job_id, filename=filename))
             for u, v in zip(units, vectors)]
    written = store.replace_document(document_id, job_id, items)
    return {"points": written, "pages": page_count(Path(result_dir), chunks["pages"]), "collection": store.collection, "embed_model": EMBED_MODEL, "policy": chunks["policy"],
            "token_counter": chunks["tokenCounter"], "embed_seconds": round(embed_seconds, 3),
            "seconds": round(time.monotonic() - started, 3)}


def embed_query(embedder: BGEM3Embedder, query: str) -> Embedding:
    return embedder.encode([clean_text(query)])[0]


def search(query: str, *, embedder: BGEM3Embedder, store: ChunkStore, limit: int = 10, mode: str = "hybrid",
           document_ids: list[str] | None = None) -> list[dict[str, Any]]:
    return store.search(embed_query(embedder, query), limit=limit, mode=mode, document_ids=document_ids)
