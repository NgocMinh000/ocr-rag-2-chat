"""Truy hồi cho qa: BGE-M3 (CPU) → Qdrant hybrid/dense/sparse → rerank (bge-reranker-v2-m3) → gộp chunk liền kề.

Collection do Service 1 ghi; qa chỉ đọc. Hợp đồng payload: docs/RETRIEVAL.md; Source: service_contracts.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from service_contracts import EMBED_MODEL, Source

# Văn bản đưa cho reranker cùng câu hỏi (QA_RERANK_TEXT):
#   text     phần hiển thị của chunk
#   section  2 cấp mục cuối + text (giống embedText của Service 1)
#   header   header trang + 2 cấp mục cuối + text
RERANK_TEXTS = ("text", "section", "header")


def rerank_text(hit: dict[str, Any], kind: str) -> str:
    text = hit.get("text") or ""
    parts = []
    if kind == "header" and hit.get("page_headers"):
        parts.append(" · ".join(hit["page_headers"]))
    if kind in ("section", "header"):
        section = hit.get("section_path") or []
        context = " > ".join(section[-2:])
        if context and not any(text.startswith(title) for title in section):
            parts.append(context)
    return "\n".join(parts + [text])


def to_source(hit: dict[str, Any]) -> Source:
    return Source(id=hit["id"], document_id=hit["document_id"], job_id=hit.get("job_id"), filename=hit.get("filename") or "",
                  unit_ids=[hit["unit_id"]] if hit.get("unit_id") else [], kind=hit.get("kind"), text=hit.get("text") or "",
                  page=hit.get("page") or 0, bbox=hit.get("bbox"), bboxes=hit.get("bboxes") or ([hit["bbox"]] if hit.get("bbox") else None),
                  page_width=hit.get("page_width"), page_height=hit.get("page_height"),
                  section_path=hit.get("section_path") or [], page_headers=hit.get("page_headers") or [],
                  chunk_index=hit.get("chunk_index"), low_quality=bool(hit.get("low_quality")),
                  score=hit.get("score"), rerank_score=hit.get("rerank_score"))


def merge_adjacent(hits: list[dict[str, Any]]) -> list[Source]:
    """Gộp các hit cùng tài liệu, cùng trang, reading_order liên tiếp thành một nguồn. Giữ thứ tự theo hit tốt nhất
    của nhóm; văn bản trong nhóm theo thứ tự đọc. Hit không có reading_order đứng riêng."""
    groups: list[list[dict[str, Any]]] = []
    for hit in hits:
        order = hit.get("reading_order")
        target = None
        if order is not None:
            for group in groups:
                head = group[0]
                orders = [h["reading_order"] for h in group]
                if (head["document_id"] == hit["document_id"] and head.get("page") == hit.get("page")
                        and head.get("reading_order") is not None and order in (min(orders) - 1, max(orders) + 1)):
                    target = group
                    break
        if target is None:
            groups.append([hit])
        else:
            target.append(hit)
    sources = []
    for group in groups:
        best = group[0]
        if len(group) == 1:
            sources.append(to_source(best))
            continue
        ordered = sorted(group, key=lambda h: h["reading_order"])
        source = to_source(best)
        source.text = "\n".join(h.get("text") or "" for h in ordered)
        source.unit_ids = [h["unit_id"] for h in ordered if h.get("unit_id")]
        source.bboxes = [box for h in ordered for box in (h.get("bboxes") or ([h["bbox"]] if h.get("bbox") else []))]
        source.bbox = ordered[0].get("bbox")
        source.section_path = ordered[0].get("section_path") or []
        source.chunk_index = ordered[0].get("chunk_index")
        source.low_quality = any(h.get("low_quality") for h in group)
        sources.append(source)
    return sources


@dataclass
class Retrieval:
    sources: list[Source]
    candidates: int
    timing_ms: dict[str, float] = field(default_factory=dict)
    top_rerank: float | None = None           # điểm rerank cao nhất trước khi lọc (dùng cho ngưỡng dẫn chứng)


class Retriever:
    """embedder: ocr_index BGEM3Embedder (hoặc giả trong test); store: ocr_index ChunkStore; reranker: Reranker hoặc None."""

    def __init__(self, *, embedder, store, reranker=None, rerank_text_kind: str = "section"):
        if rerank_text_kind not in RERANK_TEXTS:
            raise ValueError(f"QA_RERANK_TEXT phải là một trong {RERANK_TEXTS}")
        self.embedder, self.store, self.reranker = embedder, store, reranker
        self.rerank_text_kind = rerank_text_kind

    def retrieve(self, query: str, *, limit: int, candidates: int, mode: str = "hybrid", rerank: bool = True,
                 document_ids: list[str] | None = None, min_rerank: float = 0.0,
                 clock: Callable[[], float] = time.monotonic) -> Retrieval:
        """min_rerank: bỏ nguồn có điểm rerank thấp hơn (chỉ /v1/answer dùng; /v1/retrieve trả đủ để debug/đánh giá)."""
        from ocr_index import search

        timing: dict[str, float] = {}
        started = clock()
        use_rerank = rerank and self.reranker is not None
        hits = search(query, embedder=self.embedder, store=self.store, limit=candidates if use_rerank else limit,
                      mode=mode, document_ids=document_ids)
        timing["retrieve"] = round((clock() - started) * 1000, 1)
        top = None
        if use_rerank and hits:
            started = clock()
            scores = self.reranker.score(query, [rerank_text(h, self.rerank_text_kind) for h in hits])
            timing["rerank"] = round((clock() - started) * 1000, 1)
            for hit, value in zip(hits, scores):
                hit["rerank_score"] = round(value, 6)
            hits.sort(key=lambda h: -h["rerank_score"])
            top = hits[0]["rerank_score"]
            hits = [h for h in hits if h["rerank_score"] >= min_rerank]
        sources = merge_adjacent(hits)[:limit]
        return Retrieval(sources=sources, candidates=len(hits), timing_ms=timing, top_rerank=top)

    def check_collection(self) -> dict[str, Any]:
        """ok khi collection chưa có (kho rỗng) hoặc point mẫu mang đúng embed_model."""
        client, name = self.store.client, self.store.collection
        if not client.collection_exists(name):
            return {"ok": True, "collection": name, "points": 0, "note": "collection chưa có (chưa index tài liệu nào)"}
        points, _ = client.scroll(name, limit=1, with_payload=["embed_model"], with_vectors=False)
        model = (points[0].payload or {}).get("embed_model") if points else None
        ok = model in (None, EMBED_MODEL)
        result = {"ok": ok, "collection": name, "points": self.store.count(), "embed_model": model}
        if not ok:
            result["error"] = f"collection embed bằng {model}, qa dùng {EMBED_MODEL}"
        return result
