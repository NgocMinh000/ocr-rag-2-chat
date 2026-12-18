"""Collection Qdrant cho chunk OCR: vector có tên "dense" (1024, cosine) và "sparse" (BGE-M3 lexical weights).

Mỗi chunk là một point, id = uuid5(document_id, unitId) nên index lại cùng tài liệu ghi đè đúng point cũ.
Tìm kiếm hybrid: lấy ứng viên từ cả dense và sparse rồi gộp bằng Reciprocal Rank Fusion của Qdrant.
"""
from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from .embedder import DIM, Embedding

NAMESPACE = uuid.UUID("5b0f8a52-3c1e-4a8e-9a43-0c2d7a6e9f11")  # cố định cho ocr-rag-2-chat
MODES = ("hybrid", "dense", "sparse")


def point_id(document_id: str, unit_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"{document_id}:{unit_id}"))


def sparse_vector(lexical: dict[int, float]) -> models.SparseVector:
    keys = sorted(lexical)
    return models.SparseVector(indices=keys, values=[float(lexical[k]) for k in keys])


class ChunkStore:
    def __init__(self, url: str = "http://127.0.0.1:6333", collection: str = "ocr_chunks", *,
                 client: QdrantClient | None = None, timeout: float = 30):
        self.collection = collection
        self.client = client or QdrantClient(url=url, timeout=timeout, prefer_grpc=False)

    def ensure(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
            on_disk_payload=True,
        )
        for field in ("document_id", "job_id"):
            self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    def replace_document(self, document_id: str, job_id: str, items: list[tuple[str, Embedding, dict[str, Any]]],
                         batch: int = 128) -> int:
        """Ghi các point của job này rồi mới xoá point cũ của cùng document (không có lúc tài liệu biến mất)."""
        self.ensure()
        points = [models.PointStruct(id=pid, vector={"dense": e.dense, "sparse": sparse_vector(e.sparse)}, payload=payload)
                  for pid, e, payload in items]
        for start in range(0, len(points), batch):
            self.client.upsert(self.collection, points[start:start + batch], wait=True)
        keep = [pid for pid, _, _ in items]
        stale = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
                              must_not=[models.HasIdCondition(has_id=keep)] if keep else [])
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=stale), wait=True)
        return len(points)

    def delete_document(self, document_id: str) -> None:
        if self.client.collection_exists(self.collection):
            selector = models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id))]))
            self.client.delete(self.collection, points_selector=selector, wait=True)

    def count(self, document_id: str | None = None) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        flt = None if document_id is None else models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchValue(value=document_id))])
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def search(self, query: Embedding, *, limit: int = 10, mode: str = "hybrid",
               document_ids: list[str] | None = None, candidates: int | None = None) -> list[dict[str, Any]]:
        if mode not in MODES:
            raise ValueError(f"mode phải là một trong {MODES}")
        if not self.client.collection_exists(self.collection):
            return []
        flt = None
        if document_ids:
            flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=list(document_ids)))])
        dense = models.Prefetch(query=query.dense, using="dense", limit=candidates or max(limit * 4, 40), filter=flt)
        sparse = models.Prefetch(query=sparse_vector(query.sparse), using="sparse",
                                 limit=candidates or max(limit * 4, 40), filter=flt)
        if mode == "hybrid":
            result = self.client.query_points(self.collection, prefetch=[dense, sparse],
                                              query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=True)
        else:
            chosen = dense if mode == "dense" else sparse
            result = self.client.query_points(self.collection, query=chosen.query, using=chosen.using, query_filter=flt,
                                              limit=limit, with_payload=True)
        return [{"id": str(p.id), "score": p.score, **(p.payload or {})} for p in result.points]
