"""qa phần truy hồi: rerank, gộp chunk liền kề, kiểm collection, /v1/retrieve. Không cần GPU hay Qdrant thật."""
import re

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from ocr_index import index_result
from ocr_index.store import ChunkStore
from qa_service.app import create_app
from qa_service.retrieval import Retriever, merge_adjacent, rerank_text
from qa_service.settings import Settings
from service_contracts import EMBED_MODEL
from test_index import FakeEmbedder, result_dir


class FakeReranker:
    """Điểm = tỷ lệ từ của câu hỏi có trong đoạn; ghi lại văn bản nhận được."""

    def __init__(self):
        self.seen = []

    def score(self, query, texts):
        self.seen.extend(texts)
        words = set(re.findall(r"\w+", query.lower()))
        return [len(words & set(re.findall(r"\w+", t.lower()))) / (len(words) or 1) for t in texts]


@pytest.fixture
def store(tmp_path):
    chunks = ChunkStore(collection="qa_test", client=QdrantClient(":memory:"))
    embedder = FakeEmbedder()
    index_result(result_dir(tmp_path, "a"), embedder=embedder, store=chunks, document_id="doc-a", job_id="ja", filename="a.pdf")
    index_result(result_dir(tmp_path, "b"), embedder=embedder, store=chunks, document_id="doc-b", job_id="jb", filename="b.pdf")
    return chunks


def hit(order, page=0, doc="d", score=0.5, **extra):
    return {"id": f"p{order}", "document_id": doc, "filename": "x.pdf", "unit_id": f"u{order}", "text": f"đoạn {order}",
            "page": page, "reading_order": order, "bbox": [order, 0, 1, 1], "score": score, **extra}


def test_rerank_text_kinds():
    h = {"text": "Tổng tài sản 1.234 tỷ", "section_path": ["A", "B", "C"], "page_headers": ["MEKONG QUÝ 2"]}
    assert rerank_text(h, "text") == "Tổng tài sản 1.234 tỷ"
    assert rerank_text(h, "section") == "B > C\nTổng tài sản 1.234 tỷ"
    assert rerank_text(h, "header") == "MEKONG QUÝ 2\nB > C\nTổng tài sản 1.234 tỷ"
    assert rerank_text({"text": "C: nội dung", "section_path": ["C"]}, "section") == "C: nội dung"  # không lặp tiêu đề


def test_merge_adjacent():
    sources = merge_adjacent([hit(5, score=0.9), hit(9), hit(4), hit(6, page=1), hit(3, doc="e"), {**hit(7), "reading_order": None}])
    assert [s.unit_ids for s in sources] == [["u4", "u5"], ["u9"], ["u6"], ["u3"], ["u7"]]
    assert sources[0].text == "đoạn 4\nđoạn 5" and sources[0].id == "p5" and sources[0].bbox == [4, 0, 1, 1]
    assert sources[0].bboxes == [[4, 0, 1, 1], [5, 0, 1, 1]] and sources[0].score == 0.9


def test_retriever_rerank_filter_and_limit(store):
    reranker = FakeReranker()
    retriever = Retriever(embedder=FakeEmbedder(), store=store, reranker=reranker)
    found = retriever.retrieve("phương pháp DPPH đo hoạt tính chống oxy hóa", limit=3, candidates=8, min_rerank=0.5)
    assert found.top_rerank == 1.0 and found.sources[0].rerank_score == 1.0 and "DPPH" in found.sources[0].text
    assert all(s.rerank_score >= 0.5 for s in found.sources) and len(found.sources) <= 3
    assert set(found.timing_ms) == {"retrieve", "rerank"}
    assert reranker.seen and all(t.startswith("Mục ") for t in reranker.seen)  # mặc định section: text đã mở đầu bằng tiêu đề
    plain = retriever.retrieve("DPPH", limit=2, candidates=8, rerank=False, document_ids=["doc-b"])
    assert plain.top_rerank is None and all(s.rerank_score is None and s.document_id == "doc-b" for s in plain.sources)
    with pytest.raises(ValueError):
        Retriever(embedder=None, store=store, rerank_text_kind="bm25")


def test_check_collection(store):
    retriever = Retriever(embedder=FakeEmbedder(), store=store)
    assert retriever.check_collection() == {"ok": True, "collection": "qa_test", "points": 8, "embed_model": EMBED_MODEL}
    empty = Retriever(embedder=None, store=ChunkStore(collection="none", client=QdrantClient(":memory:")))
    assert empty.check_collection()["ok"] and empty.check_collection()["points"] == 0
    store.client.set_payload("qa_test", {"embed_model": "other@1"}, points=[p.id for p in store.client.scroll("qa_test", limit=100)[0]])
    bad = retriever.check_collection()
    assert not bad["ok"] and "other@1" in bad["error"]


def qdrant_up():
    return httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200) if r.url.port == 6333 else httpx.Response(503)))


def test_api_retrieve(tmp_path, store):
    retriever = Retriever(embedder=FakeEmbedder(), store=store, reranker=FakeReranker())
    with TestClient(create_app(Settings(bundle=tmp_path), http=qdrant_up(), retriever=retriever)) as client:
        ready = client.get("/health/ready").json()
        assert ready["status"] == "ready" and ready["checks"]["collection"]["points"] == 8
        body = client.post("/v1/retrieve", json={"query": "thủ đô Việt Nam", "limit": 2}).json()
        assert len(body["results"]) <= 2 and "Hà Nội" in body["results"][0]["text"]
        assert body["top_rerank"] is not None and set(body["timing_ms"]) == {"retrieve", "rerank"}
        assert body["results"][0]["page_headers"] == [] and body["results"][0]["unit_ids"]
        only_b = client.post("/v1/retrieve", json={"query": "lúa gạo", "rerank": False, "document_ids": ["doc-b"]}).json()
        assert only_b["top_rerank"] is None and {r["document_id"] for r in only_b["results"]} == {"doc-b"}
        assert client.post("/v1/retrieve", json={"query": ""}).status_code == 422
        assert client.post("/v1/retrieve", json={"query": "x", "extra": 1}).status_code == 422


def test_api_models_missing_is_503(tmp_path):
    with TestClient(create_app(Settings(bundle=tmp_path, rerank=False), http=qdrant_up())) as client:
        response = client.post("/v1/retrieve", json={"query": "x"})
        assert response.status_code == 503 and "BGE-M3" in response.json()["detail"]
        ready = client.get("/health/ready")
        assert ready.status_code == 503 and "BGE-M3" in ready.json()["checks"]["models"]["error"]
