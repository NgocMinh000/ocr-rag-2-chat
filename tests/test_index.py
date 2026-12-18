"""Index/tìm kiếm không cần GPU hay Qdrant thật: embedder giả (băm từ) + QdrantClient(":memory:")."""
import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from mineru_vietocr_engine.server import create_app
from mineru_vietocr_engine.settings import Settings
from mineru_vietocr_engine.store import Conflict, Store
from ocr_index import index_result, search
from ocr_index.embedder import DIM, Embedding
from ocr_index.store import ChunkStore, point_id

PARAGRAPHS = [
    "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam.",
    "Phương pháp DPPH được dùng để đo hoạt tính chống oxy hóa của dịch chiết lá.",
    "Doanh thu quý ba năm 2023 tăng mười hai phần trăm so với cùng kỳ.",
    "Lúa gạo là cây lương thực chính ở đồng bằng sông Cửu Long.",
]


class FakeEmbedder:
    """Túi từ băm: dense chuẩn hóa L2, sparse = số lần xuất hiện. Đủ để kiểm tra luồng và lọc."""

    def encode(self, texts):
        out = []
        for text in texts:
            words = re.findall(r"\w+", text.lower())
            sparse, dense = {}, [0.0] * DIM
            for word in words:
                h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                sparse[h % 250000] = sparse.get(h % 250000, 0.0) + 1.0
                dense[h % DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in dense)) or 1.0
            out.append(Embedding([v / norm for v in dense], sparse))
        return out

    def details(self):
        return {"model": "fake"}


@pytest.fixture
def chunks():
    return ChunkStore(collection="test_chunks", client=QdrantClient(":memory:"))


def result_dir(tmp_path, name="job"):
    folder = tmp_path / name
    folder.mkdir()
    items = []
    for page, text in enumerate(PARAGRAPHS):
        items += [{"type": "title", "text": f"Mục {page + 1}", "text_level": 1, "page_idx": page},
                  {"type": "text", "text": text, "page_idx": page, "bbox": [100, 100, 900, 200]}]
    (folder / "content_list.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return folder


def test_index_search_and_replace(tmp_path, chunks):
    embedder = FakeEmbedder()
    folder = result_dir(tmp_path)
    info = index_result(folder, embedder=embedder, store=chunks, document_id="doc-a", job_id="j1", filename="a.pdf")
    assert info["points"] > 0 and chunks.count("doc-a") == info["points"]
    assert info["embed_model"].startswith("BAAI/bge-m3")
    index_result(result_dir(tmp_path, "other"), embedder=embedder, store=chunks, document_id="doc-b", job_id="j2", filename="b.pdf")

    assert info["points"] == len(PARAGRAPHS) and info["pages"] == len(PARAGRAPHS)
    (folder / "content_list_v2.json").write_text(json.dumps([[]] * 7))  # có trang trắng cuối: đếm theo MinerU
    assert index_result(folder, embedder=embedder, store=chunks, document_id="doc-a", job_id="j1", filename="a.pdf")["pages"] == 7
    for mode in ("hybrid", "dense", "sparse"):
        hits = search("đo hoạt tính chống oxy hóa", embedder=embedder, store=chunks, limit=3, mode=mode, document_ids=["doc-a"])
        assert hits and all(h["document_id"] == "doc-a" for h in hits)
        assert "DPPH" in hits[0]["text"] and hits[0]["page"] == 1 and hits[0]["text"].startswith("Mục 2")
    hit = hits[0]
    assert hit["id"] == point_id("doc-a", hit["unit_id"]) and {"page", "bbox", "section_path"} <= hit.keys()

    # Index lại cùng tài liệu: ghi đè đúng point, không nhân đôi.
    again = index_result(folder, embedder=embedder, store=chunks, document_id="doc-a", job_id="j3", filename="a.pdf")
    assert chunks.count("doc-a") == again["points"] == info["points"]
    # Lần OCR mới ít chunk hơn: point cũ không còn trong kết quả mới bị xoá, tài liệu khác giữ nguyên.
    (folder / "content_list.json").write_text('[{"type": "text", "text": "Chỉ còn một đoạn.", "page_idx": 0}]', encoding="utf-8")
    index_result(folder, embedder=embedder, store=chunks, document_id="doc-a", job_id="j4", filename="a.pdf")
    assert chunks.count("doc-a") == 1 and chunks.count("doc-b") == info["points"]
    chunks.delete_document("doc-b")
    assert chunks.count() == 1
    with pytest.raises(ValueError):
        chunks.search(embedder.encode(["x"])[0], mode="bm25")


def test_store_index_lifecycle(tmp_path):
    store = Store(tmp_path / "data")
    base = dict(document_id="d", filename="a.txt", suffix=".txt", size=1, input_sha256="0", parse_method="auto", inspection=False)
    for job_id, requested in (("a" * 32, None), ("b" * 32, 0), ("c" * 32, 1)):
        store.create({**base, "id": job_id, "index_requested": requested}, job_id, job_id, 10)
        assert store.claim("w")["id"] == job_id
        store.finish(job_id, "w", status="completed", manifest={}, result_path="x", index_default=False)
    assert [store.get(c * 32)["index_state"] for c in "abc"] == ["skipped", "skipped", "pending"]
    assert store.claim_index()["id"] == "c" * 32 and store.claim_index() is None
    assert store.get("c" * 32)["index_state"] == "indexing"
    assert store.recover_index() == 1 and store.get("c" * 32)["index_state"] == "pending"
    store.claim_index()
    assert store.set_index("c" * 32, "indexed", {"points": 3}, only_from=("indexing",))
    assert store.get("c" * 32)["index_info"] == {"points": 3}
    assert not store.set_index("c" * 32, "failed", only_from=("indexing",))  # không ghi đè kết quả đã xong
    store.request_index("a" * 32)
    assert store.get("a" * 32)["index_state"] == "pending"
    # Job chưa xong: ghi nhớ yêu cầu, index khi hoàn tất dù server mặc định tắt.
    store.create({**base, "id": "d" * 32}, "k-d", "f-d", 10)
    assert store.request_index("d" * 32)["index_requested"] is True
    store.claim("w")
    store.finish("d" * 32, "w", status="failed", code="X", error="x")
    assert store.get("d" * 32)["index_state"] is None
    with pytest.raises(Conflict):
        store.request_index("d" * 32)
    assert store.index_counts() == {"skipped": 1, "indexed": 1, "pending": 1}


def test_store_migrates_schema_3(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with sqlite3.connect(data / "engine.sqlite3") as db:
        db.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL, document_id TEXT NOT NULL, filename TEXT NOT NULL, suffix TEXT NOT NULL, size INTEGER NOT NULL, input_sha256 TEXT NOT NULL, parse_method TEXT NOT NULL, inspection INTEGER NOT NULL, auto_rotate INTEGER, dewarp INTEGER, status TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, worker_id TEXT, lease_until REAL, result_path TEXT, manifest TEXT, error TEXT, error_code TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, started_at REAL, finished_at REAL)")
        db.execute("INSERT INTO jobs (id,idempotency_key,fingerprint,document_id,filename,suffix,size,input_sha256,parse_method,inspection,status,created_at,updated_at) VALUES ('old','k','f','d','a.txt','.txt',1,'0','auto',0,'completed',0,0)")
        db.execute("PRAGMA user_version=3")
    store = Store(data)
    job = store.get("old")
    assert job["index_state"] is None and job["index_requested"] is None and job["index_info"] is None
    with store.connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 4


def test_api_index_option_search_and_reindex(tmp_path, chunks):
    embedder = FakeEmbedder()
    index_result(result_dir(tmp_path), embedder=embedder, store=chunks, document_id="doc-a", job_id="j1", filename="a.pdf")
    settings = Settings(tmp_path / "bundle", tmp_path / "data", allowed_hosts=("testserver",), max_bytes=1024)
    app = create_app(settings, supervise=False, searcher=(embedder, chunks))
    app.state.store.heartbeat("test", "ready", {})
    with TestClient(app) as c:
        def submit(key, **params):
            return c.post("/v1/ocr/jobs", params={"filename": "a.txt", **params}, content="Tiếng Việt".encode(),
                          headers={"Idempotency-Key": key})
        job = submit("one", index="false").json()
        assert job["index_requested"] is False and job["index_state"] is None
        assert submit("one").status_code == 409  # index thuộc fingerprint
        assert submit("one", index="false").status_code == 200
        queued = c.post(f"/v1/ocr/jobs/{job['id']}/index")
        assert queued.status_code == 202 and queued.json()["index_requested"] is True
        assert c.post("/v1/ocr/jobs/" + "f" * 32 + "/index").status_code == 404

        response = c.post("/v1/search", json={"query": "thủ đô Việt Nam", "limit": 2})
        body = response.json()
        assert response.status_code == 200 and body["mode"] == "hybrid" and len(body["results"]) == 2
        assert "Hà Nội" in body["results"][0]["text"]
        assert {"score", "document_id", "job_id", "unit_id", "text", "page", "bbox"} <= body["results"][0].keys()
        assert c.post("/api/search", json={"query": "x", "document_ids": ["none"]}).json()["results"] == []
        assert c.post("/v1/search", json={"query": ""}).status_code == 422
        assert c.post("/v1/search", json={"query": "x", "mode": "bm25"}).status_code == 422
        assert c.post("/v1/search", json={"query": "x", "limit": 51}).status_code == 422
        assert c.get("/api/health").json()["search"]["loaded"] is True


def test_search_unavailable_is_503(tmp_path):
    settings = Settings(tmp_path / "bundle", tmp_path / "data", allowed_hosts=("testserver",))
    with TestClient(create_app(settings, supervise=False)) as c:  # bundle không có models/bge-m3
        response = c.post("/v1/search", json={"query": "thủ đô"})
        assert response.status_code == 503 and "BGE-M3" in response.json()["detail"]
        assert "BGE-M3" in c.get("/api/health").json()["search"]["error"]


def completed_job(store, job_id, document_id, index_state="indexed"):
    base = dict(filename="a.txt", suffix=".txt", size=1, input_sha256="0", parse_method="auto", inspection=False)
    store.create({**base, "id": job_id, "document_id": document_id}, job_id, job_id, 10)
    assert store.claim("w")["id"] == job_id
    store.finish(job_id, "w", status="completed", manifest={}, result_path="x", index_default=True)
    if index_state != "pending":
        store.claim_index()
        store.set_index(job_id, index_state, {"points": 4}, only_from=("indexing",))


def test_api_delete_document(tmp_path, chunks):
    embedder = FakeEmbedder()
    for doc in ("doc-a", "doc-b"):
        index_result(result_dir(tmp_path, doc), embedder=embedder, store=chunks, document_id=doc, job_id=doc, filename="a.pdf")
    settings = Settings(tmp_path / "bundle", tmp_path / "data", allowed_hosts=("testserver",))
    app = create_app(settings, supervise=False, searcher=(embedder, chunks))
    store = app.state.store
    completed_job(store, "a" * 32, "doc-a")
    completed_job(store, "b" * 32, "doc-b", index_state="pending")
    with TestClient(app) as c:
        response = c.delete("/v1/documents/doc-a")
        assert response.status_code == 200
        assert response.json() == {"document_id": "doc-a", "deleted_points": 4, "jobs": 1, "jobs_marked": 1}
        assert chunks.count("doc-a") == 0 and chunks.count("doc-b") == 4
        assert store.get("a" * 32)["index_state"] == "deleted" and store.get("a" * 32)["index_info"] is None
        assert c.delete("/v1/documents/doc-a").json()["deleted_points"] == 0  # job vẫn còn: xóa lại không lỗi
        assert c.delete("/v1/documents/doc-b").status_code == 409  # đang chờ index: index sau sẽ ghi lại chunk
        assert chunks.count("doc-b") == 4
        assert c.delete("/v1/documents/nope").status_code == 404
        # Chunk có trong Qdrant nhưng không có job (index bằng CLI) vẫn xóa được.
        index_result(result_dir(tmp_path, "cli"), embedder=embedder, store=chunks, document_id="doc-cli", job_id="x", filename="a.pdf")
        assert c.delete("/v1/documents/doc-cli").json() == {"document_id": "doc-cli", "deleted_points": 4, "jobs": 0, "jobs_marked": 0}
        # Index lại tài liệu đã xóa là yêu cầu tường minh: được phép.
        assert c.post("/v1/ocr/jobs/" + "a" * 32 + "/index").json()["index_state"] == "pending"
        assert c.get("/api/health").json()["index"]["jobs"] == {"pending": 2}


def test_api_delete_document_vector_store_down(tmp_path):
    class Down:
        def count(self, document_id):
            raise ConnectionError("qdrant down")

    settings = Settings(tmp_path / "bundle", tmp_path / "data", allowed_hosts=("testserver",))
    app = create_app(settings, supervise=False, searcher=(FakeEmbedder(), Down()))
    completed_job(app.state.store, "a" * 32, "doc-a")
    with TestClient(app) as c:
        response = c.delete("/v1/documents/doc-a")
        assert response.status_code == 503 and "qdrant down" in response.json()["detail"]
    assert app.state.store.get("a" * 32)["index_state"] == "indexed"  # chưa xóa được thì không đánh dấu


def test_search_off(tmp_path, chunks):
    settings = Settings(tmp_path / "bundle", tmp_path / "data", allowed_hosts=("testserver",), search=False)
    with TestClient(create_app(settings, supervise=False)) as c:
        response = c.post("/v1/search", json={"query": "thủ đô"})
        assert response.status_code == 404 and "OCR_ENGINE_SEARCH=off" in response.json()["detail"]
        health = c.get("/api/health").json()
        assert health["search"] == {"enabled": False, "loaded": False, "error": None, "jobs": {}}
        assert health["index"]["enabled"] is True


def test_search_switch_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_ENGINE_BUNDLE", str(tmp_path))
    monkeypatch.setenv("OCR_ENGINE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("OCR_ENGINE_SEARCH", "off")
    assert Settings.from_env().search is False
    monkeypatch.setenv("OCR_ENGINE_SEARCH", "maybe")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_page_headers_in_payload_not_in_embed_text(tmp_path, chunks):
    folder = tmp_path / "report"
    folder.mkdir()
    items = [{"type": "header", "text": "CÔNG TY CỔ PHẦN THỦY SẢN MEKONG BÁO CÁO TÀI CHÍNH QUÝ 2 NĂM 2025", "page_idx": 0},
             {"type": "text", "text": "Tổng tài sản cuối kỳ đạt 1.234 tỷ đồng, tăng so với đầu năm.", "page_idx": 0}]
    (folder / "content_list.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    seen = []

    class Recording(FakeEmbedder):
        def encode(self, texts):
            seen.extend(texts)
            return super().encode(texts)

    index_result(folder, embedder=Recording(), store=chunks, document_id="r", job_id="j", filename="r.pdf")
    hit = search("tổng tài sản", embedder=FakeEmbedder(), store=chunks, limit=1)[0]
    assert hit["page_headers"] == ["CÔNG TY CỔ PHẦN THỦY SẢN MEKONG BÁO CÁO TÀI CHÍNH QUÝ 2 NĂM 2025"]
    assert seen and not any("MEKONG" in text for text in seen)  # header chưa được embed (bước 4 sẽ đo)
