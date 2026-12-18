"""mini_backend (bước 6) với Service 1 giả: upload → ready, trùng nội dung, Service 1 chưa ready, job/index lỗi, xóa,
khởi động lại giữa chừng, kiểm tra upload."""
import hashlib
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from mini_backend.app import create_app
from mini_backend.settings import Settings

PDF = b"%PDF-1.4 noi dung thu nghiem"
PNG = b"\x89PNG\r\n\x1a\nfake"


class FakeOCR:
    """Service 1 giả trong bộ nhớ: idempotency theo key, from-server đọc file thật, trạng thái job do test chỉnh."""

    def __init__(self):
        self.ready = True
        self.jobs: dict[str, dict] = {}
        self.keys: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def job(self, document_id: str | None = None) -> dict:
        return next(j for j in reversed(list(self.jobs.values())) if document_id in (None, j["document_id"]))

    def set(self, job_id: str, status: str, index_state: str | None = None, index_info: dict | None = None, error=None):
        self.jobs[job_id].update(status=status, index_state=index_state, index_info=index_info, error=error)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append((request.method, path))
        if path == "/health/live":
            return httpx.Response(200, json={"status": "live"})
        if request.method == "POST" and path == "/v1/ocr/jobs/from-server":
            if not self.ready:
                return httpx.Response(503, json={"detail": "Engine chưa sẵn sàng"})
            params = request.url.params
            assert Path(params["path"]).read_bytes()  # đọc được file thật mà backend đã lưu
            key = request.headers["idempotency-key"]
            if key in self.keys:
                return httpx.Response(200, json=self.jobs[self.keys[key]])
            job_id = f"job{len(self.jobs) + 1}"
            self.jobs[job_id] = dict(job_id=job_id, document_id=params["document_id"], filename=params["filename"],
                                     key=key, index=params["index"], status="queued", index_state=None,
                                     index_info=None, error=None, error_code=None)
            self.keys[key] = job_id
            return httpx.Response(202, json=self.jobs[job_id])
        if request.method == "GET" and path.startswith("/v1/ocr/jobs/"):
            job = self.jobs.get(path.rsplit("/", 1)[1])
            return httpx.Response(200, json=job) if job else httpx.Response(404, json={"detail": "Job not found"})
        if request.method == "DELETE" and path.startswith("/v1/documents/"):
            document_id = path.rsplit("/", 1)[1]
            jobs = [j for j in self.jobs.values() if j["document_id"] == document_id]
            if any(j["status"] != "completed" and j["status"] not in ("failed", "canceled") or
                   j["index_state"] in ("pending", "indexing") for j in jobs):
                return httpx.Response(409, json={"detail": "Document has jobs still processing"})
            if not jobs:
                return httpx.Response(404, json={"detail": "Document not found"})
            self.deleted.append(document_id)
            return httpx.Response(200, json={"document_id": document_id, "deleted_points": 3})
        if request.method == "GET" and path.startswith("/api/jobs/"):
            _, _, job_id, _, page = path.strip("/").split("/")
            if job_id in self.jobs and page == "1":
                return httpx.Response(200, content=PNG, headers={"content-type": "image/png"})
            return httpx.Response(404, json={"detail": "Page not found"})
        return httpx.Response(500, json={"detail": f"unexpected {request.method} {path}"})


@pytest.fixture
def settings(tmp_path):
    return Settings(data=tmp_path / "backend", files=tmp_path / "files", poll_seconds=0.05, submit_attempts=3)


@pytest.fixture
def ocr():
    return FakeOCR()


def backend(settings, ocr, **kwargs):
    app = create_app(settings, http=httpx.AsyncClient(transport=httpx.MockTransport(ocr)), start_poller=False, **kwargs)
    return TestClient(app)


def poll(client, now=None):
    return client.portal.call(partial(client.app.state.poller.run_once, now=now))


def upload(client, content=PDF, name="Quy chế.pdf"):
    return client.post("/api/documents", files={"file": (name, content, "application/pdf")})


def events(client):
    return [(e["type"], e["status"]) for e in client.get("/api/events").json()["events"]]


def test_upload_to_ready(settings, ocr):
    with backend(settings, ocr) as c:
        created = upload(c)
        assert created.status_code == 201 and created.headers["location"].startswith("/api/documents/")
        doc = created.json()
        assert doc["status"] == "uploaded" and doc["filename"] == "Quy chế.pdf" and doc["suffix"] == ".pdf"
        assert doc["size"] == len(PDF) and doc["sha256"] == hashlib.sha256(PDF).hexdigest() and not doc["duplicate"]
        stored = settings.files / f"{doc['document_id']}.pdf"
        assert stored.read_bytes() == PDF and (stored.stat().st_mode & 0o777) == 0o600
        assert not list((settings.files / "tmp").iterdir())

        assert poll(c) == 1
        job = ocr.job()
        assert job["document_id"] == doc["document_id"] and job["filename"] == "Quy chế.pdf" and job["index"] == "true"
        assert job["key"] == f"doc-{doc['document_id']}-g0"
        url = f"/api/documents/{doc['document_id']}"
        assert c.get(url).json()["status"] == "processing" and c.get(url).json()["job_id"] == job["job_id"]
        assert poll(c) == 0  # không đổi thì không ghi
        ocr.set(job["job_id"], "completed", "pending")
        poll(c)
        assert c.get(url).json()["status"] == "indexing"
        ocr.set(job["job_id"], "completed", "indexed", {"points": 12, "pages": 3})
        poll(c)
        ready = c.get(url).json()
        assert ready["status"] == "ready" and ready["points"] == 12 and ready["pages"] == 3 and ready["error"] is None
        assert events(c) == [("document.submitted", "uploaded"), ("document.processing", "processing"),
                             ("document.indexing", "indexing"), ("document.ready", "ready")]

        listing = c.get("/api/documents").json()
        assert listing["total"] == 1 and listing["items"][0]["document_id"] == doc["document_id"]
        assert c.get("/api/documents", params={"status": "failed"}).json()["total"] == 0
        file = c.get(url + "/file")
        assert file.content == PDF and file.headers["content-type"] == "application/pdf"
        assert file.headers["content-disposition"].startswith("inline")
        page = c.get(url + "/pages/1")
        assert page.content == PNG and page.headers["content-type"] == "image/png"
        assert c.get(url + "/pages/2").status_code == 404 and c.get(url + "/pages/0").status_code == 404
        assert c.get("/api/documents/khong-co").status_code == 404


def test_duplicate_and_concurrent_names(settings, ocr):
    with backend(settings, ocr) as c:
        first = upload(c).json()
        again = upload(c, name="ten-khac.pdf")
        assert again.status_code == 200 and again.json()["duplicate"] and again.json()["document_id"] == first["document_id"]
        assert again.json()["filename"] == "Quy chế.pdf"
        assert sorted(p.name for p in settings.files.iterdir()) == [f"{first['document_id']}.pdf", "tmp"]
        assert not list((settings.files / "tmp").iterdir())
        other = upload(c, content=PDF + b"2")
        assert other.status_code == 201 and other.json()["document_id"] != first["document_id"]


def test_ocr_not_ready_then_ready_and_give_up(settings, ocr):
    with backend(settings, ocr) as c:
        doc = upload(c).json()
        url = f"/api/documents/{doc['document_id']}"
        ocr.ready = False
        poll(c, now=1000)
        waiting = c.get(url).json()
        assert waiting["status"] == "uploaded" and waiting["error"].startswith("Đang chờ Service 1")
        calls = len(ocr.calls)
        poll(c, now=1001)  # chưa tới giờ gửi lại (2 s)
        assert len(ocr.calls) == calls
        ocr.ready = True
        poll(c, now=1003)
        assert c.get(url).json()["status"] == "processing" and c.get(url).json()["error"] is None

        stuck = upload(c, content=b"%PDF khac").json()
        ocr.ready = False
        for now in (2000, 2010, 2020):  # submit_attempts=3
            poll(c, now=now)
        failed = c.get(f"/api/documents/{stuck['document_id']}").json()
        assert failed["status"] == "failed" and "503" in failed["error"]


def test_job_failed_index_failed_and_reprocess(settings, ocr):
    with backend(settings, ocr) as c:
        doc = upload(c).json()
        url = f"/api/documents/{doc['document_id']}"
        poll(c)
        first = ocr.job()
        ocr.set(first["job_id"], "failed", error="MinerU crashed")
        poll(c)
        failed = c.get(url).json()
        assert failed["status"] == "failed" and "MinerU crashed" in failed["error"]

        retry = upload(c)  # upload lại tài liệu lỗi: xử lý lại với khóa idempotency mới
        assert retry.status_code == 200 and retry.json()["status"] == "uploaded" and retry.json()["duplicate"]
        poll(c)
        second = ocr.job()
        assert second["job_id"] != first["job_id"] and second["key"].endswith("-g1")
        ocr.set(second["job_id"], "completed", "failed", {"error": "Qdrant down"})
        poll(c)
        assert c.get(url).json()["status"] == "failed" and "Qdrant down" in c.get(url).json()["error"]
        types = [t for t, _ in events(c)]
        assert types == ["document.submitted", "document.processing", "document.failed", "document.submitted",
                         "document.processing", "document.failed"]


def test_delete(settings, ocr):
    with backend(settings, ocr) as c:
        doc = upload(c).json()
        url = f"/api/documents/{doc['document_id']}"
        poll(c)
        assert c.delete(url).status_code == 409  # đang xử lý
        ocr.set(ocr.job()["job_id"], "completed", "indexed", {"points": 3, "pages": 1})
        poll(c)
        deleted = c.delete(url)
        assert deleted.status_code == 200 and deleted.json()["status"] == "deleted"
        assert ocr.deleted == [doc["document_id"]] and not (settings.files / f"{doc['document_id']}.pdf").exists()
        assert c.delete(url).json()["status"] == "deleted" and ocr.deleted == [doc["document_id"]]  # idempotent
        assert c.get(url).json()["status"] == "deleted" and c.get("/api/documents").json()["total"] == 0
        assert c.get("/api/documents", params={"status": "deleted"}).json()["total"] == 1
        assert c.get(url + "/file").status_code == 404 and c.get(url + "/pages/1").status_code == 404
        assert events(c)[-1] == ("document.deleted", "deleted")

        again = upload(c)  # cùng nội dung sau khi xóa → tài liệu mới
        assert again.status_code == 201 and again.json()["document_id"] != doc["document_id"]
        never_sent = c.delete(f"/api/documents/{again.json()['document_id']}")  # Service 1 chưa biết (404) → vẫn xóa
        assert never_sent.status_code == 200 and never_sent.json()["status"] == "deleted"


def test_restart_midway(settings, ocr):
    with backend(settings, ocr) as c:
        sent = upload(c).json()
        poll(c)
        pending = upload(c, content=b"%PDF thu hai").json()
    # Lần trước có thể đã gửi được mà chưa kịp lưu: Service 1 nhận lại cùng khóa thì trả job cũ.
    ocr.keys[f"doc-{pending['document_id']}-g0"] = "job-early"
    ocr.jobs["job-early"] = dict(job_id="job-early", document_id=pending["document_id"], filename="x.pdf", key="k",
                                 index="true", status="processing", index_state=None, index_info=None, error=None)
    ocr.set(ocr.job(sent["document_id"])["job_id"], "completed", "indexed", {"points": 5, "pages": 2})
    with backend(settings, ocr) as c:
        poll(c)
        assert c.get(f"/api/documents/{sent['document_id']}").json()["status"] == "ready"
        resumed = c.get(f"/api/documents/{pending['document_id']}").json()
        assert resumed["status"] == "processing" and resumed["job_id"] == "job-early"
        assert len([j for j in ocr.jobs.values() if j["document_id"] == pending["document_id"]]) == 1


def test_upload_validation(settings, ocr):
    small = replace(settings, max_bytes=10)
    with backend(small, ocr) as c:
        assert c.post("/api/documents", content=b"x", headers={"content-type": "application/pdf"}).status_code == 400
        assert c.post("/api/documents", data={"note": "x"}, files={"other": ("a.pdf", b"1")}).status_code == 400
        assert upload(c, name="ghi-chu.md").status_code == 415
        assert upload(c, name="khong-duoi").status_code == 400
        assert upload(c, content=b"").status_code == 400
        too_big = upload(c, content=b"x" * 11)
        assert too_big.status_code == 413
        tricky = upload(c, content=b"%PDF-1", name="../../etc/Báo cáo.PDF")
        assert tricky.status_code == 201 and tricky.json()["filename"] == "Báo cáo.PDF" and tricky.json()["suffix"] == ".pdf"
        body = (b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename*=UTF-8''Quy%20ch%E1%BA%BF.png\r\n"
                b"Content-Type: image/png\r\n\r\n\x89PNG\r\n--b--\r\n")
        star = c.post("/api/documents", content=body, headers={"content-type": "multipart/form-data; boundary=b"})
        assert star.status_code == 201 and star.json()["filename"] == "Quy chế.png"
        assert not list((settings.files / "tmp").iterdir())
        assert sorted(p.suffix for p in settings.files.iterdir() if p.is_file()) == [".pdf", ".png"]


def test_health_and_events_paging(settings, ocr):
    with backend(settings, ocr) as c:
        ready = c.get("/health/ready").json()
        assert ready["status"] == "ready" and ready["checks"]["database"]["ok"]
        upload(c)
        upload(c, content=b"%PDF 2")
        first = c.get("/api/events", params={"limit": 1}).json()
        rest = c.get("/api/events", params={"after": first["next"]}).json()
        assert len(first["events"]) == 1 and len(rest["events"]) == 1 and rest["events"][0]["seq"] > first["next"]
        assert json.dumps(rest)  # JSON được


def test_background_poller_runs(settings, ocr):
    import time
    app = create_app(replace(settings, poll_seconds=30), http=httpx.AsyncClient(transport=httpx.MockTransport(ocr)))
    with TestClient(app) as c:
        doc = upload(c).json()
        deadline = time.monotonic() + 5
        while c.get(f"/api/documents/{doc['document_id']}").json()["status"] == "uploaded" and time.monotonic() < deadline:
            time.sleep(0.02)
        # chu kỳ 30 s nhưng upload đánh thức poller nên gửi ngay
        assert c.get(f"/api/documents/{doc['document_id']}").json()["status"] == "processing"
