"""mini_backend: backend tạm thay BE của hệ thống lớn (file, registry tài liệu, gửi job sang Service 1).

API ở docs/SERVICES.md mục 5.1; luồng upload/xóa ở mục 4.1, 4.3; outbox ở mục 5.5.
"""
from __future__ import annotations

import asyncio
import mimetypes
import time
import uuid
from contextlib import asynccontextmanager, suppress

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from mineru_vietocr_engine.cli import SUPPORTED_SUFFIXES  # nhẹ, không import torch: cùng tập đuôi với Service 1
from service_common import install_health, install_request_id, probe, setup_logging
from service_contracts import Document, DocumentList, DocumentStatus

from .db import Database
from .ocr_client import OCRClient, OCRError
from .poller import KeyedLocks, Poller
from .settings import Settings
from .storage import FileStorage
from .upload import UploadError, receive_file

SERVICE = "backend"
S = DocumentStatus
SUFFIXES = frozenset(SUPPORTED_SUFFIXES)


def create_app(settings: Settings, *, http: httpx.AsyncClient | None = None, start_poller: bool = True) -> FastAPI:
    """http: client dùng sẵn (test truyền client có MockTransport). start_poller=False: test tự gọi
    `app.state.poller.run_once()`."""
    logger = setup_logging(SERVICE)
    storage = FileStorage(settings.files, settings.max_bytes)
    locks = KeyedLocks()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        if removed := storage.prepare():
            logger.info("removed %d unfinished upload(s)", removed)
        app.state.db = Database(settings.data)
        client = http or httpx.AsyncClient()
        app.state.http = client
        app.state.ocr = OCRClient(client, settings.ocr_url, settings.ocr_timeout)
        app.state.poller = Poller(app.state.db, storage, app.state.ocr, settings, locks, logger)
        task = asyncio.create_task(app.state.poller.run(), name="poller") if start_poller else None
        try:
            yield
        finally:
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if http is None:
                await client.aclose()

    app = FastAPI(title="ocr-rag-2-chat mini_backend", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    install_request_id(app, logger)

    async def checks():
        try:
            app.state.db.list(limit=1)
            database = {"ok": True}
        except Exception as exc:  # noqa: BLE001 — health báo lỗi, không ném
            database = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        return {"storage": {"ok": storage.writable()}, "database": database,
                "ocr": await probe(app.state.http, f"{settings.ocr_url}/health/live")}

    install_health(app, SERVICE, checks, required=("storage", "database", "ocr"))

    def existing(document_id: str) -> dict:
        doc = app.state.db.get(document_id) if len(document_id) <= 64 else None
        if doc is None:
            raise HTTPException(404, "Không có tài liệu này")
        return doc

    @app.post("/api/documents", response_model=Document, status_code=201,
              responses={200: {"description": "Trùng sha256 với tài liệu chưa xóa: trả tài liệu cũ, duplicate=true"}})
    async def upload(request: Request):
        """multipart/form-data, trường `file`. 201 tài liệu mới; 200 nếu trùng nội dung với tài liệu đang có."""
        try:
            received = await receive_file(request, storage, SUFFIXES)
        except UploadError as exc:
            raise HTTPException(exc.status, exc.message)
        db: Database = app.state.db
        try:
            old = db.live_by_sha256(received.sha256)
            if old is None:
                document_id = uuid.uuid4().hex
                await asyncio.to_thread(storage.commit, received.incoming, document_id, received.suffix)
                doc, created = db.create(document_id, filename=received.filename, suffix=received.suffix,
                                         size=received.size, sha256=received.sha256)
                if created:
                    logger.info("uploaded %s (%s, %d bytes)", document_id, received.suffix, received.size)
                    app.state.poller.wake()
                    return JSONResponse(db.document(doc).model_dump(mode="json"), 201,
                                        headers={"Location": f"/api/documents/{document_id}"})
                storage.delete(document_id, received.suffix)  # upload trùng nội dung chạy song song đã thắng trước
                old = doc
            else:
                async with locks.hold(old["document_id"]):
                    old = db.get(old["document_id"])
                    if not storage.path(old["document_id"], old["suffix"]).is_file():
                        await asyncio.to_thread(storage.commit, received.incoming, old["document_id"], old["suffix"])
                    if old["status"] == S.failed:  # upload lại tài liệu lỗi = xử lý lại, khóa idempotency mới
                        old = db.update(old["document_id"], expect=[S.failed], status=S.uploaded, job_id=None,
                                        pages=None, points=None, error=None, attempts=0, next_attempt_at=None,
                                        generation=old["generation"] + 1) or db.get(old["document_id"])
                        logger.info("re-processing failed document %s", old["document_id"])
                        app.state.poller.wake()
            return JSONResponse(db.document(old, duplicate=True).model_dump(mode="json"), 200)
        finally:
            received.incoming.discard()  # đã đổi tên thì không còn gì để xóa

    @app.get("/api/documents", response_model=DocumentList)
    async def list_documents(status: DocumentStatus | None = None, limit: int = Query(50, ge=1, le=200),
                             offset: int = Query(0, ge=0)):
        """Mới nhất trước; mặc định không gồm tài liệu đã xóa (lọc `status=deleted` để xem)."""
        rows, total = app.state.db.list(status=status, limit=limit, offset=offset)
        return DocumentList(items=[Database.document(r) for r in rows], total=total, limit=limit, offset=offset)

    @app.get("/api/documents/{document_id}", response_model=Document)
    async def get_document(document_id: str):
        return Database.document(existing(document_id))

    @app.delete("/api/documents/{document_id}", response_model=Document)
    async def delete_document(document_id: str):
        """Xóa chunk ở Qdrant (qua Service 1) rồi xóa file; dòng tài liệu giữ lại với status=deleted.
        409 khi đang OCR/index."""
        existing(document_id)
        db: Database = app.state.db
        async with locks.hold(document_id):
            doc = db.get(document_id)
            if doc["status"] == S.deleted:
                return Database.document(doc)
            if doc["status"] in (S.processing, S.indexing):
                raise HTTPException(409, "Tài liệu đang được xử lý; xóa sau khi xong")
            try:
                result = await app.state.ocr.delete(document_id)
            except OCRError as exc:
                raise HTTPException(409 if exc.status == 409 else 502, f"Không xóa được ở Service 1: {exc}")
            storage.delete(document_id, doc["suffix"])
            doc = db.update(document_id, expect=[S.uploaded, S.ready, S.failed], status=S.deleted, deleted_at=time.time())
            logger.info("deleted %s (points=%s)", document_id, result and result.get("deleted_points"))
            return Database.document(doc)

    @app.get("/api/documents/{document_id}/file")
    async def document_file(document_id: str):
        doc = existing(document_id)
        path = storage.path(document_id, doc["suffix"])
        if doc["status"] == S.deleted or not path.is_file():
            raise HTTPException(404, "File không còn")
        media = mimetypes.guess_type(doc["filename"])[0] or "application/octet-stream"
        return FileResponse(path, media_type=media, filename=doc["filename"], content_disposition_type="inline",
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/api/documents/{document_id}/pages/{page}", response_class=Response,
             responses={200: {"content": {"image/png": {}}}})
    async def document_page(document_id: str, page: int):
        """Ảnh PNG trang `page` (đếm từ 1) như Service 1 đã OCR (đã xoay/nắn); dùng để tô bbox trích dẫn."""
        doc = existing(document_id)
        if doc["status"] == S.deleted or not doc["job_id"] or page < 1:
            raise HTTPException(404, "Không có trang này")
        try:
            image = await app.state.ocr.page(doc["job_id"], page)
        except OCRError as exc:
            raise HTTPException(exc.status if exc.status in (404, 409, 415) else 502, str(exc))
        return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/events")
    async def events(after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000)):
        """Đọc outbox theo thứ tự `seq` (tra cứu, kiểm thử; sau này là nguồn publish Kafka)."""
        rows = app.state.db.events(after=after, limit=limit)
        return {"events": [{"seq": seq, **event.model_dump(mode="json")} for seq, event in rows],
                "next": rows[-1][0] if rows else after}

    return app
