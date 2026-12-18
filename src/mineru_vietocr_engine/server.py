"""Internal OCR API + web demo; a supervisor owns one resident GPU process."""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field
from fastapi.openapi.utils import get_openapi
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .cli import IMAGE_SUFFIXES, SUPPORTED_SUFFIXES, sha256_file
from .settings import Settings
from .store import Conflict, Full, Store


async def stop_process(process):
    if process is None or process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        await asyncio.wait_for(process.wait(), 10)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
    except ProcessLookupError:
        await process.wait()


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(10, ge=1, le=50)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|sparse)$")
    document_ids: list[str] | None = Field(None, max_length=100)


def create_app(settings: Settings, *, supervise=True, searcher=None):
    """searcher: (embedder, chunk_store) dùng sẵn (test); mặc định nạp BGE-M3 trên CPU khi cần."""
    store = Store(settings.data)
    jobs_root = settings.data / "jobs"
    jobs_root.mkdir(mode=0o700, exist_ok=True)
    upload_slots: set[str] = set()
    preview_lock = asyncio.Lock()
    supervisor_state = {"status": "starting"}
    search_state = {"backend": searcher, "error": None}
    chunk_state = {"store": searcher[1] if searcher else None}  # Qdrant cho xóa tài liệu; không cần embedder
    search_lock = asyncio.Lock()
    search_slot = asyncio.Semaphore(1)  # một truy vấn CPU một lúc, tránh tranh luồng

    def load_searcher():
        # CPU trong API process: tìm kiếm vẫn chạy khi GPU đang OCR; torch chỉ được import ở đây.
        config = settings.index_config()
        return config.embedder("cpu", threads=settings.search_threads), config.store()

    def get_chunk_store():
        if chunk_state["store"] is None:
            chunk_state["store"] = settings.index_config().store()  # chỉ tạo client, chưa kết nối
        return chunk_state["store"]

    async def get_searcher():
        if not settings.search:
            raise HTTPException(404, "Search is turned off on this server (OCR_ENGINE_SEARCH=off); use the qa service")
        if search_state["backend"] is None:
            async with search_lock:
                if search_state["backend"] is None:
                    try:
                        search_state["backend"] = await asyncio.to_thread(load_searcher)
                        search_state["error"] = None
                    except Exception as exc:
                        search_state["error"] = f"{type(exc).__name__}: {exc}"[:500]
                        raise HTTPException(503, f"Search unavailable: {search_state['error']}")
        return search_state["backend"]

    async def supervisor():
        process = None
        try:
            while True:
                store.heartbeat("supervisor", "starting", {})
                supervisor_state["status"] = "starting"
                environment = {**os.environ, "OCR_ENGINE_BUNDLE": str(settings.bundle),
                               "OCR_ENGINE_DATA": str(settings.data),
                               "OCR_ENGINE_DEVICE": settings.device, "OCR_ENGINE_BATCH_SIZE": str(settings.batch_size),
                               "OCR_ENGINE_WINDOW_SIZE": str(settings.window_size),
                               "OCR_ENGINE_JOB_TIMEOUT": str(settings.job_timeout),
                               "OCR_ENGINE_AUTO_ROTATE": "on" if settings.auto_rotate else "off",
                               "OCR_ENGINE_AUTO_ROTATE_MIN_CONF": str(settings.auto_rotate_min_conf),
                               "OCR_ENGINE_AUTO_ROTATE_MIN_MARGIN": str(settings.auto_rotate_min_margin),
                               "OCR_ENGINE_DEWARP": "on" if settings.dewarp else "off",
                               "OCR_ENGINE_DEWARP_THREADS": str(settings.dewarp_threads),
                               "OCR_ENGINE_INDEX": "on" if settings.index else "off",
                               "OCR_ENGINE_QDRANT_URL": settings.qdrant_url,
                               "OCR_ENGINE_QDRANT_COLLECTION": settings.qdrant_collection,
                               "OCR_ENGINE_EMBED_BATCH_SIZE": str(settings.embed_batch_size),
                               "OCR_ENGINE_ALLOWED_HOSTS": ",".join(settings.allowed_hosts),
                               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
                with (settings.data / "worker.log").open("ab") as log:
                    process = await asyncio.create_subprocess_exec(sys.executable, "-m", "mineru_vietocr_engine.worker",
                                                                   stdout=log, stderr=asyncio.subprocess.STDOUT,
                                                                   env=environment, start_new_session=True)
                    launch = time.time()
                    timed_out = None
                    startup_failure = False
                    while process.returncode is None:
                        await asyncio.sleep(1)
                        worker = store.worker()
                        active = store.running()
                        if active and time.time() - active["started_at"] > settings.job_timeout:
                            timed_out = active["id"]
                            await stop_process(process)
                        elif worker["status"] != "ready" and time.time() - launch > settings.startup_timeout:
                            startup_failure = True
                            await stop_process(process)
                        elif worker["status"] == "ready" and time.time() - worker["heartbeat"] > 60:
                            await stop_process(process)
                    await process.wait()
                store.recover(timeout_job=timed_out)
                if process.returncode == 2 or startup_failure:
                    details = store.worker()["details"]
                    store.heartbeat("supervisor", "unavailable", {"error": details.get("error", "Worker startup failed or exceeded timeout. Check worker.log and restart service.")})
                    supervisor_state["status"] = "unavailable"
                    return
                supervisor_state["status"] = "restarting"
                store.heartbeat("supervisor", "restarting", {})
                await asyncio.sleep(2)
        finally:
            await stop_process(process)
            store.recover()

    @asynccontextmanager
    async def lifespan(app):
        if not supervise:
            yield
            return
        lock = (settings.data / "server.lock").open("a")
        task = None
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Never recover/requeue work while an orphaned GPU worker is still alive.
            with (settings.data / "gpu.lock").open("a") as gpu_lock:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            store.recover()
            task = asyncio.create_task(supervisor())
            if settings.search:
                preload = asyncio.create_task(get_searcher())
                preload.add_done_callback(lambda t: t.cancelled() or t.exception())  # lỗi đã ghi vào search_state
            yield
        finally:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            lock.close()

    app = FastAPI(title="MinerU–VietOCR Engine", version="1.0.0", lifespan=lifespan,
                  description="Document-level OCR inference API. Resident PyTorch GPU worker; no external storage services.")
    app.state.store = store
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))

    @app.middleware("http")
    async def boundary(request, call_next):
        path = request.url.path
        origin = request.headers.get("origin")
        if request.method in {"POST", "DELETE"} and origin and origin not in {str(request.base_url).rstrip("/"), settings.public_origin}:
            return JSONResponse({"detail": "Origin không hợp lệ."}, status_code=403)
        response = await call_next(request)
        response.headers.update({"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        if path == "/docx-viewer.html":
            response.headers["Content-Security-Policy"] = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src data: blob:; font-src data: blob:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'; sandbox allow-scripts"
        if "/artifacts/" in path or path.endswith("/source"):
            response.headers["Content-Security-Policy"] = "default-src 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; sandbox"
        # Swagger UI intentionally uses its own script assets; the offline schema remains downloadable.
        if path in {"/docs", "/redoc"}:
            response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data: https://fastapi.tiangolo.com; object-src 'none'; frame-ancestors 'none'"
        return response

    def get_job(job_id):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise HTTPException(404, "Job not found")
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    def public(job, manifest=True):
        fields = ("id", "document_id", "filename", "suffix", "size", "input_sha256", "parse_method", "inspection", "auto_rotate", "dewarp", "status", "attempt",
                  "index_requested", "index_state", "index_info", "error", "error_code", "created_at", "updated_at", "started_at", "finished_at")
        result = {key: job[key] for key in fields}
        result["job_id"] = job["id"]
        result["status_url"] = f"/v1/ocr/jobs/{job['id']}"
        result["result_url"] = f"/v1/ocr/jobs/{job['id']}/result"
        if manifest:
            result["manifest"] = job["manifest"]
        return result

    def result_directory(job):
        if job["status"] != "completed" or not job["result_path"]:
            raise HTTPException(409, "Job has not completed")
        base = settings.data / job["result_path"]
        if base.is_symlink() or not base.resolve().is_relative_to(jobs_root.resolve()):
            raise HTTPException(404, "Result not found")
        return base

    def health_details():
        worker = store.worker()
        fresh = time.time() - worker.get("heartbeat", 0) < 60
        status = "ready" if worker["status"] == "ready" and fresh else "unavailable" if worker["status"] == "unavailable" else "checking"
        counts = store.counts()
        return {**worker["details"], "status": status, "max_bytes": settings.max_bytes,
                "pending": sum(counts.get(s, 0) for s in ("queued", "processing", "storing")),
                "index": {"enabled": settings.index, "jobs": store.index_counts()},
                "search": {"enabled": settings.search, "loaded": search_state["backend"] is not None,
                           "error": search_state["error"], "jobs": store.index_counts()}}

    @app.get("/health/live")
    async def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    async def readiness():
        ready = health_details()["status"] == "ready"
        return JSONResponse({"status": "ready" if ready else "unavailable"}, status_code=200 if ready else 503)

    @app.get("/api/health", include_in_schema=False)
    async def web_health():
        return health_details()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "mineru-vietocr", "object": "model", "owned_by": "local",
                                            "capabilities": ["document_ocr", "office_native", "text_passthrough"],
                                            "runtime": "pytorch", "language": "vi"}]}

    @app.get("/v1/ocr/jobs")
    @app.get("/api/jobs", include_in_schema=False)
    async def list_jobs(limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0)):
        return [public(job, manifest=False) for job in store.list(limit, offset)]

    @app.post("/v1/ocr/jobs", status_code=202)
    @app.post("/api/jobs", status_code=202, include_in_schema=False)
    async def submit(request: Request, filename: str, document_id: str = "", parse_method: str = "auto", inspection: bool = False,
                     auto_rotate: bool | None = Query(None, description="Detect and fix pages turned 90/180/270 degrees before OCR; omit to follow the server setting"),
                     dewarp: bool | None = Query(None, description="Flatten curved page photos (images only, after auto-rotate) before OCR; omit to follow the server setting"),
                     index: bool | None = Query(None, description="Embed the chunks into the vector index (Qdrant) after OCR; omit to follow the server setting")):
        return await accept_job(request, filename, document_id, parse_method, inspection, request.stream(), auto_rotate, dewarp, index)

    def server_path(raw: str, *, kind: str):
        """Resolve a user-supplied server path; it must stay inside a configured root."""
        if not settings.server_file_roots:
            raise HTTPException(403, "Chưa bật chọn file trên server; khởi động lại với --server-files DIR hoặc OCR_ENGINE_SERVER_FILE_ROOTS.")
        if not raw or len(raw) > 4096 or "\x00" in raw or any(ord(c) < 32 for c in raw) or not Path(raw).is_absolute():
            raise HTTPException(400, "Đường dẫn không hợp lệ")
        try:
            path = Path(raw).resolve(strict=True)
        except (OSError, RuntimeError):
            raise HTTPException(404, "Không tìm thấy đường dẫn")
        if not any(path == root or path.is_relative_to(root) for root in settings.server_file_roots):
            raise HTTPException(403, "Đường dẫn nằm ngoài các thư mục được phép")
        if kind == "dir" and not path.is_dir():
            raise HTTPException(400, "Không phải thư mục")
        if kind == "file" and not path.is_file():
            raise HTTPException(400, "Không phải file")
        return path

    @app.get("/api/server-files", include_in_schema=False)
    async def server_files(path: str = ""):
        roots = [str(root) for root in settings.server_file_roots]
        if not roots and not path:
            return {"enabled": False, "roots": [], "path": None, "parent": None, "entries": [], "truncated": False}
        if not path:
            entries = [{"name": root, "path": root, "type": "dir"} for root in roots]
            return {"enabled": True, "roots": roots, "path": None, "parent": None, "entries": entries, "truncated": False}
        folder = server_path(path, kind="dir")
        entries, truncated = [], False
        try:
            children = sorted(os.scandir(folder), key=lambda e: e.name.casefold())
        except PermissionError:
            raise HTTPException(403, "Không có quyền đọc thư mục này")
        for entry in children:
            if entry.name.startswith("."):
                continue
            try:
                is_dir = entry.is_dir()
                suffix = Path(entry.name).suffix.lower()
                if not is_dir and not (entry.is_file() and suffix in SUPPORTED_SUFFIXES):
                    continue
                info = entry.stat()
                if entry.is_symlink():
                    target = Path(entry.path).resolve(strict=True)
                    if not any(target == root or target.is_relative_to(root) for root in settings.server_file_roots):
                        continue
            except (OSError, RuntimeError):
                continue
            if len(entries) >= 2000:
                truncated = True
                break
            entries.append({"name": entry.name, "path": str(folder / entry.name), "type": "dir" if is_dir else "file",
                            "size": None if is_dir else info.st_size, "modified": info.st_mtime})
        entries.sort(key=lambda e: e["type"] != "dir")
        parent = None if folder in settings.server_file_roots else str(folder.parent)
        return {"enabled": True, "roots": roots, "path": str(folder), "parent": parent, "entries": entries, "truncated": truncated}

    @app.post("/v1/ocr/jobs/from-server", status_code=202)
    @app.post("/api/jobs/from-server", status_code=202, include_in_schema=False)
    async def submit_server_file(request: Request, path: str, document_id: str = "", parse_method: str = "auto", inspection: bool = False,
                                 auto_rotate: bool | None = None, dewarp: bool | None = None, index: bool | None = None,
                                 filename: str = ""):
        """OCR một file có sẵn trong OCR_ENGINE_SERVER_FILE_ROOTS (không gửi bytes). filename: tên hiển thị lưu vào job và
        payload Qdrant (mặc định tên file trên đĩa); đuôi phải trùng đuôi file trên đĩa."""
        source = server_path(path, kind="file")
        if filename and Path(filename).suffix.lower() != source.suffix.lower():
            raise HTTPException(400, "filename must keep the suffix of the file on disk")
        if source.stat().st_size > settings.max_bytes:
            raise HTTPException(413, "Document exceeds maximum file size")

        async def chunks():
            with source.open("rb") as stream:
                while chunk := await asyncio.to_thread(stream.read, 1024 * 1024):
                    yield chunk
        try:
            return await accept_job(request, filename or source.name, document_id, parse_method, inspection, chunks(), auto_rotate, dewarp, index)
        except PermissionError:
            raise HTTPException(403, "Không có quyền đọc file này")

    async def accept_job(request: Request, filename: str, document_id: str, parse_method: str, inspection: bool, chunks,
                         auto_rotate: bool | None = None, dewarp: bool | None = None, index: bool | None = None):
        if health_details()["status"] != "ready":
            raise HTTPException(503, "Engine chưa sẵn sàng; kiểm tra /health/ready và worker.log")
        if not filename or len(filename) > 240 or any(c in filename for c in ("/", "\\")) or any(ord(c) < 32 for c in filename):
            raise HTTPException(400, "Invalid filename")
        if len(document_id) > 200 or any(ord(c) < 32 for c in document_id):
            raise HTTPException(400, "Invalid document_id")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(415, "Unsupported document format")
        if parse_method not in {"auto", "ocr"}:
            raise HTTPException(400, "parse_method must be auto or ocr")
        key = request.headers.get("idempotency-key", "")
        if not key or len(key) > 200 or any(ord(c) < 33 or ord(c) > 126 for c in key):
            raise HTTPException(400, "Idempotency-Key is required (1..200 printable ASCII characters)")
        if len(upload_slots) >= 4:
            raise HTTPException(429, "Too many simultaneous uploads")
        if shutil.disk_usage(settings.data).free < 2 * 1024**3:
            raise HTTPException(507, "Insufficient disk space; free at least 2 GiB")
        job_id = uuid.uuid4().hex
        upload_slots.add(job_id)
        folder = jobs_root / job_id
        folder_created = False
        accepted = False
        size, digest = 0, hashlib.sha256()
        try:
            folder.mkdir(mode=0o700)
            folder_created = True
            source = folder / ("source" + suffix)
            async with asyncio.timeout(300):
                with source.open("wb") as stream:
                    async for chunk in chunks:
                        size += len(chunk)
                        if size > settings.max_bytes:
                            raise HTTPException(413, "Document exceeds maximum file size")
                        stream.write(chunk)
                        digest.update(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
            for directory in (folder, jobs_root):
                fd = os.open(directory, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            if not size:
                raise HTTPException(400, "Empty input")
            options = dict(filename=filename, document_id=document_id, parse_method=parse_method,
                           inspection=inspection, input_sha256=digest.hexdigest())
            if auto_rotate is not None:  # absent keeps fingerprints of requests made before this option existed
                options["auto_rotate"] = auto_rotate
            if dewarp is not None:
                options["dewarp"] = dewarp
            if index is not None:
                options["index"] = index
            fingerprint = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
            job = dict(id=job_id, document_id=document_id or job_id, filename=filename, suffix=suffix, size=size,
                       input_sha256=digest.hexdigest(), parse_method=parse_method, inspection=inspection, auto_rotate=auto_rotate, dewarp=dewarp,
                       index_requested=None if index is None else int(index))
            saved, created = store.create(job, key, fingerprint, settings.max_pending)
            accepted = created
            return JSONResponse(public(saved), status_code=202 if created else 200, headers={"Location": f"/v1/ocr/jobs/{saved['id']}"})
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        except Full as exc:
            raise HTTPException(429, str(exc))
        except TimeoutError:
            raise HTTPException(408, "Upload timeout")
        finally:
            upload_slots.discard(job_id)
            if folder_created and not accepted:
                shutil.rmtree(folder)

    @app.get("/v1/ocr/jobs/{job_id}")
    @app.get("/api/jobs/{job_id}", include_in_schema=False)
    async def job_status(job_id: str):
        return public(get_job(job_id))

    @app.post("/v1/ocr/jobs/{job_id}/cancel")
    async def cancel(job_id: str):
        get_job(job_id)
        try:
            return public(store.cancel(job_id))
        except Conflict as exc:
            raise HTTPException(409, str(exc))

    @app.post("/v1/ocr/jobs/{job_id}/index", status_code=202)
    @app.post("/api/jobs/{job_id}/index", status_code=202, include_in_schema=False)
    async def reindex(job_id: str):
        """Index (lại) chunk của job vào Qdrant; job chưa xong thì index ngay khi hoàn tất."""
        get_job(job_id)
        try:
            return public(store.request_index(job_id), manifest=False)
        except Conflict as exc:
            raise HTTPException(409, str(exc))

    @app.delete("/v1/documents/{document_id}")
    async def delete_document(document_id: str):
        """Xóa mọi chunk của document_id khỏi Qdrant; job và kết quả OCR giữ nguyên (index lại được bằng /index)."""
        if not document_id or len(document_id) > 200:
            raise HTTPException(422, "Invalid document_id")
        try:
            jobs = store.check_document_deletable(document_id)
        except Conflict as exc:
            raise HTTPException(409, str(exc))
        chunks = get_chunk_store()
        try:
            points = await asyncio.to_thread(chunks.count, document_id)
            if jobs is None and points == 0:
                raise HTTPException(404, "Document not found")
            if points:
                await asyncio.to_thread(chunks.delete_document, document_id)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, f"Vector store unavailable: {type(exc).__name__}: {str(exc)[:300]}")
        marked = store.mark_document_deleted(document_id) if jobs else 0
        return {"document_id": document_id, "deleted_points": points, "jobs": jobs or 0, "jobs_marked": marked}

    @app.post("/v1/search")
    @app.post("/api/search", include_in_schema=False)
    async def search(body: SearchRequest):
        """Tìm chunk liên quan (BGE-M3 dense + sparse, gộp RRF) trong các tài liệu đã index."""
        embedder, chunks = await get_searcher()
        from ocr_index import search as run_search
        started = time.monotonic()
        try:
            async with search_slot:
                hits = await asyncio.to_thread(run_search, body.query, embedder=embedder, store=chunks, limit=body.limit,
                                               mode=body.mode, document_ids=body.document_ids)
        except Exception as exc:
            raise HTTPException(503, f"Search failed: {type(exc).__name__}: {str(exc)[:300]}")
        keep = ("id", "score", "document_id", "job_id", "filename", "unit_id", "kind", "text", "page", "bbox",
                "page_width", "page_height", "section_path", "page_headers", "chunk_index", "chunk_count", "low_quality")
        return {"query": body.query, "mode": body.mode, "took_ms": round((time.monotonic() - started) * 1000, 1),
                "results": [{key: hit.get(key) for key in keep} for hit in hits]}

    @app.get("/v1/ocr/jobs/{job_id}/result")
    async def result(job_id: str, include_content: bool = True):
        job = get_job(job_id)
        base = result_directory(job)
        manifest = job["manifest"]
        artifacts = [{"name": name, **metadata, "url": f"/v1/ocr/jobs/{job_id}/artifacts/{quote(name, safe='/')}"}
                     for name, metadata in manifest["artifacts"].items()]
        value = dict(schema_version=1, job_id=job_id, document_id=job["document_id"], status="completed",
                     processor=manifest["processor"], manifest=manifest,
                     manifest_sha256=sha256_file(base / "manifest.json"), artifacts=artifacts,
                     manifest_url=f"/v1/ocr/jobs/{job_id}/artifacts/manifest.json")
        if include_content:
            content_size = sum((base / name).stat().st_size for name in ("document.md", "content_list.json"))
            if content_size > 32 * 1024 * 1024:
                raise HTTPException(413, "Result too large to inline; use include_content=false and download artifacts")
            value.update(markdown=(base / "document.md").read_text(encoding="utf-8"),
                         content_list=json.loads((base / "content_list.json").read_text(encoding="utf-8")))
        return value

    @app.get("/v1/ocr/jobs/{job_id}/artifacts/{name:path}")
    @app.get("/api/jobs/{job_id}/artifacts/{name:path}", include_in_schema=False)
    async def artifact(job_id: str, name: str, download: bool = False):
        job = get_job(job_id)
        base = result_directory(job)
        path = base / name
        allowed = set(job["manifest"]["artifacts"]) | {"manifest.json"}
        if name not in allowed or path.is_symlink() or not path.resolve().is_relative_to(base.resolve()) or not path.is_file():
            raise HTTPException(404, "Artifact not found")
        media = "application/json" if path.suffix == ".json" else "text/plain; charset=utf-8" if path.suffix == ".md" else None
        return FileResponse(path, media_type=media, filename=path.name, content_disposition_type="attachment" if download else "inline")

    chunk_cache: dict[str, dict] = {}

    @app.get("/api/jobs/{job_id}/chunks", include_in_schema=False)
    async def job_chunks(job_id: str):
        """Chunk để embedding (chuẩn hóa + chia đoạn từ content_list.json); tính lúc xem, không ghi vào kết quả."""
        job = get_job(job_id)
        base = result_directory(job)
        source = base / "content_list.json"
        if source.is_symlink() or not source.is_file():
            raise HTTPException(404, "Kết quả không có content_list.json")
        key = f"{job_id}:{source.stat().st_mtime_ns}:{source.stat().st_size}"
        if key not in chunk_cache:
            from ocr_chunking import chunk_result
            value = await asyncio.to_thread(chunk_result, base)
            while len(chunk_cache) >= 16:
                chunk_cache.pop(next(iter(chunk_cache)))
            chunk_cache[key] = value
        return chunk_cache[key]

    @app.get("/api/jobs/{job_id}/source", include_in_schema=False)
    async def original(job_id: str):
        job = get_job(job_id)
        return FileResponse(jobs_root / job_id / ("source" + job["suffix"]), filename=job["filename"],
                            content_disposition_type="attachment")

    @app.get("/v1/ocr/jobs/{job_id}/log")
    @app.get("/api/jobs/{job_id}/log", include_in_schema=False)
    async def log_tail(job_id: str):
        get_job(job_id)
        path = jobs_root / job_id / "engine.log"
        if not path.is_file():
            return {"text": "Đang chờ engine…"}
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 16000))
            text = stream.read().decode("utf-8", errors="replace")
        return {"text": re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)}

    def source_rotations(job):
        """Pages the engine turned before OCR ({page: degrees counter-clockwise}), from the job manifest."""
        orientation = (job.get("manifest") or {}).get("orientation") or {}
        rotations = {}
        for item in orientation.get("pages") or []:
            try:
                page, angle = int(item["page"]), int(item["rotated"])
            except (KeyError, TypeError, ValueError):
                continue
            if angle in (90, 180, 270) and page >= 1:
                rotations[page] = angle
        return rotations

    def corrected_image(job):
        """corrected.jpg of a finished image job (turned and/or flattened page the engine OCR'd), else None."""
        corrected = (job.get("manifest") or {}).get("corrected") or {}
        if job["status"] != "completed" or corrected.get("artifact") != "corrected.jpg":
            return None
        path = result_directory(job) / "corrected.jpg"
        return path if path.is_file() and not path.is_symlink() else None

    async def preview_file(job, page=None, mode="source", rotate=0):
        folder = jobs_root / job["id"]
        cache = folder / "preview"
        cache.mkdir(mode=0o700, exist_ok=True)
        corrected = corrected_image(job) if mode == "source" else None
        if corrected:
            mode, rotate = "corrected", 0  # own cache names: never serve the as-uploaded page cached earlier
        # The angle is part of the cache name: never serve an unrotated image cached before the job finished.
        target = cache / (f"{mode}.json" if page is None else f"{mode}-{page}.png" if not rotate else f"{mode}-{page}-r{rotate}.png")
        if corrected:
            source = corrected
        elif mode == "source":
            source = folder / ("source" + job["suffix"])
        else:
            source = result_directory(job) / "inspection" / f"{mode}.pdf"
            if source.is_symlink() or not source.is_file():
                raise HTTPException(404, "No MinerU visualization available")
        async with preview_lock:
            if not target.exists():
                pending = target.with_suffix(".tmp")
                command = [sys.executable, "-m", "web_demo.preview_runner", str(source), str(pending)]
                if page is not None:
                    command += ["--page", str(page)]
                if rotate:
                    command += ["--rotate", str(rotate)]
                process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.DEVNULL,
                                                               stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
                try:
                    await asyncio.wait_for(process.wait(), 30)
                    if process.returncode or not pending.is_file():
                        raise HTTPException(422, "Không xem trước được tài liệu; hãy tải file gốc.")
                    pending.replace(target)
                except asyncio.TimeoutError:
                    raise HTTPException(504, "Preview timeout")
                finally:
                    await stop_process(process)
                    pending.unlink(missing_ok=True)
        return target

    @app.get("/api/jobs/{job_id}/preview", include_in_schema=False)
    async def preview_info(job_id: str):
        job = get_job(job_id)
        if job["suffix"] not in {".pdf", ".docx"} | IMAGE_SUFFIXES:
            raise HTTPException(415, "Web source preview supports PDF, DOCX and images")
        info = json.loads((await preview_file(job)).read_text(encoding="utf-8"))
        if corrected_image(job):
            # The corrected copy is already upright (and flattened): it is exactly the page MinerU read.
            corrected = job["manifest"]["corrected"]
            return {**info, "rotations": {}, "corrected": {"rotated_pages": corrected.get("rotated_pages") or [],
                                                           "dewarped_pages": corrected.get("dewarped_pages") or []}}
        rotations = source_rotations(job)
        if info.get("kind") == "pdf":
            # Show pages the way the engine OCR'd them, so the source lines up with the layout/span pages.
            sizes = info.get("sizes") or []
            for page, angle in rotations.items():
                if angle in (90, 270) and page <= len(sizes):
                    sizes[page - 1] = list(reversed(sizes[page - 1]))
            info["rotations"] = {str(page): angle for page, angle in sorted(rotations.items()) if page <= info.get("pages", 0)}
        return info

    @app.get("/api/jobs/{job_id}/pages/{page}", include_in_schema=False)
    async def page_preview(job_id: str, page: int, mode: str = Query("source", pattern="^(source|layout|span)$")):
        job = get_job(job_id)
        if job["suffix"] not in {".pdf"} | IMAGE_SUFFIXES or not 1 <= page <= settings.max_pages:
            raise HTTPException(404, "Page not found")
        info = json.loads((await preview_file(job, mode=mode)).read_text(encoding="utf-8"))
        if page > info["pages"]:
            raise HTTPException(404, "Page not found")
        rotate = source_rotations(job).get(page, 0) if mode == "source" and not corrected_image(job) else 0
        return FileResponse(await preview_file(job, page, mode, rotate), media_type="image/png")

    def inspection_index(job_id):
        job = get_job(job_id)
        if job["status"] != "completed":
            return dict(available=False, captured=0, total=0, truncated=False, crops=[], visualizations=[], reason="Đang chờ kết quả OCR.")
        index = result_directory(job) / "inspection/index.json"
        if not index.is_file():
            return dict(available=False, captured=0, total=0, truncated=False, crops=[], visualizations=[], reason="Phiên này chưa bật lưu crop/layout; chạy lại qua web-demo hoặc inspection=true.")
        return {**json.loads(index.read_text(encoding="utf-8")), "available": True}

    @app.get("/api/jobs/{job_id}/inspection", include_in_schema=False)
    async def inspection_index_page(job_id: str, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)):
        info = inspection_index(job_id)
        info["crops"] = info["crops"][offset:offset + limit]
        return {**info, "offset": offset}

    @app.get("/api/jobs/{job_id}/visualizations/{mode}", include_in_schema=False)
    async def visualization(job_id: str, mode: str):
        if mode not in {"layout", "span"} or mode not in inspection_index(job_id).get("visualizations", []):
            raise HTTPException(404, "Visualization not found")
        return await artifact(job_id, f"inspection/{mode}.pdf", True)

    @app.get("/api/jobs/{job_id}/crops/{filename}", include_in_schema=False)
    async def crop(job_id: str, filename: str):
        index = inspection_index(job_id)
        if not re.fullmatch(r"crop-[0-9]{6,}\.png", filename) or filename not in {c["filename"] for c in index["crops"]}:
            raise HTTPException(404, "Crop not found")
        return await artifact(job_id, f"inspection/{filename}")

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        counts = store.counts()
        health = health_details()
        lines = ['# TYPE ocr_engine_ready gauge', f"ocr_engine_ready {int(health['status'] == 'ready')}",
                 '# TYPE ocr_jobs gauge']
        lines += [f'ocr_jobs{{status="{s}"}} {counts.get(s, 0)}' for s in ("queued", "processing", "storing", "completed", "failed", "canceled")]
        lines += [f"ocr_gpu_memory_bytes {health.get('gpu_memory_bytes', 0)}", f"ocr_disk_free_bytes {shutil.disk_usage(settings.data).free}"]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    def openapi():
        if app.openapi_schema is None:
            schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
            submit_schema = schema["paths"]["/v1/ocr/jobs"]["post"]
            submit_schema.setdefault("parameters", []).append({"name": "Idempotency-Key", "in": "header", "required": True,
                                                               "schema": {"type": "string", "minLength": 1, "maxLength": 200}})
            submit_schema["requestBody"] = {"required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}
            app.openapi_schema = schema
        return app.openapi_schema
    app.openapi = openapi
    import web_demo
    app.mount("/", StaticFiles(directory=Path(web_demo.__file__).parent / "static", html=True), name="web-demo")
    return app


def app_factory():
    return create_app(Settings.from_env())
