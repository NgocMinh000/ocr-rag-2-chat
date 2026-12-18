"""chat (Service 3): UI người dùng, phiên và lịch sử chat; gọi thẳng qa, proxy tài liệu sang mini_backend.

API ở docs/SERVICES.md mục 5.3; luồng hỏi đáp ở mục 4.2.
"""
from __future__ import annotations

import json
import os
import re
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from service_common import forward_headers, install_health, install_request_id, probe, setup_logging

from . import qa_client
from .db import Database
from .settings import Settings

SERVICE = "chat"
STATIC = Path(__file__).with_name("static")
CLIENT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Header trả về từ mini_backend được chuyển tiếp nguyên (còn lại bỏ: hop-by-hop, content-length tính lại).
PASS_HEADERS = ("content-type", "content-disposition", "cache-control", "location", "x-content-type-options",
                "retry-after", "last-modified", "etag")
ERROR_TEXT = {
    "busy": "Hệ thống đang bận trả lời người khác. Bạn thử lại sau ít phút.",
    "llm_timeout": "Mô hình ngôn ngữ trả lời quá lâu. Bạn thử lại hoặc hỏi ngắn gọn hơn.",
    "llm_unavailable": "Không gọi được mô hình ngôn ngữ. Bạn thử lại sau.",
    "search_unavailable": "Không tìm được trong kho tài liệu lúc này. Bạn thử lại sau.",
    "qa_unavailable": "Không kết nối được dịch vụ hỏi đáp. Bạn thử lại sau.",
    "interrupted": "Câu trả lời bị ngắt giữa chừng.",
}
DEFAULT_ERROR = "Có lỗi khi trả lời. Bạn thử lại sau."


class NewConversation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field("", max_length=200)


class NewMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(None, min_length=1, max_length=100)


def sse(name: str, data: Any) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings, *, http: httpx.AsyncClient | None = None) -> FastAPI:
    logger = setup_logging(SERVICE)
    streaming: set[str] = set()   # phiên đang có câu trả lời chạy: một câu hỏi một lúc mỗi phiên

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        app.state.db = Database(settings.data)
        client = http or httpx.AsyncClient()
        app.state.http = client
        try:
            yield
        finally:
            if http is None:
                await client.aclose()

    app = FastAPI(title="ocr-rag-2-chat chat", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    install_request_id(app, logger)

    async def checks():
        return {"storage": {"ok": settings.data.is_dir() and os.access(settings.data, os.W_OK)},
                "backend": await probe(app.state.http, f"{settings.backend_url}/health/live"),
                "qa": await probe(app.state.http, f"{settings.qa_url}/health/live")}

    install_health(app, SERVICE, checks, required=("storage", "backend", "qa"))

    def client_of(value: str | None) -> str:
        return value if value and CLIENT_ID.match(value) else ""

    def conversation_or_404(conversation_id: str) -> dict:
        conv = app.state.db.conversation(conversation_id) if len(conversation_id) <= 64 else None
        if conv is None:
            raise HTTPException(404, "Không có phiên này")
        return conv

    # ------------------------------------------------------------------ UI

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/status")
    async def status():
        """Trạng thái các service phía sau cho thanh trên của UI (ready của qa và backend)."""
        qa = await probe(app.state.http, f"{settings.qa_url}/health/ready")
        backend = await probe(app.state.http, f"{settings.backend_url}/health/ready")
        return {"qa": qa, "backend": backend}

    # ------------------------------------------------------------------ phiên

    @app.post("/api/conversations", status_code=201)
    async def create_conversation(body: NewConversation | None = None, x_client_id: str | None = Header(None)):
        return app.state.db.create_conversation(client_of(x_client_id), (body or NewConversation()).title)

    @app.get("/api/conversations")
    async def list_conversations(limit: int = Query(50, ge=1, le=200), x_client_id: str | None = Header(None)):
        """Phiên của trình duyệt gửi `X-Client-ID`, mới cập nhật trước."""
        return {"items": app.state.db.conversations(client_of(x_client_id), limit)}

    @app.get("/api/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str):
        return {**conversation_or_404(conversation_id), "messages": app.state.db.messages(conversation_id)}

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    async def delete_conversation(conversation_id: str):
        conversation_or_404(conversation_id)
        if conversation_id in streaming:
            raise HTTPException(409, "Phiên đang có câu trả lời chạy")
        app.state.db.delete_conversation(conversation_id)

    @app.post("/api/conversations/{conversation_id}/messages", responses={200: {"content": {"text/event-stream": {}}}})
    async def ask(conversation_id: str, body: NewMessage):
        """Lưu câu hỏi, gọi qa và chuyển tiếp SSE: `message` (câu hỏi đã lưu) → các sự kiện của qa (`stage`,
        `sources`, `answer`, `done` | `error`) → `saved` (tin nhắn trợ lý đã lưu, kể cả khi lỗi)."""
        conversation_or_404(conversation_id)
        question = body.content.strip()
        if not question:
            raise HTTPException(422, "Câu hỏi rỗng")
        if conversation_id in streaming:
            raise HTTPException(409, "Phiên đang chờ câu trả lời trước")
        db: Database = app.state.db
        request = {"question": question, "history": qa_client.history(db.messages(conversation_id), settings.history_turns),
                   "document_ids": body.document_ids}
        streaming.add(conversation_id)
        user = db.add_message(conversation_id, "user", question, document_ids=body.document_ids)

        async def stream():
            saved = None

            def save(content: str, **fields):
                nonlocal saved
                saved = db.add_message(conversation_id, "assistant", content, document_ids=body.document_ids, **fields)
                return saved

            try:
                yield sse("message", user)
                sources: list = []
                events = qa_client.answer_events(app.state.http, settings.qa_url, request, timeout=settings.qa_timeout)
                async with aclosing(events):  # trình duyệt ngắt → đóng luồng qa ngay
                    async for name, data in events:
                        yield sse(name, data)
                        if name == "sources":
                            sources = data.get("sources") or []
                        elif name == "done":
                            yield sse("saved", save(data["answer"], status=data["status"], query=data.get("query"),
                                                    citations=data.get("citations"), sources=data.get("sources"),
                                                    timing=data.get("timing_ms")))
                            return
                        elif name == "error":
                            code = data.get("code") or "internal"
                            yield sse("saved", save(ERROR_TEXT.get(code, DEFAULT_ERROR), status="error", error=code,
                                                    sources=sources or None))
                            return
                raise qa_client.QAError("qa_unavailable", "qa đóng luồng mà không có kết quả")
            except qa_client.QAError as exc:
                logger.warning("answer failed: %s", exc.message)
                yield sse("error", {"code": exc.code, "message": exc.message})
                yield sse("saved", save(ERROR_TEXT.get(exc.code, DEFAULT_ERROR), status="error", error=exc.code))
            finally:
                streaming.discard(conversation_id)
                if saved is None:  # trình duyệt ngắt (đóng tab, tải lại): lưu để phiên không treo câu hỏi
                    save(ERROR_TEXT["interrupted"], status="error", error="interrupted")

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ proxy tài liệu

    @app.api_route("/api/documents", methods=["GET", "POST"], include_in_schema=False)
    @app.api_route("/api/documents/{path:path}", methods=["GET", "DELETE"], include_in_schema=False)
    async def documents_proxy(request: Request, path: str = ""):
        """Chuyển sang mini_backend (một origin cho trình duyệt). Upload được stream, không đọc cả file vào RAM."""
        url = f"{settings.backend_url}/api/documents" + (f"/{path}" if path else "")
        headers = forward_headers()
        content = None
        if request.method == "POST":
            headers["content-type"] = request.headers.get("content-type", "")
            if length := request.headers.get("content-length"):
                headers["content-length"] = length
            content = request.stream()
        upstream = app.state.http.build_request(request.method, url, params=request.query_params, headers=headers,
                                                content=content, timeout=httpx.Timeout(300, connect=5))
        try:
            response = await app.state.http.send(upstream, stream=True)
        except httpx.HTTPError as exc:
            return JSONResponse({"detail": f"Không kết nối được backend: {type(exc).__name__}"}, 502)
        passed = {k: v for k, v in response.headers.items() if k.lower() in PASS_HEADERS}
        # Body đã đọc sẵn (transport trong bộ nhớ, ví dụ test) thì không stream lại được.
        body = iter([response.content]) if response.is_stream_consumed else response.aiter_raw()
        return StreamingResponse(body, status_code=response.status_code, headers=passed,
                                 background=BackgroundTask(response.aclose))

    return app
