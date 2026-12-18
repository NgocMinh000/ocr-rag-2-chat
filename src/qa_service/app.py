"""qa (Service 2): phân tích câu hỏi, truy hồi + rerank trên Qdrant, gọi LLM, kiểm tra trích dẫn.

Bước 2 mới có khung và health; /v1/retrieve ở bước 4, /v1/answer ở bước 5 (docs/SERVICES.md mục 5.2, 6).
qa không có dữ liệu riêng và không ghi Qdrant.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from service_common import install_health, install_request_id, probe, setup_logging

from .settings import Settings

SERVICE = "qa"


def create_app(settings: Settings, *, http: httpx.AsyncClient | None = None) -> FastAPI:
    logger = setup_logging(SERVICE)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = http or httpx.AsyncClient()
        app.state.http = client
        try:
            yield
        finally:
            if http is None:
                await client.aclose()

    app = FastAPI(title="ocr-rag-2-chat qa", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    install_request_id(app, logger)

    async def checks():
        # LLM không bắt buộc cho ready: /v1/retrieve vẫn chạy khi LLM tắt.
        return {"qdrant": await probe(app.state.http, f"{settings.qdrant_url}/readyz"),
                "llm": await probe(app.state.http, f"{settings.llm_url}/models")}

    install_health(app, SERVICE, checks, required=("qdrant",))
    return app
