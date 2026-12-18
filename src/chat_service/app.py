"""chat (Service 3): UI người dùng, phiên và lịch sử chat; gọi thẳng qa, proxy tài liệu sang mini_backend.

Bước 2 mới có khung và health; API và UI ở bước 7 (docs/SERVICES.md mục 5.3).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from service_common import install_health, install_request_id, probe, setup_logging

from .settings import Settings

SERVICE = "chat"


def create_app(settings: Settings, *, http: httpx.AsyncClient | None = None) -> FastAPI:
    logger = setup_logging(SERVICE)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        client = http or httpx.AsyncClient()
        app.state.http = client
        try:
            yield
        finally:
            if http is None:
                await client.aclose()

    app = FastAPI(title="ocr-rag-2-chat chat", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    install_request_id(app, logger)

    async def checks():
        return {"storage": {"ok": settings.data.is_dir() and os.access(settings.data, os.W_OK)},
                "backend": await probe(app.state.http, f"{settings.backend_url}/health/live"),
                "qa": await probe(app.state.http, f"{settings.qa_url}/health/live")}

    install_health(app, SERVICE, checks, required=("storage", "backend", "qa"))
    return app
