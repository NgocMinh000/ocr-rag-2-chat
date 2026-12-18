"""mini_backend: backend tạm thay BE của hệ thống lớn (file, registry tài liệu, gửi job sang Service 1).

Bước 2 mới có khung và health; API tài liệu ở bước 6 (docs/SERVICES.md mục 5.1).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from service_common import install_health, install_request_id, probe, setup_logging

from .settings import Settings

SERVICE = "backend"


def create_app(settings: Settings, *, http: httpx.AsyncClient | None = None) -> FastAPI:
    """http: client dùng sẵn (test truyền client có MockTransport); mặc định tự tạo và đóng theo vòng đời app."""
    logger = setup_logging(SERVICE)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for folder in (settings.data, settings.files):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        client = http or httpx.AsyncClient()
        app.state.http = client
        try:
            yield
        finally:
            if http is None:
                await client.aclose()

    app = FastAPI(title="ocr-rag-2-chat mini_backend", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    install_request_id(app, logger)

    async def checks():
        writable = all(folder.is_dir() and os.access(folder, os.W_OK) for folder in (settings.data, settings.files))
        return {"storage": {"ok": writable},
                "ocr": await probe(app.state.http, f"{settings.ocr_url}/health/live")}

    install_health(app, SERVICE, checks, required=("storage", "ocr"))
    return app
