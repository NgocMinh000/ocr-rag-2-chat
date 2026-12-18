"""Phần dùng chung cho các service mới (mini_backend, qa, chat): request id, log, đọc biến môi trường, health, chạy uvicorn.

Không import torch; Service 1 (mineru_vietocr_engine) không dùng package này.
"""
from __future__ import annotations

import argparse
import contextvars
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

REQUEST_ID_HEADER = "X-Request-ID"
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_VALID_ID = re.compile(r"^[A-Za-z0-9._:-]{1,100}$")


def current_request_id() -> str:
    return _request_id.get()


def forward_headers() -> dict[str, str]:
    """Header cho lời gọi sang service khác trong lúc xử lý một request (giữ nguyên request id)."""
    rid = _request_id.get()
    return {REQUEST_ID_HEADER: rid} if rid != "-" else {}


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


def setup_logging(service: str, level: str | None = None) -> logging.Logger:
    """Log một dòng mỗi sự kiện, có tên service và request id; gọi một lần lúc khởi động."""
    handler = logging.StreamHandler()
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(logging.Formatter(f"%(asctime)s %(levelname)s {service} [%(request_id)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))
    logging.getLogger("httpx").setLevel(logging.WARNING)  # mỗi lời gọi ra ngoài một dòng INFO thì quá nhiều
    return logging.getLogger(service)


class RequestIdMiddleware:
    """ASGI middleware: nhận X-Request-ID hợp lệ từ bên gọi hoặc sinh mới, giữ trong contextvar suốt request
    (kể cả khi body là stream SSE), trả lại trong header response, log một dòng mỗi request (trừ /health)."""

    def __init__(self, app, logger: logging.Logger):
        self.app, self.logger = app, logger

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = next((v.decode("latin-1") for k, v in scope.get("headers", []) if k == b"x-request-id"), "")
        rid = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex[:16]
        token = _request_id.set(rid)
        started, status = time.monotonic(), [500]

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                status[0] = message["status"]
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                message = {**message, "headers": headers + [(b"x-request-id", rid.encode())]}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            if not scope["path"].startswith("/health"):
                self.logger.info("%s %s %s %.0fms", scope["method"], scope["path"], status[0],
                                 (time.monotonic() - started) * 1000)
            _request_id.reset(token)


def install_request_id(app: FastAPI, logger: logging.Logger) -> None:
    app.add_middleware(RequestIdMiddleware, logger=logger)


# ---------------------------------------------------------------- biến môi trường

def env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def env_int(name: str, default: int, *, minimum: int | None = 1) -> int:
    raw = env_str(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} phải là số nguyên, nhận {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} phải ≥ {minimum}, nhận {value}")
    return value


def env_float(name: str, default: float) -> float:
    raw = env_str(name, str(default))
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} phải là số, nhận {raw!r}") from None


def env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = env_str(name, default)
    if value not in choices:
        raise ValueError(f"{name} phải là một trong {choices}, nhận {value!r}")
    return value


def env_path(name: str, default: Path) -> Path:
    return Path(env_str(name, str(default))).expanduser().resolve()


def env_url(name: str, default: str) -> str:
    value = env_str(name, default).rstrip("/")
    if not value.startswith(("http://", "https://")):
        raise ValueError(f"{name} phải là URL http(s), nhận {value!r}")
    return value


def bundle_root() -> Path:
    """Gốc repo: OCR_ENGINE_BUNDLE nếu có (bin/*.sh đặt), không thì suy từ vị trí mã nguồn."""
    return Path(os.getenv("OCR_ENGINE_BUNDLE") or Path(__file__).resolve().parents[2]).resolve()


# ---------------------------------------------------------------- health

async def probe(client: httpx.AsyncClient, url: str, *, timeout: float = 2.0) -> dict[str, Any]:
    """Gọi GET url; ok khi HTTP 2xx. Không ném lỗi: trả {ok, status|error} để ghép vào /health/ready."""
    try:
        response = await client.get(url, timeout=timeout, headers=forward_headers())
        return {"ok": response.is_success, "status": response.status_code}
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}


def install_health(app: FastAPI, service: str, checks: Callable[[], Awaitable[dict[str, dict[str, Any]]]],
                   *, required: tuple[str, ...]) -> None:
    """/health/live luôn 200 khi process chạy; /health/ready 200 khi mọi check trong `required` ok, còn lại chỉ báo."""

    @app.get("/health/live")
    async def live():
        return {"status": "live", "service": service}

    @app.get("/health/ready")
    async def ready():
        details = await checks()
        ok = all(details.get(name, {}).get("ok") for name in required)
        return JSONResponse({"status": "ready" if ok else "unavailable", "service": service, "checks": details},
                            status_code=200 if ok else 503)


# ---------------------------------------------------------------- chạy

def serve_parser(description: str, port: int) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=port)
    return parser


def run(app: FastAPI, host: str, port: int) -> None:
    import uvicorn
    os.umask(0o077)
    uvicorn.run(app, host=host, port=port, workers=1, proxy_headers=False, timeout_keep_alive=5,
                limit_concurrency=64, access_log=False, log_config=None)
