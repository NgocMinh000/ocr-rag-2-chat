"""Client Service 1 (ocr) cho mini_backend: gửi job từ file trên server, hỏi trạng thái, xóa tài liệu, lấy ảnh trang."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from service_common import forward_headers

# Lỗi tạm (thử lại sau): Service 1 chưa ready, hàng đợi/upload đầy, timeout phía Service 1, lỗi 5xx.
RETRYABLE = {408, 429, 500, 502, 503, 504, 507}


@dataclass
class OCRError(Exception):
    message: str
    status: int | None = None      # None = không kết nối được
    retryable: bool = True

    def __str__(self) -> str:
        return self.message


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return f"Service 1 HTTP {response.status_code}: {str(detail or response.text)[:300]}"


class OCRClient:
    def __init__(self, http: httpx.AsyncClient, url: str, timeout: float = 30):
        self.http, self.url, self.timeout = http, url.rstrip("/"), timeout

    async def _call(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            return await self.http.request(method, f"{self.url}{path}", timeout=self.timeout,
                                           headers={**forward_headers(), **kwargs.pop("headers", {})}, **kwargs)
        except httpx.TimeoutException as exc:
            raise OCRError(f"Service 1 timeout: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise OCRError(f"Không kết nối được Service 1: {type(exc).__name__}") from exc

    async def submit(self, path: Path, *, document_id: str, filename: str, key: str) -> dict[str, Any]:
        """OCR + index file có sẵn trên server. Cùng `key` gửi lại → Service 1 trả đúng job cũ."""
        response = await self._call("POST", "/v1/ocr/jobs/from-server",
                                    params={"path": str(path), "document_id": document_id, "filename": filename,
                                            "index": "true"},
                                    headers={"Idempotency-Key": key})
        if response.status_code in (200, 202):
            return response.json()
        raise OCRError(_detail(response), response.status_code, response.status_code in RETRYABLE)

    async def job(self, job_id: str) -> dict[str, Any]:
        response = await self._call("GET", f"/v1/ocr/jobs/{job_id}")
        if response.status_code == 200:
            return response.json()
        raise OCRError(_detail(response), response.status_code, response.status_code != 404)

    async def delete(self, document_id: str) -> dict[str, Any] | None:
        """Xóa chunk trong Qdrant. None khi Service 1 không biết tài liệu này (chưa từng gửi được)."""
        response = await self._call("DELETE", f"/v1/documents/{document_id}")
        if response.status_code == 200:
            return response.json()
        if response.status_code == 404:
            return None
        raise OCRError(_detail(response), response.status_code, response.status_code != 409)

    async def page(self, job_id: str, page: int) -> bytes:
        response = await self._call("GET", f"/api/jobs/{job_id}/pages/{page}")
        if response.status_code == 200:
            return response.content
        raise OCRError(_detail(response), response.status_code, response.status_code >= 500)
