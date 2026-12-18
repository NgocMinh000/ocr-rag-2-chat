"""Tác vụ nền thay topic trạng thái của Kafka: gửi tài liệu `uploaded` sang Service 1, hỏi trạng thái job của tài
liệu `processing`/`indexing` và ánh xạ theo bảng ở docs/SERVICES.md mục 4.1.

Khởi động lại giữa chừng không cần bước phục hồi riêng: tài liệu dở vẫn ở trạng thái hoạt động, và gửi lại cùng
Idempotency-Key thì Service 1 trả đúng job cũ.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from service_contracts import DocumentStatus

from .db import Database
from .ocr_client import OCRClient, OCRError
from .settings import Settings
from .storage import FileStorage

S = DocumentStatus
RUNNING_JOB = {"queued", "processing", "storing"}


class KeyedLocks:
    """Khóa theo document_id trong một process: poller và request xóa không cùng thao tác một tài liệu."""

    def __init__(self):
        self._locks: dict[str, list] = {}

    @asynccontextmanager
    async def hold(self, key: str):
        entry = self._locks.setdefault(key, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] == 0:
                self._locks.pop(key, None)


def idempotency_key(doc: dict[str, Any]) -> str:
    return f"doc-{doc['document_id']}-g{doc['generation']}"


def map_job(job: dict[str, Any]) -> tuple[DocumentStatus, dict[str, Any]]:
    """Trạng thái job Service 1 → (trạng thái tài liệu, cột cập nhật thêm)."""
    status, index_state, info = job["status"], job.get("index_state"), job.get("index_info") or {}
    if status in RUNNING_JOB:
        return S.processing, {}
    if status == "completed":
        if index_state in (None, "pending", "indexing"):
            return S.indexing, {}
        if index_state == "indexed":
            return S.ready, {"points": info.get("points"), "pages": info.get("pages"), "error": None}
        reason = {"skipped": "Service 1 không index job này (OCR_ENGINE_INDEX=off?)",
                  "deleted": "Chunk của tài liệu đã bị xóa ở Service 1"}.get(index_state)
        return S.failed, {"error": reason or f"Index lỗi: {info.get('error') or index_state}"}
    error = job.get("error") or job.get("error_code") or status
    return S.failed, {"error": f"OCR {status}: {error}"[:1000]}


class Poller:
    def __init__(self, db: Database, storage: FileStorage, ocr: OCRClient, settings: Settings, locks: KeyedLocks,
                 logger: logging.Logger):
        self.db, self.storage, self.ocr, self.settings, self.locks, self.logger = db, storage, ocr, settings, locks, logger
        self._wake = asyncio.Event()
        self._unreachable = False

    def wake(self) -> None:
        """Có tài liệu mới: chạy vòng tiếp ngay, không chờ hết chu kỳ."""
        self._wake.set()

    async def run(self) -> None:
        while True:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                self.logger.exception("poller round failed")
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.settings.poll_seconds)
            except TimeoutError:
                pass
            self._wake.clear()

    async def run_once(self, now: float | None = None) -> int:
        """Một vòng qua các tài liệu đang hoạt động; trả số tài liệu đổi trạng thái."""
        changed = 0
        for doc in self.db.active():
            async with self.locks.hold(doc["document_id"]):
                fresh = self.db.get(doc["document_id"])
                if fresh is None or fresh["status"] not in (S.uploaded, S.processing, S.indexing):
                    continue
                if fresh["status"] == S.uploaded:
                    changed += await self._submit(fresh, time.time() if now is None else now)
                else:
                    changed += await self._check(fresh)
        return changed

    async def _submit(self, doc: dict[str, Any], now: float) -> int:
        if doc["next_attempt_at"] and doc["next_attempt_at"] > now:
            return 0
        document_id = doc["document_id"]
        path = self.storage.path(document_id, doc["suffix"])
        if not path.is_file():
            self.db.update(document_id, expect=[S.uploaded], status=S.failed, error="File gốc không còn trên đĩa")
            return 1
        try:
            job = await self.ocr.submit(path, document_id=document_id, filename=doc["filename"], key=idempotency_key(doc))
        except OCRError as exc:
            attempts = doc["attempts"] + 1
            if not exc.retryable or attempts >= self.settings.submit_attempts:
                self.logger.warning("submit %s failed for good after %d attempt(s): %s", document_id, attempts, exc)
                self.db.update(document_id, expect=[S.uploaded], status=S.failed, attempts=attempts, error=str(exc)[:1000])
                return 1
            delay = min(self.settings.retry_base_seconds * 2 ** (attempts - 1), self.settings.retry_max_seconds)
            self.logger.info("submit %s attempt %d failed, retry in %.0fs: %s", document_id, attempts, delay, exc)
            self.db.update(document_id, expect=[S.uploaded], attempts=attempts, next_attempt_at=now + delay,
                           error=f"Đang chờ Service 1: {exc}"[:1000])
            return 0
        status, fields = map_job(job)
        self.logger.info("submitted %s as job %s (%s)", document_id, job["job_id"], job["status"])
        self.db.update(document_id, expect=[S.uploaded], status=status, job_id=job["job_id"], next_attempt_at=None,
                       **{"error": None, **fields})
        return 1

    async def _check(self, doc: dict[str, Any]) -> int:
        try:
            job = await self.ocr.job(doc["job_id"])
        except OCRError as exc:
            if exc.retryable:
                if not self._unreachable:
                    self.logger.warning("cannot poll Service 1: %s", exc)
                self._unreachable = True
                return 0
            self.db.update(doc["document_id"], expect=[doc["status"]], status=S.failed,
                           error=f"Job {doc['job_id']} không còn ở Service 1: {exc}"[:1000])
            return 1
        if self._unreachable:
            self.logger.info("Service 1 reachable again")
            self._unreachable = False
        status, fields = map_job(job)
        if status == doc["status"] and all(doc.get(k) == v for k, v in fields.items()):
            return 0
        self.logger.info("document %s: %s → %s", doc["document_id"], doc["status"], status.value)
        self.db.update(doc["document_id"], expect=[doc["status"]], status=status, **fields)
        return 1
