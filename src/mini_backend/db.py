"""Registry tài liệu + outbox của mini_backend (SQLite WAL), thay bảng tài liệu của BE hệ thống lớn.

Mỗi lần đổi `status` ghi một dòng outbox trong cùng transaction (docs/SERVICES.md mục 5.5); khi có Kafka, một
process đọc outbox theo `seq` và publish. Mọi chuyển trạng thái có điều kiện `status IN (...)` để poller và request
xóa không ghi đè lên nhau.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from service_contracts import CONTRACT_VERSION, Document, DocumentEvent, DocumentStatus

SCHEMA_VERSION = 1
ACTIVE = (DocumentStatus.uploaded, DocumentStatus.processing, DocumentStatus.indexing)

EVENT_TYPES = {DocumentStatus.uploaded: "document.submitted", DocumentStatus.processing: "document.processing",
               DocumentStatus.indexing: "document.indexing", DocumentStatus.ready: "document.ready",
               DocumentStatus.failed: "document.failed", DocumentStatus.deleted: "document.deleted"}

_UPDATABLE = {"status", "job_id", "pages", "points", "error", "attempts", "generation", "next_attempt_at", "deleted_at"}


def _time(value: float | None) -> datetime | None:
    return None if value is None else datetime.fromtimestamp(value, tz=timezone.utc)


class Database:
    def __init__(self, data: Path):
        self.path = Path(data) / "backend.sqlite3"
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"{self.path}: schema {version} mới hơn bản này ({SCHEMA_VERSION})")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY, filename TEXT NOT NULL, suffix TEXT NOT NULL,
                    size INTEGER NOT NULL, sha256 TEXT NOT NULL, status TEXT NOT NULL,
                    job_id TEXT, pages INTEGER, points INTEGER, error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,      -- số lần gửi sang Service 1 bị lỗi tạm
                    generation INTEGER NOT NULL DEFAULT 0,    -- tăng khi xử lý lại tài liệu failed (khóa idempotency mới)
                    next_attempt_at REAL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, deleted_at REAL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS live_sha256 ON documents(sha256) WHERE status != 'deleted';
                CREATE INDEX IF NOT EXISTS by_status ON documents(status, created_at);
                CREATE TABLE IF NOT EXISTS outbox (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL, type TEXT NOT NULL,
                    document_id TEXT NOT NULL, job_id TEXT, status TEXT NOT NULL, error TEXT,
                    occurred_at REAL NOT NULL, version INTEGER NOT NULL, published_at REAL
                );
            """)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    # ------------------------------------------------------------------ đọc

    @staticmethod
    def row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return None if row is None else dict(row)

    @staticmethod
    def document(row: dict[str, Any], *, duplicate: bool = False) -> Document:
        return Document(**{k: row[k] for k in ("document_id", "filename", "suffix", "size", "sha256", "status", "job_id",
                                               "pages", "points", "error")},
                        created_at=_time(row["created_at"]), updated_at=_time(row["updated_at"]), duplicate=duplicate)

    def get(self, document_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return self.row(db.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone())

    def live_by_sha256(self, sha256: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return self.row(db.execute("SELECT * FROM documents WHERE sha256=? AND status!='deleted'", (sha256,)).fetchone())

    def list(self, *, status: DocumentStatus | None = None, limit: int = 50, offset: int = 0,
             include_deleted: bool = False) -> tuple[list[dict[str, Any]], int]:
        where, args = ("WHERE status=?", [status.value]) if status else (("", []) if include_deleted else ("WHERE status!='deleted'", []))
        with self.connect() as db:
            total = db.execute(f"SELECT COUNT(*) FROM documents {where}", args).fetchone()[0]
            rows = db.execute(f"SELECT * FROM documents {where} ORDER BY created_at DESC, document_id LIMIT ? OFFSET ?",
                              [*args, limit, offset]).fetchall()
        return [dict(r) for r in rows], total

    def active(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM documents WHERE status IN (?,?,?) ORDER BY created_at", [s.value for s in ACTIVE])]

    def events(self, *, after: int = 0, limit: int = 100) -> list[tuple[int, DocumentEvent]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM outbox WHERE seq>? ORDER BY seq LIMIT ?", (after, limit)).fetchall()
        return [(r["seq"], DocumentEvent(event_id=r["event_id"], type=r["type"], document_id=r["document_id"],
                                         job_id=r["job_id"], status=r["status"], error=r["error"],
                                         occurred_at=_time(r["occurred_at"]), version=r["version"])) for r in rows]

    # ------------------------------------------------------------------ ghi

    @staticmethod
    def _event(db: sqlite3.Connection, doc: dict[str, Any], now: float) -> None:
        status = DocumentStatus(doc["status"])
        db.execute("INSERT INTO outbox(event_id,type,document_id,job_id,status,error,occurred_at,version) VALUES (?,?,?,?,?,?,?,?)",
                   (str(uuid.uuid4()), EVENT_TYPES[status], doc["document_id"], doc["job_id"], status.value, doc["error"],
                    now, CONTRACT_VERSION))

    def create(self, document_id: str, *, filename: str, suffix: str, size: int, sha256: str) -> tuple[dict[str, Any], bool]:
        """Ghi tài liệu mới (uploaded). Trùng sha256 với tài liệu chưa xóa → (tài liệu cũ, False)."""
        now = time.time()
        doc = dict(document_id=document_id, filename=filename, suffix=suffix, size=size, sha256=sha256,
                   status=DocumentStatus.uploaded.value, job_id=None, pages=None, points=None, error=None,
                   attempts=0, generation=0, next_attempt_at=None, created_at=now, updated_at=now, deleted_at=None)
        try:
            with self.connect() as db:
                db.execute(f"INSERT INTO documents({','.join(doc)}) VALUES ({','.join('?' * len(doc))})", list(doc.values()))
                self._event(db, doc, now)
        except sqlite3.IntegrityError:
            existing = self.live_by_sha256(sha256)
            if existing is None:  # tài liệu kia vừa bị xóa giữa chừng: thử lại một lần
                return self.create(document_id, filename=filename, suffix=suffix, size=size, sha256=sha256)
            return existing, False
        return doc, True

    def update(self, document_id: str, *, expect: Iterable[DocumentStatus], **fields) -> dict[str, Any] | None:
        """Cập nhật nếu trạng thái hiện tại thuộc `expect`; đổi `status` thì ghi outbox. None nếu không khớp."""
        unknown = set(fields) - _UPDATABLE
        if unknown:
            raise ValueError(f"không cập nhật được cột {sorted(unknown)}")
        if isinstance(fields.get("status"), DocumentStatus):
            fields["status"] = fields["status"].value
        expected = [DocumentStatus(s).value for s in expect]
        now = time.time()
        with self.connect() as db:
            before = self.row(db.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone())
            if before is None or before["status"] not in expected:
                return None
            sets = ", ".join(f"{name}=?" for name in fields)
            db.execute(f"UPDATE documents SET {sets}{', ' if sets else ''}updated_at=? WHERE document_id=?",
                       [*fields.values(), now, document_id])
            after = {**before, **fields, "updated_at": now}
            if after["status"] != before["status"] or fields.get("generation", before["generation"]) != before["generation"]:
                self._event(db, after, now)
        return after
