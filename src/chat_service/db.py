"""Phiên chat và tin nhắn của Service 3 (SQLite WAL; thay Redis/Postgres của thiết kế đầy đủ).

Kho tài liệu dùng chung nên phiên không gắn người dùng; `client_id` là id ngẫu nhiên trình duyệt tự sinh, chỉ để
mỗi trình duyệt thấy danh sách phiên của mình.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
TITLE_CHARS = 60


def title_from(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1].rstrip() + "…"


class Database:
    def __init__(self, data: Path):
        self.path = Path(data) / "chat.sqlite3"
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            if db.execute("PRAGMA user_version").fetchone()[0] > SCHEMA_VERSION:
                raise RuntimeError(f"{self.path}: schema mới hơn bản này")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, client_id TEXT NOT NULL, title TEXT NOT NULL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_client ON conversations(client_id, updated_at);
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,              -- user | assistant
                    content TEXT NOT NULL,
                    status TEXT,                     -- assistant: answered | insufficient_evidence | clarify | chitchat | error
                    query TEXT, error TEXT,
                    document_ids TEXT, citations TEXT, sources TEXT, timing TEXT,   -- JSON
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_conversation ON messages(conversation_id, created_at);
            """)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # ------------------------------------------------------------------ phiên

    def create_conversation(self, client_id: str, title: str = "") -> dict[str, Any]:
        now = time.time()
        conv = dict(id=uuid.uuid4().hex, client_id=client_id, title=title_from(title) if title else "Phiên mới",
                    created_at=now, updated_at=now)
        with self.connect() as db:
            db.execute("INSERT INTO conversations VALUES (:id,:client_id,:title,:created_at,:updated_at)", conv)
        return conv

    def conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        return dict(row) if row else None

    def conversations(self, client_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM conversations WHERE client_id=? ORDER BY updated_at DESC LIMIT ?",
                              (client_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def delete_conversation(self, conversation_id: str) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount > 0

    # ------------------------------------------------------------------ tin nhắn

    @staticmethod
    def message(row: sqlite3.Row | dict) -> dict[str, Any]:
        value = dict(row)
        for key in ("document_ids", "citations", "sources", "timing"):
            value[key] = json.loads(value[key]) if value[key] else None
        return value

    def messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at, rowid",
                              (conversation_id,)).fetchall()
        return [self.message(r) for r in rows]

    def add_message(self, conversation_id: str, role: str, content: str, *, status: str | None = None,
                    query: str | None = None, error: str | None = None, document_ids=None, citations=None,
                    sources=None, timing=None) -> dict[str, Any]:
        now = time.time()
        dump = lambda v: None if v is None else json.dumps(v, ensure_ascii=False)  # noqa: E731
        row = dict(id=uuid.uuid4().hex, conversation_id=conversation_id, role=role, content=content, status=status,
                   query=query, error=error, document_ids=dump(document_ids), citations=dump(citations),
                   sources=dump(sources), timing=dump(timing), created_at=now)
        with self.connect() as db:
            db.execute(f"INSERT INTO messages({','.join(row)}) VALUES ({','.join(':' + k for k in row)})", row)
            first = db.execute("SELECT COUNT(*) FROM messages WHERE conversation_id=? AND role='user'",
                               (conversation_id,)).fetchone()[0] == 1
            if role == "user" and first:
                db.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?", (title_from(content), now, conversation_id))
            else:
                db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, conversation_id))
        return self.message(row)
