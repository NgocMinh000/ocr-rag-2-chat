"""Durable local scheduler for a single GPU engine instance (SQLite WAL)."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class Conflict(Exception):
    pass


class Full(Exception):
    pass


class Store:
    def __init__(self, data: Path):
        self.data = Path(data)
        self.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.data / "engine.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL,
                    fingerprint TEXT NOT NULL, document_id TEXT NOT NULL,
                    filename TEXT NOT NULL, suffix TEXT NOT NULL, size INTEGER NOT NULL,
                    input_sha256 TEXT NOT NULL, parse_method TEXT NOT NULL, inspection INTEGER NOT NULL,
                    auto_rotate INTEGER, dewarp INTEGER,
                    index_requested INTEGER, index_state TEXT, index_info TEXT,
                    status TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
                    worker_id TEXT, lease_until REAL, result_path TEXT, manifest TEXT,
                    error TEXT, error_code TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                    started_at REAL, finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS queue ON jobs(status,created_at);
                CREATE TABLE IF NOT EXISTS worker (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    id TEXT, status TEXT, heartbeat REAL, details TEXT
                );
            """)
            # Schema 2 adds jobs.auto_rotate (NULL = follow the server setting); upgrade v1 databases in place.
            # Schema 3 adds jobs.dewarp (same convention).
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            if "auto_rotate" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN auto_rotate INTEGER")
            if "dewarp" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN dewarp INTEGER")
            # Schema 4: embedding/Qdrant index per job. index_requested NULL = follow the server setting;
            # index_state NULL (not completed yet) | pending | indexing | indexed | failed | skipped | deleted.
            for name, kind in (("index_requested", "INTEGER"), ("index_state", "TEXT"), ("index_info", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
            db.execute("CREATE INDEX IF NOT EXISTS index_queue ON jobs(index_state,finished_at)")
            db.execute("PRAGMA user_version=4")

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

    @staticmethod
    def job(row):
        if row is None:
            return None
        value = dict(row)
        value["inspection"] = bool(value["inspection"])
        value["auto_rotate"] = None if value.get("auto_rotate") is None else bool(value["auto_rotate"])
        value["dewarp"] = None if value.get("dewarp") is None else bool(value["dewarp"])
        value["index_requested"] = None if value.get("index_requested") is None else bool(value["index_requested"])
        value["index_info"] = json.loads(value["index_info"]) if value.get("index_info") else None
        value["manifest"] = json.loads(value["manifest"]) if value["manifest"] else None
        return value

    def get(self, job_id):
        with self.connect() as db:
            return self.job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list(self, limit=100, offset=0):
        with self.connect() as db:
            return [self.job(row) for row in db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset))]

    def counts(self):
        with self.connect() as db:
            return {row["status"]: row["n"] for row in db.execute("SELECT status,count(*) AS n FROM jobs GROUP BY status")}

    def create(self, job, key, fingerprint, max_pending):
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT * FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
            if previous:
                if previous["fingerprint"] != fingerprint:
                    raise Conflict("Idempotency-Key already used with a different document/options")
                return self.job(previous), False
            pending = db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','processing','storing')").fetchone()[0]
            if pending >= max_pending:
                raise Full("Engine queue is full")
            fields = ("id", "document_id", "filename", "suffix", "size", "input_sha256", "parse_method", "inspection", "auto_rotate", "dewarp", "index_requested")
            db.execute("INSERT INTO jobs (" + ",".join(fields) + ",idempotency_key,fingerprint,status,created_at,updated_at) VALUES (" + ",".join("?" for _ in range(len(fields) + 5)) + ")",
                       tuple(job.get(k) for k in fields) + (key, fingerprint, "queued", now, now))
            return self.job(db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()), True

    def claim(self, worker_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                return None
            now = time.time()
            db.execute("UPDATE jobs SET status='processing', attempt=attempt+1,worker_id=?,lease_until=?,started_at=?,updated_at=?,error=NULL,error_code=NULL WHERE id=? AND status='queued'",
                       (worker_id, now + 60, now, now, row[0]))
            return self.job(db.execute("SELECT * FROM jobs WHERE id=?", (row[0],)).fetchone())

    def heartbeat(self, worker_id, status, details):
        now = time.time()
        with self.connect() as db:
            db.execute("INSERT INTO worker VALUES (1,?,?,?,?) ON CONFLICT(singleton) DO UPDATE SET id=excluded.id,status=excluded.status,heartbeat=excluded.heartbeat,details=excluded.details",
                       (worker_id, status, now, json.dumps(details, ensure_ascii=False)))
            db.execute("UPDATE jobs SET lease_until=? WHERE worker_id=? AND status IN ('processing','storing')", (now + 60, worker_id))

    def worker(self):
        with self.connect() as db:
            row = db.execute("SELECT * FROM worker WHERE singleton=1").fetchone()
            if row is None:
                return {"status": "starting", "heartbeat": 0, "details": {}}
            value = dict(row)
            value["details"] = json.loads(value["details"] or "{}")
            return value

    def finish(self, job_id, worker_id, *, status, manifest=None, result_path=None, code=None, error=None, index_default=False):
        """index_default: server setting used when the job did not choose; a completed job becomes pending/skipped."""
        now = time.time()
        with self.connect() as db:
            count = db.execute("UPDATE jobs SET status=?,manifest=?,result_path=?,error_code=?,error=?,finished_at=?,updated_at=?,lease_until=NULL,"
                               "index_state=CASE WHEN ?='completed' THEN (CASE WHEN COALESCE(index_requested,?) THEN 'pending' ELSE 'skipped' END) ELSE NULL END,index_info=NULL "
                               "WHERE id=? AND worker_id=? AND status IN ('processing','storing')",
                               (status, json.dumps(manifest, ensure_ascii=False) if manifest else None, result_path,
                                code, error, None if status == "queued" else now, now, status, int(bool(index_default)), job_id, worker_id)).rowcount
            if count != 1:
                raise Conflict("Worker no longer owns this job")

    def storing(self, job_id, worker_id):
        with self.connect() as db:
            if db.execute("UPDATE jobs SET status='storing',updated_at=? WHERE id=? AND worker_id=? AND status='processing'", (time.time(), job_id, worker_id)).rowcount != 1:
                raise Conflict("Worker no longer owns this job")

    def cancel(self, job_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return None
            if row[0] not in {"queued", "canceled"}:
                raise Conflict("Only queued jobs can be canceled")
            db.execute("UPDATE jobs SET status='canceled',finished_at=?,updated_at=? WHERE id=?", (time.time(), time.time(), job_id))
            return self.job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def recover(self, *, expired_only=False, timeout_job=None):
        """Called only after the supervisor confirmed the old GPU worker is dead."""
        recovered = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            query = "SELECT * FROM jobs WHERE status IN ('processing','storing')"
            params = ()
            if expired_only:
                query += " AND lease_until < ?"
                params = (time.time(),)
            for row in db.execute(query, params).fetchall():
                timed_out = row["id"] == timeout_job
                status = "failed" if row["attempt"] >= 2 or timed_out else "queued"
                code = "JOB_TIMEOUT" if timed_out else "WORKER_LOST"
                db.execute("UPDATE jobs SET status=?,worker_id=NULL,lease_until=NULL,error_code=?,error=?,updated_at=?,finished_at=? WHERE id=?",
                           (status, code, "GPU worker interrupted; retry scheduled" if status == "queued" else "GPU worker interrupted",
                            time.time(), time.time() if status == "failed" else None, row["id"]))
                recovered.append(row["id"])
        return recovered

    def set_index(self, job_id, state, info=None, *, only_from=None):
        """Đổi index_state; only_from giới hạn trạng thái nguồn (tránh ghi đè yêu cầu index lại mới hơn)."""
        query = "UPDATE jobs SET index_state=?,index_info=?,updated_at=? WHERE id=? AND status='completed'"
        params = [state, json.dumps(info, ensure_ascii=False) if info is not None else None, time.time(), job_id]
        if only_from:
            query += " AND index_state IN (" + ",".join("?" for _ in only_from) + ")"
            params += list(only_from)
        with self.connect() as db:
            return db.execute(query, params).rowcount == 1

    def request_index(self, job_id):
        """Yêu cầu (index lại): job đã xong thì vào hàng đợi index; job chưa xong thì index khi hoàn tất."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return None
            if row[0] in {"failed", "canceled"}:
                raise Conflict("Job did not complete; nothing to index")
            if row[0] == "completed":
                db.execute("UPDATE jobs SET index_state='pending',updated_at=? WHERE id=? AND index_state IS NOT 'indexing'", (time.time(), job_id))
            else:
                db.execute("UPDATE jobs SET index_requested=1,updated_at=? WHERE id=?", (time.time(), job_id))
            return self.job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def claim_index(self):
        """Job đã xong đang chờ index (yêu cầu index lại, hoặc lần trước bị ngắt), cũ nhất trước."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id FROM jobs WHERE status='completed' AND index_state='pending' ORDER BY finished_at LIMIT 1").fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET index_state='indexing',updated_at=? WHERE id=?", (time.time(), row[0]))
            return self.job(db.execute("SELECT * FROM jobs WHERE id=?", (row[0],)).fetchone())

    def recover_index(self):
        """Worker mới khởi động: các job đang 'indexing' của worker cũ quay lại hàng đợi."""
        with self.connect() as db:
            return db.execute("UPDATE jobs SET index_state='pending',updated_at=? WHERE index_state='indexing'", (time.time(),)).rowcount

    def check_document_deletable(self, document_id):
        """Số job của document_id (None nếu không có). Conflict khi còn job đang OCR hoặc đang chờ/đang index,
        vì index chạy sau lúc xóa sẽ ghi chunk trở lại."""
        with self.connect() as db:
            rows = db.execute("SELECT status,index_state FROM jobs WHERE document_id=?", (document_id,)).fetchall()
        if not rows:
            return None
        if any(r[0] in ("queued", "processing", "storing") or r[1] in ("pending", "indexing") for r in rows):
            raise Conflict("Document is still being processed or indexed; retry when it finishes")
        return len(rows)

    def mark_document_deleted(self, document_id):
        """Sau khi đã xóa chunk trong Qdrant: index_state=deleted cho các job đã xong. Không đụng job vừa được yêu cầu
        index lại (pending/indexing) trong lúc xóa: yêu cầu mới hơn thắng."""
        with self.connect() as db:
            return db.execute("UPDATE jobs SET index_state='deleted',index_info=NULL,updated_at=? WHERE document_id=? AND status='completed' "
                              "AND (index_state IS NULL OR index_state NOT IN ('pending','indexing'))", (time.time(), document_id)).rowcount

    def index_counts(self):
        with self.connect() as db:
            return {row[0]: row[1] for row in db.execute("SELECT index_state,count(*) FROM jobs WHERE index_state IS NOT NULL GROUP BY index_state")}

    def running(self):
        with self.connect() as db:
            return self.job(db.execute("SELECT * FROM jobs WHERE status IN ('processing','storing') LIMIT 1").fetchone())
