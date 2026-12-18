"""Single resident GPU worker. The API supervises this separate process."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import sys
import threading
import uuid

from . import cli
from .settings import Settings
from .store import Store


class Indexer:
    """Embedding BGE-M3 trên GPU + ghi Qdrant. Lỗi ở đây không bao giờ làm hỏng job OCR."""

    def __init__(self, settings: Settings, store: Store):
        self.store, self.embedder, self.chunks, self.error = store, None, None, None
        store.recover_index()
        try:
            config = settings.index_config()
            self.chunks = config.store()
            self.embedder = config.embedder(settings.device)
            self.embedder.encode(["khởi động"])
        except Exception as exc:
            self.embedder, self.error = None, f"{type(exc).__name__}: {exc}"[:500]
            print(f"Index unavailable: {self.error}", file=sys.stderr, flush=True)
            return
        try:  # Qdrant chưa chạy không chặn worker: mỗi lần index sẽ thử lại và báo lỗi vào job.
            self.chunks.ensure()
        except Exception as exc:
            print(f"Qdrant not reachable yet: {type(exc).__name__}: {exc}"[:500], file=sys.stderr, flush=True)

    def details(self):
        if self.embedder is None:
            return {"ready": False, "error": self.error}
        return {"ready": True, "embedder": self.embedder.details(), "collection": self.chunks.collection}

    def run(self, job, data):
        from ocr_index import index_result
        if self.embedder is None:
            self.store.set_index(job["id"], "failed", {"error": f"Index unavailable: {self.error}"}, only_from=("indexing",))
            return
        try:
            info = index_result(data / job["result_path"], embedder=self.embedder, store=self.chunks,
                                document_id=job["document_id"], job_id=job["id"], filename=job["filename"])
            self.store.set_index(job["id"], "indexed", info, only_from=("indexing",))
        except Exception as exc:
            if type(exc).__name__ == "OutOfMemoryError":
                import torch
                torch.cuda.empty_cache()
            self.store.set_index(job["id"], "failed", {"error": f"{type(exc).__name__}: {exc}"[:1000]}, only_from=("indexing",))


def main():
    settings = Settings.from_env()
    store = Store(settings.data)
    lock = (settings.data / "gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = threading.Event()
    worker_id = uuid.uuid4().hex
    state = {"status": "warming", "details": {"worker_pid": os.getpid()}}
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())

    def heartbeat():
        while not stop.is_set():
            try:
                store.heartbeat(worker_id, state["status"], state["details"])
            except Exception as exc:
                print(f"heartbeat: {type(exc).__name__}", file=sys.stderr, flush=True)
            stop.wait(5)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        from .runtime import DocumentEngine
        engine = DocumentEngine(settings)
        engine.warmup()
        indexer = Indexer(settings, store)
        state.update(status="ready", details={**engine.details(), "index": indexer.details()})
        store.heartbeat(worker_id, state["status"], state["details"])
        while not stop.is_set():
            # Index trước: nhanh (vài giây) và để kết quả vừa OCR tìm được ngay.
            pending = store.claim_index()
            if pending is not None:
                indexer.run(pending, settings.data)
                continue
            job = store.claim(worker_id)
            if job is None:
                stop.wait(.25)
                continue
            directory = settings.data / "jobs" / job["id"]
            attempt = directory / f"attempt-{job['attempt']}"
            attempt.mkdir(mode=0o700, exist_ok=True)
            output = attempt / "result"
            try:
                source = directory / ("source" + job["suffix"])
                if source.is_symlink() or cli.sha256_file(source) != job["input_sha256"]:
                    store.finish(job["id"], worker_id, status="failed", code="SOURCE_CHANGED", error="Local input checksum changed")
                    continue
                # Recover a finished artifact set if the prior process died after rename.
                manifest, adopted = None, None
                for previous in range(1, job["attempt"]):
                    candidate = directory / f"attempt-{previous}/result"
                    marker = candidate / "manifest.json"
                    if not marker.is_file():
                        continue
                    try:
                        value = json.loads(marker.read_text(encoding="utf-8"))
                        if value["input"]["sha256"] != job["input_sha256"] or not value["artifacts"]:
                            continue
                        if all((candidate / name).resolve().is_relative_to(candidate.resolve()) and not (candidate / name).is_symlink()
                               and cli.sha256_file(candidate / name) == metadata["sha256"] for name, metadata in value["artifacts"].items()):
                            manifest, adopted = value, candidate
                            break
                    except (OSError, ValueError, KeyError, TypeError):
                        continue  # An incomplete/corrupt marker must never be adopted.
                if manifest is None:
                    from loguru import logger
                    with (directory / "engine.log").open("a", encoding="utf-8") as log:
                        sink = logger.add(log, colorize=False)
                        try:
                            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                                logger.info("job_id={} document_id={} attempt={} worker_id={}", job["id"], job["document_id"], job["attempt"], worker_id)
                                manifest = engine.process(source, output,
                                                          parse_method=job["parse_method"], inspection=job["inspection"],
                                                          auto_rotate=job.get("auto_rotate"), dewarp=job.get("dewarp"),
                                                          storing=lambda: store.storing(job["id"], worker_id))
                        finally:
                            logger.remove(sink)
                result = adopted or output
                store.finish(job["id"], worker_id, status="completed", manifest=manifest,
                             result_path=result.relative_to(settings.data).as_posix(), index_default=settings.index)
                state["details"] = {**engine.details(), "index": indexer.details()}
            except Exception as exc:
                import torch
                oom = isinstance(exc, torch.cuda.OutOfMemoryError)
                code = "GPU_OOM" if oom else "INVALID_INPUT" if isinstance(exc, (ValueError, UnicodeError)) else "ENGINE_ERROR"
                store.finish(job["id"], worker_id, status="queued" if oom and job["attempt"] < 2 else "failed",
                             code=code, error=str(exc)[:1000])
                if oom:
                    state["status"] = "restarting"
                    return 75
    except Exception as exc:
        state.update(status="unavailable", details={"error": str(exc)[:1000], "worker_pid": os.getpid()})
        store.heartbeat(worker_id, state["status"], state["details"])
        print(f"Worker unavailable: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        stop.set()
        thread.join(timeout=6)
        lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
