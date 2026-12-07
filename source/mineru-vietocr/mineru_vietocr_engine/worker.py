"""Single resident GPU worker. The API supervises this separate process."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import sys
import threading
import time
import uuid

from . import cli
from .settings import Settings
from .store import Store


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
        state.update(status="ready", details=engine.details())
        store.heartbeat(worker_id, state["status"], state["details"])
        while not stop.is_set():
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
                             result_path=result.relative_to(settings.data).as_posix())
                state["details"] = engine.details()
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
