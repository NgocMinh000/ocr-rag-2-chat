#!/usr/bin/env python3
"""Exercise the real running GPU API and write an evidence report (no storage adapters)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import time
import unicodedata
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8765")
    p.add_argument("--fixtures", type=Path, default=ROOT / "data/runs/web-demo-fixtures",
                   help="thư mục do tools/smoke_web_demo.py --prepare-only tạo")
    p.add_argument("--scan-pdf", type=Path, help="PDF scan nhiều trang cho bài kiểm tra kill worker")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--kill-worker-test", action="store_true", help="Local smoke server only; kills the exact engine worker PID")
    args = p.parse_args()
    fixtures = args.fixtures
    expected = (ROOT / "examples/expected/mineru_vi_test.md").read_text().splitlines()
    expected = [s.strip() for s in expected if s.strip()]
    checks = []
    with httpx.Client(base_url=args.url, timeout=300) as client:
        def ready():
            end = time.monotonic() + 300
            while time.monotonic() < end:
                response = client.get("/api/health")
                if response.json()["status"] == "ready":
                    return response.json()
                time.sleep(1)
            raise RuntimeError("Warmup did not become ready")

        initial = ready()

        def upload(path, key, **opts):
            with path.open("rb") as stream:
                response = client.post("/v1/ocr/jobs", params={"filename": path.name, **opts}, content=stream,
                                       headers={"Idempotency-Key": key, "Content-Type": "application/octet-stream"})
            response.raise_for_status()
            return response

        def wait(job):
            end = time.monotonic() + 300
            while time.monotonic() < end:
                response = client.get(job["status_url"])
                response.raise_for_status()
                value = response.json()
                if value["status"] == "completed":
                    result = client.get(value["result_url"])
                    result.raise_for_status()
                    result = result.json()
                    assert unicodedata.is_normalized("NFC", result["markdown"])
                    assert "\ufffd" not in result["markdown"] and "\u25a1" not in result["markdown"]
                    for artifact in result["artifacts"]:
                        data = client.get(artifact["url"])
                        data.raise_for_status()
                        assert len(data.content) == artifact["size"]
                        assert hashlib.sha256(data.content).hexdigest() == artifact["sha256"]
                    assert hashlib.sha256(client.get(result["manifest_url"]).content).hexdigest() == result["manifest_sha256"]
                    return value, result
                if value["status"] in {"failed", "canceled"}:
                    raise RuntimeError(value)
                time.sleep(.3)
            raise TimeoutError(job["id"])

        fixtures = [
            (ROOT / "examples/mineru_vi_test.png", "ocr", False, "mineru_pipeline"),
            (fixtures / "kiem-thu-tieng-viet.pdf", "auto", True, "mineru_pipeline"),
            (fixtures / "kiem-thu-tieng-viet.pdf", "ocr", True, "mineru_pipeline"),
            (fixtures / "kiem-thu-tieng-viet.docx", "auto", True, "office_native"),
        ]
        stamp = str(int(time.time()))
        for n, (path, method, inspection, processor) in enumerate(fixtures):
            key = f"smoke-{stamp}-{n}"
            response = upload(path, key, parse_method=method, inspection=str(inspection).lower())
            assert response.status_code == 202
            job, result = wait(response.json())
            assert result["processor"] == processor
            assert result["manifest"]["engine"]["worker_pid"] == initial["worker_pid"]
            assert result["manifest"]["engine"]["model_instance_id"] == initial["model_instance_id"]
            exact = sum(line in result["markdown"] for line in expected)
            if path.suffix == ".png":
                assert exact == 5
            repeat = upload(path, key, parse_method=method, inspection=str(inspection).lower())
            assert repeat.status_code == 200 and repeat.json()["id"] == job["id"] and repeat.json()["attempt"] == 1
            if inspection:
                index = client.get(f"/api/jobs/{job['id']}/inspection").json()
                if path.suffix == ".pdf":
                    assert set(index["visualizations"]) == {"layout", "span"}
                    info = client.get(f"/api/jobs/{job['id']}/preview")
                    info.raise_for_status()
                    for mode in ("source", "layout", "span"):
                        page = client.get(f"/api/jobs/{job['id']}/pages/1", params={"mode": mode})
                        page.raise_for_status()
                        assert page.headers["content-type"] == "image/png"
                    if method == "ocr":
                        assert index["captured"] > 0
                else:
                    assert index["visualizations"] == [] and index["captured"] == 0
                    assert client.get(f"/api/jobs/{job['id']}/preview").json()["kind"] == "docx"
            checks.append(dict(job_id=job["id"], filename=path.name, parse_method=method, processor=processor,
                               duration_seconds=result["manifest"]["duration_seconds"], exact_fixture_lines=exact,
                               artifact_count=len(result["artifacts"]), attempt=job["attempt"]))
            print(checks[-1], flush=True)

        recovery = None
        if args.kill_worker_test:
            if not args.scan_pdf:
                raise SystemExit("--kill-worker-test cần --scan-pdf")
            path = args.scan_pdf
            response = upload(path, f"smoke-{stamp}-kill", parse_method="ocr")
            job = response.json()
            end = time.monotonic() + 30
            while time.monotonic() < end:
                value = client.get(job["status_url"]).json()
                if value["status"] == "processing":
                    break
                time.sleep(.01)
            assert value["status"] == "processing"
            pid = initial["worker_pid"]
            command = Path(f"/proc/{pid}/cmdline").read_bytes()
            assert b"mineru_vietocr_engine.worker" in command
            os.kill(pid, signal.SIGKILL)
            value, result = wait(job)
            assert value["attempt"] == 2 and result["manifest"]["engine"]["worker_pid"] != pid
            recovery = dict(job_id=value["id"], attempt=value["attempt"], new_worker_pid=result["manifest"]["engine"]["worker_pid"])
            print("worker recovery:", recovery, flush=True)
        report = dict(status="passed", tested_at=time.time(), initial_engine=initial, documents=checks,
                      persistent_worker_verified=True, artifact_checksums_verified=True, recovery=recovery)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
