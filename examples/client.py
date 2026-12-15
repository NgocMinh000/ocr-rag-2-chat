"""Minimal API client: upload -> poll -> read result. No storage integration."""
from __future__ import annotations

import argparse
import time
import uuid
from pathlib import Path

import httpx


def run(url, source: Path, *, key, document_id="", parse_method="auto", inspection=False, timeout=7200):
    """Reuse key after an ambiguous upload timeout; do not generate a new key when retrying."""
    with httpx.Client(base_url=url.rstrip("/"),
                      timeout=httpx.Timeout(300, connect=10), follow_redirects=False) as client:
        with source.open("rb") as stream:
            response = client.post("/v1/ocr/jobs", params=dict(filename=source.name, document_id=document_id,
                                   parse_method=parse_method, inspection=str(inspection).lower()),
                                   content=stream, headers={"Content-Type": "application/octet-stream", "Idempotency-Key": key})
        response.raise_for_status()
        job = response.json()
        print(f"job_id={job['job_id']}", flush=True)
        deadline = time.monotonic() + timeout
        while job["status"] not in {"completed", "failed", "canceled"}:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Client wait expired; job is still queryable: {job['job_id']}")
            time.sleep(2)
            response = client.get(job["status_url"])
            response.raise_for_status()
            job = response.json()
        if job["status"] != "completed":
            raise RuntimeError(f"{job['status']}: {job.get('error_code')}: {job.get('error')}")
        response = client.get(job["result_url"])
        response.raise_for_status()
        return response.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--key", default=None, help="Stable idempotency key; reuse when retrying")
    parser.add_argument("--document-id", default="")
    parser.add_argument("--parse-method", choices=("auto", "ocr"), default="auto")
    args = parser.parse_args()
    key = args.key or uuid.uuid4().hex
    print(f"Idempotency-Key={key}", flush=True)
    result = run(args.url, args.file, key=key, document_id=args.document_id, parse_method=args.parse_method)
    print(result["markdown"])


if __name__ == "__main__":
    main()
