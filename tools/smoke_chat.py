"""Smoke test đầu-cuối qua chat (Service 3): upload → chờ ready → hỏi → có trích dẫn trỏ vào tài liệu vừa upload →
mở được ảnh trang. Cần cả bộ đang chạy (bin/up.sh start).

    .venv/bin/python tools/smoke_chat.py FILE "Câu hỏi về nội dung FILE?" [--url http://127.0.0.1:8783] [--keep]

Mặc định xóa phiên và tài liệu (nếu do lần chạy này tạo) khi xong. Mã thoát 0 khi đạt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx


def events(response: httpx.Response):
    name, data = None, []
    for line in response.iter_lines():
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line and name:
            yield name, json.loads("\n".join(data))
            name, data = None, []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path)
    parser.add_argument("question")
    parser.add_argument("--url", default="http://127.0.0.1:8783")
    parser.add_argument("--timeout", type=float, default=900, help="chờ tài liệu ready tối đa (giây)")
    parser.add_argument("--keep", action="store_true", help="giữ phiên và tài liệu sau khi chạy")
    args = parser.parse_args(argv)
    failures: list[str] = []
    started = time.monotonic()
    headers = {"X-Client-ID": "smoke-chat"}

    with httpx.Client(base_url=args.url.rstrip("/"), timeout=httpx.Timeout(600, connect=5), headers=headers) as c:
        print("status:", c.get("/api/status").json())
        with args.file.open("rb") as stream:
            upload = c.post("/api/documents", files={"file": (args.file.name, stream)})
        upload.raise_for_status()
        doc = upload.json()
        created_doc = upload.status_code == 201
        print(f"upload: HTTP {upload.status_code} document_id={doc['document_id']} status={doc['status']}"
              f"{' (trùng tài liệu đã có)' if not created_doc else ''}")
        last = None
        deadline = time.monotonic() + args.timeout
        while doc["status"] not in ("ready", "failed", "deleted"):
            if time.monotonic() > deadline:
                failures.append(f"tài liệu chưa ready sau {args.timeout:.0f} s (đang {doc['status']})")
                break
            time.sleep(2)
            doc = c.get(f"/api/documents/{doc['document_id']}").json()
            if doc["status"] != last:
                print(f"  {time.monotonic() - started:6.1f}s {doc['status']}" + (f" ({doc['error']})" if doc["error"] else ""))
                last = doc["status"]
        if doc["status"] != "ready":
            failures.append(f"tài liệu {doc['status']}: {doc.get('error')}")
        else:
            print(f"ready: {doc['pages']} trang, {doc['points']} point")
            conv = c.post("/api/conversations", json={}).json()
            asked = time.monotonic()
            saved, names = None, []
            with c.stream("POST", f"/api/conversations/{conv['id']}/messages", json={"content": args.question}) as response:
                response.raise_for_status()
                for name, data in events(response):
                    names.append(name if name != "stage" else f"stage:{data['stage']}")
                    if name == "saved":
                        saved = data
            print("events:", " → ".join(names))
            print(f"answer ({time.monotonic() - asked:.1f}s, {saved and saved['status']}): {saved and saved['content']}")
            if not saved or saved["status"] != "answered":
                failures.append(f"không có câu trả lời (status={saved and saved['status']}, error={saved and saved['error']})")
            else:
                cites = saved["citations"] or []
                for cite in cites:
                    print(f"  [{cite['n']}] {cite['filename']} trang {cite['page'] + 1}: {cite['text'][:100]!r}")
                ours = [x for x in cites if x["document_id"] == doc["document_id"]]
                if not ours:
                    failures.append("không trích dẫn nào trỏ vào tài liệu vừa upload")
                else:
                    page = c.get(f"/api/documents/{doc['document_id']}/pages/{ours[0]['page'] + 1}")
                    ok = page.status_code == 200 and page.headers.get("content-type") == "image/png"
                    print(f"page image: HTTP {page.status_code}, {len(page.content)} byte")
                    if not ok:
                        failures.append("không mở được ảnh trang của trích dẫn")
            if not args.keep:
                c.delete(f"/api/conversations/{conv['id']}")
        if not args.keep and created_doc and doc["status"] in ("ready", "failed"):
            deleted = c.delete(f"/api/documents/{doc['document_id']}")
            print(f"cleanup: xóa tài liệu HTTP {deleted.status_code}")

    print(f"total {time.monotonic() - started:.1f}s:", "OK" if not failures else "FAIL")
    for failure in failures:
        print("  -", failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
