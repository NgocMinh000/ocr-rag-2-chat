"""Generate synthetic PDF/DOCX fixtures and optionally test the running web API."""
import argparse
import time
from pathlib import Path

import httpx
from docx import Document
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8780")
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/web-demo-fixtures")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true", help="Use existing fixtures without rewriting them")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = [line.strip() for line in (ROOT / "examples/expected/mineru_vi_test.md").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not args.reuse_existing:
        with Image.open(ROOT / "examples/mineru_vi_test.png") as source:
            source.convert("RGB").save(args.output / "kiem-thu-tieng-viet.pdf", resolution=150)
        document = Document()
        for line in expected:
            document.add_paragraph(line)
        document.save(args.output / "kiem-thu-tieng-viet.docx")
    if args.prepare_only:
        print(args.output)
        return
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for suffix, processor in (("pdf", "mineru_pipeline"), ("docx", "office_native")):
            path = args.output / f"kiem-thu-tieng-viet.{suffix}"
            response = client.post("/api/jobs", params={"filename": path.name, "parse_method": "ocr" if suffix == "pdf" else "auto",
                                                         "inspection": "true"},
                                   headers={"Idempotency-Key": f"smoke-web-{suffix}-{time.time_ns()}",
                                            "Content-Type": "application/octet-stream"},
                                   content=path.read_bytes())
            response.raise_for_status()
            job_id = response.json()["id"]
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                job = client.get(f"/api/jobs/{job_id}").json()
                if job["status"] in {"completed", "failed"}:
                    break
                time.sleep(1)
            assert job["status"] == "completed", job
            assert job["manifest"]["processor"] == processor, job
            text = client.get(f"/api/jobs/{job_id}/artifacts/document.md").text
            assert all(line in text for line in expected), text
            assert "\ufffd" not in text and "\u25a1" not in text
            preview = client.get(f"/api/jobs/{job_id}/preview")
            preview.raise_for_status()
            inspection = client.get(f"/api/jobs/{job_id}/inspection").json()
            assert inspection['available'], inspection
            if suffix == "pdf":
                assert set(inspection['visualizations']) == {'layout', 'span'}, inspection
                assert preview.json()['pages'] == 1
                page = client.get(f"/api/jobs/{job_id}/pages/1")
                assert page.status_code == 200 and page.content.startswith(b'\x89PNG')
                for mode in ('layout', 'span'):
                    annotated = client.get(f"/api/jobs/{job_id}/pages/1?mode={mode}")
                    annotated.raise_for_status()
                    assert annotated.content.startswith(b'\x89PNG') and annotated.content != page.content
                    download = client.get(f"/api/jobs/{job_id}/visualizations/{mode}")
                    assert download.content.startswith(b'%PDF-')
                assert inspection['captured'] >= 5, inspection
                crop_text = '\n'.join(c['text'] or '' for c in inspection['crops'])
                assert all(line in crop_text for line in expected), crop_text
                for crop in inspection['crops']:
                    response = client.get(f"/api/jobs/{job_id}/crops/{crop['filename']}")
                    assert response.status_code == 200 and response.content.startswith(b'\x89PNG')
            else:
                assert all(line in preview.json()['text'] for line in expected)
                assert inspection['captured'] == 0
            print(f"PASS {suffix}: {processor}, 5/5 Vietnamese lines, job={job_id}", flush=True)


if __name__ == "__main__":
    main()
