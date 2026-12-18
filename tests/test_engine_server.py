"""Contract/security/recovery tests without a GPU or external storage."""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mineru_vietocr_engine import cli
from mineru_vietocr_engine.runtime import DocumentEngine
from mineru_vietocr_engine.server import create_app
from mineru_vietocr_engine.settings import Settings
from mineru_vietocr_engine.store import Conflict, Store

@pytest.fixture
def settings(tmp_path):
    return Settings(tmp_path / "bundle", tmp_path / "data", allowed_hosts=("testserver",), max_bytes=32)


@pytest.fixture
def client(settings):
    app = create_app(settings, supervise=False)
    app.state.store.heartbeat("test", "ready", {"worker_pid": 123})
    with TestClient(app) as instance:
        yield instance


def submit(client, content="Tiếng Việt".encode(), key="document-1", **params):
    return client.post("/v1/ocr/jobs", params={"filename": "test.txt", **params}, content=content,
                       headers={"Idempotency-Key": key, "Content-Type": "application/octet-stream"})


def test_no_auth_origin_host(settings):
    app = create_app(settings, supervise=False)
    with TestClient(app) as c:
        assert c.get("/health/live").status_code == 200
        assert c.get("/health/ready").status_code == 503
        assert c.get("/v1/models").status_code == 200
        assert c.get("/v1/models", headers={"Host": "evil.example"}).status_code == 400
        assert c.get("/auth/session").status_code == 404
        app.state.store.heartbeat("test", "ready", {})
        assert c.post("/v1/ocr/jobs?filename=x.txt", content=b"x", headers={"Idempotency-Key": "one", "Origin": "https://evil.example"}).status_code == 403
        assert c.post("/v1/ocr/jobs?filename=x.txt", content=b"x", headers={"Idempotency-Key": "one", "Origin": "http://testserver"}).status_code == 202
        assert "sandbox allow-scripts" in c.get("/docx-viewer.html").headers["content-security-policy"]


def test_proxy_origin(settings):
    app = create_app(replace(settings, public_origin="https://ocr.example"), supervise=False)
    app.state.store.heartbeat("test", "ready", {})
    with TestClient(app) as c:
        headers = {"Origin": "https://ocr.example", "Idempotency-Key": "one"}
        assert c.post("/v1/ocr/jobs?filename=x.txt", content=b"x", headers=headers).status_code == 202
        headers["Origin"] = "https://other.example"
        assert c.post("/v1/ocr/jobs?filename=x.txt", content=b"x", headers=headers).status_code == 403


def test_upload_idempotency_and_cancel(client, settings):
    first = submit(client)
    assert first.status_code == 202
    job = first.json()
    assert job["status"] == "queued" and "idempotency_key" not in job and "worker_id" not in job
    repeated = submit(client)
    assert repeated.status_code == 200 and repeated.json()["job_id"] == job["job_id"]
    assert submit(client, b"changed").status_code == 409
    assert submit(client, parse_method="ocr").status_code == 409
    assert len(list((settings.data / "jobs").iterdir())) == 1
    assert client.get(job["result_url"]).status_code == 409
    assert client.post(job["status_url"] + "/cancel").json()["status"] == "canceled"
    assert client.post(job["status_url"] + "/cancel").status_code == 200
    assert client.get("/api/jobs").json()[0]["id"] == job["job_id"]
    assert Store(settings.data).get(job["job_id"])["status"] == "canceled"


def test_validation_and_capacity(client, settings):
    assert submit(client, b"").status_code == 400
    assert submit(client, b"x" * 33).status_code == 413
    assert submit(client, filename="../test.txt").status_code == 400
    assert submit(client, filename="x.doc").status_code == 415
    assert submit(client, parse_method="bad").status_code == 400
    assert client.post("/v1/ocr/jobs?filename=x.txt", content=b"x").status_code == 400
    assert not list((settings.data / "jobs").iterdir())
    for n in range(settings.max_pending):
        assert submit(client, key=f"key-{n}").status_code == 202
    assert submit(client, key="full").status_code == 429
    assert submit(client, key="key-0").status_code == 200
    Store(settings.data).heartbeat("test", "unavailable", {})
    assert submit(client, key="not-ready").status_code == 503


def test_server_files_disabled_by_default(client):
    assert client.get("/api/server-files").json() == {"enabled": False, "roots": [], "path": None, "parent": None,
                                                      "entries": [], "truncated": False}
    assert client.get("/api/server-files", params={"path": "/"}).status_code == 403
    response = client.post("/api/jobs/from-server", params={"path": "/etc/hostname"}, headers={"Idempotency-Key": "k"})
    assert response.status_code == 403


def test_server_files_browse_and_submit(settings, tmp_path):
    root = tmp_path / "shared"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "a.txt").write_bytes("Tiếng Việt".encode())
    (root / "notes.md").write_text("x")
    (root / ".hidden.txt").write_text("x")
    (root / "big.txt").write_bytes(b"x" * 33)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "escape.txt").symlink_to(outside)
    (root / "escape-dir").symlink_to(tmp_path)
    app = create_app(replace(settings, server_file_roots=(root,)), supervise=False)
    app.state.store.heartbeat("test", "ready", {})
    with TestClient(app) as c:
        top = c.get("/api/server-files").json()
        assert top["enabled"] and top["entries"] == [{"name": str(root), "path": str(root), "type": "dir"}]
        listing = c.get("/api/server-files", params={"path": str(root)}).json()
        names = [(e["name"], e["type"]) for e in listing["entries"]]
        assert names[0] == ("sub", "dir") and ("big.txt", "file") in names and "escape" not in str(names)
        assert ".hidden.txt" not in str(names) and "notes.md" not in str(names) and listing["parent"] is None
        assert c.get("/api/server-files", params={"path": str(root / "sub")}).json()["parent"] == str(root)
        for bad in (str(tmp_path), str(root / ".."), str(root / "escape-dir"), "relative/path"):
            assert c.get("/api/server-files", params={"path": bad}).status_code in {400, 403}, bad

        def post(path, key="srv-1", **params):
            return c.post("/api/jobs/from-server", params={"path": path, **params}, headers={"Idempotency-Key": key})
        assert post(str(root / "escape.txt")).status_code == 403
        assert post(str(root / "missing.txt")).status_code == 404
        assert post(str(root / "sub")).status_code == 400
        assert post(str(root / "big.txt")).status_code == 413
        assert post(str(root / "notes.md")).status_code == 415
        assert post(str(root / "sub" / "a.txt"), key="").status_code == 400
        assert c.post("/api/jobs/from-server", params={"path": str(root / "sub" / "a.txt")},
                      headers={"Idempotency-Key": "o", "Origin": "https://evil.example"}).status_code == 403
        assert not list((settings.data / "jobs").iterdir())
        created = post(str(root / "sub" / "a.txt"), parse_method="ocr")
        assert created.status_code == 202
        job = created.json()
        assert job["filename"] == "a.txt" and job["size"] == len("Tiếng Việt".encode()) and job["parse_method"] == "ocr"
        stored = settings.data / "jobs" / job["job_id"] / "source.txt"
        assert stored.read_bytes() == "Tiếng Việt".encode()
        assert post(str(root / "sub" / "a.txt"), parse_method="ocr").json()["job_id"] == job["job_id"]
        # Tên hiển thị (mini_backend lưu file theo document_id); đuôi phải giữ nguyên; route /v1 công khai.
        assert post(str(root / "sub" / "a.txt"), key="srv-2", filename="Quy chế.pdf").status_code == 400
        named = c.post("/v1/ocr/jobs/from-server", params={"path": str(root / "sub" / "a.txt"), "filename": "Ghi chú.txt"},
                       headers={"Idempotency-Key": "srv-3"})
        assert named.status_code == 202 and named.json()["filename"] == "Ghi chú.txt"


def test_claim_cancel_recovery_atomic(client, settings):
    job = submit(client).json()
    store = Store(settings.data)
    with ThreadPoolExecutor(max_workers=4) as pool:
        claimed = list(pool.map(store.claim, ("a", "b", "c", "d")))
    owner = next(j for j in claimed if j)
    assert sum(j is not None for j in claimed) == 1
    assert client.post(job["status_url"] + "/cancel").status_code == 409
    with pytest.raises(Conflict):
        store.finish(job["id"], "wrong", status="completed")
    assert store.recover(expired_only=True) == []
    store.recover()  # caller confirmed worker death
    assert store.get(job["id"])["status"] == "queued"
    claimed = store.claim("new")
    assert claimed["attempt"] == 2
    store.recover()
    assert store.get(job["id"])["status"] == "failed"
    assert store.get(job["id"])["error_code"] == "WORKER_LOST"


def test_artifact_result_and_path_boundary(client, settings):
    job = submit(client).json()
    store = Store(settings.data)
    store.claim("test")
    result = settings.data / "jobs" / job["id"] / "attempt-1/result"
    result.mkdir(parents=True)
    (result / "document.md").write_text("Tiếng Việt", encoding="utf-8")
    (result / "content_list.json").write_text('[]')
    manifest = dict(processor="text_passthrough", artifacts={name: dict(sha256=cli.sha256_file(result / name), size=(result / name).stat().st_size)
                                                           for name in ("document.md", "content_list.json")})
    (result / "manifest.json").write_text(json.dumps(manifest))
    store.storing(job["id"], "test")
    assert client.get(job["result_url"]).status_code == 409
    store.finish(job["id"], "test", status="completed", manifest=manifest, result_path=result.relative_to(settings.data).as_posix())
    response = client.get(job["result_url"]).json()
    assert response["markdown"] == "Tiếng Việt" and response["schema_version"] == 1
    assert response["manifest_sha256"] == cli.sha256_file(result / "manifest.json")
    for artifact in response["artifacts"]:
        data = client.get(artifact["url"]).content
        assert hashlib.sha256(data).hexdigest() == artifact["sha256"]
    assert "markdown" not in client.get(job["result_url"] + "?include_content=false").json()
    assert client.get(job["status_url"] + "/artifacts/engine.log").status_code == 404
    assert client.get(job["status_url"] + "/artifacts/%2e%2e%2fsource.txt").status_code == 404
    (result / "document.md").unlink()
    (result / "document.md").symlink_to(result / "content_list.json")
    assert client.get(job["status_url"] + "/artifacts/document.md").status_code == 404
    assert client.get("/v1/ocr/jobs/not-an-id").status_code == 404


def test_openapi_and_metrics(client):
    schema = client.get("/openapi.json").json()
    post = schema["paths"]["/v1/ocr/jobs"]["post"]
    assert "security" not in post and "securitySchemes" not in schema.get("components", {})
    assert any(p["name"] == "Idempotency-Key" and p["required"] for p in post["parameters"])
    assert "application/octet-stream" in post["requestBody"]["content"]
    assert "ocr_engine_ready 1" in client.get("/metrics").text
    assert client.get("/").status_code == 200


def test_runtime_txt_checksum_and_nfc(settings):
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.settings = settings
    engine.details = lambda: {"model_instance_id": "unchanged"}
    settings.data.mkdir()
    source = settings.data / "source.txt"
    source.write_bytes("Vie\u0323\u0302t Nam\r\n".encode())
    stored = []
    destination = settings.data / "result"
    manifest = engine.process(source, destination, storing=lambda: stored.append(True))
    assert stored == [True]
    assert (destination / "document.md").read_text() == "Việt Nam\n"
    assert manifest["processor"] == "text_passthrough" and manifest["parse_method"] is None
    assert manifest["artifacts"]["document.md"]["sha256"] == cli.sha256_file(destination / "document.md")
    assert json.loads((destination / "manifest.json").read_text()) == manifest
    with pytest.raises(FileExistsError):
        engine.process(source, destination)


def test_settings_validation(settings):
    with pytest.raises(ValueError):
        replace(settings, max_pending=0)
    with pytest.raises(ValueError):
        replace(settings, public_origin="https://ocr.example/path")
    with pytest.raises(ValueError):
        replace(settings, device="cpu")
    with pytest.raises(ValueError):
        replace(settings, server_file_roots=(settings.data / "missing",))
    with pytest.raises(ValueError):
        replace(settings, server_file_roots=(Path("relative"),))
    with pytest.raises(ValueError):
        replace(settings, auto_rotate_min_conf=0)
    with pytest.raises(ValueError):
        replace(settings, auto_rotate_min_margin=1.5)


def test_pipeline_is_called_once_per_document(settings, monkeypatch):
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.settings = settings
    engine.details = lambda: {"model_instance_id": "same"}
    engine.read_fn = lambda path, **_: path.read_bytes()
    settings.data.mkdir()
    source = settings.data / "file.pdf"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(cli, "_validate_input", lambda *args: ".pdf")
    calls = []
    def parse(**options):
        calls.append(options)
        from pathlib import Path
        raw = Path(options["output_dir"]) / "document/ocr"
        raw.mkdir(parents=True)
        (raw / "document.md").write_text("Tiếng Việt", encoding="utf-8")
        (raw / "document_content_list.json").write_text("[]")
    engine.do_parse = parse
    engine.orienter = None
    manifest = engine.process(source, settings.data / "result", parse_method="ocr")
    assert len(calls) == 1
    options = calls[0]
    assert options["backend"] == "pipeline" and options["p_lang_list"] == ["vi"]
    assert options["pdf_bytes_list"] == [b"fixture"] and options["parse_method"] == "ocr"
    assert options["table_enable"] is True and options["formula_enable"] is True
    assert options["f_draw_layout_bbox"] is False and options["f_dump_orig_pdf"] is False
    assert manifest["processor"] == "mineru_pipeline"


def test_failed_warmup_blocks_readiness(settings):
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.settings = settings
    settings.data.mkdir()
    expected = settings.bundle / "examples/expected/mineru_vi_test.md"
    expected.parent.mkdir(parents=True)
    expected.write_text("một\nhai\nba\nbốn\nnăm\n", encoding="utf-8")
    def wrong(source, destination, **kwargs):
        destination.mkdir()
        (destination / "document.md").write_text("sai")
    engine.process = wrong
    with pytest.raises(RuntimeError, match="5/5"):
        engine.warmup()


def test_api_import_does_not_load_torch():
    subprocess.run([sys.executable, "-c", "import sys; import mineru_vietocr_engine.server; assert 'torch' not in sys.modules"], check=True)


# ---------------- auto-rotate (docs/design/AUTO_ROTATE.md section 5.2) ----------------
import io

from PIL import Image
from pypdf import PdfReader

from mineru_vietocr_engine import orientation
from mineru_vietocr_engine.settings import parse_switch


def image_to_pdf(path, **_):
    """Stand-in for MinerU read_fn: images become a one-page PDF, PDFs pass through."""
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() == ".pdf":
        return data
    buffer = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buffer, format="PDF", resolution=200)
    return buffer.getvalue()


class StubOrienter:
    min_conf, min_margin, sha256 = 0.6, 0.3, orientation.MODEL_SHA256

    def __init__(self, decision=None, error=None):
        self.decision, self.error, self.calls = decision, error, 0

    def decide_image(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        return self.decision


def stub_engine(settings, monkeypatch, orienter, suffix=".png"):
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.settings = settings
    engine.details = lambda: {"model_instance_id": "same"}
    engine.read_fn = image_to_pdf
    engine.orienter = orienter
    calls = []

    def parse(**options):
        calls.append(options)
        raw = Path(options["output_dir"]) / "document/ocr"
        raw.mkdir(parents=True)
        (raw / "document.md").write_text("Tiếng Việt", encoding="utf-8")
        (raw / "document_content_list.json").write_text("[]")
    engine.do_parse = parse
    settings.data.mkdir(exist_ok=True)
    source = settings.data / f"page{suffix}"
    if suffix == ".pdf":
        source.write_bytes(image_to_pdf(write_png(settings.data / "page.png")))
    else:
        write_png(source)
    monkeypatch.setattr(cli, "_validate_input", lambda *args: suffix)
    return engine, source, calls


def write_png(path):
    Image.new("RGB", (300, 200), "white").save(path)
    return path


def page_rotations(pdf_bytes):
    return [page.rotation for page in PdfReader(io.BytesIO(pdf_bytes)).pages]


def test_upside_down_image_is_rotated_before_parse(settings, monkeypatch):
    turned = orientation.Decision(180, 0.91, (0.02, 0.03, 0.91, 0.04))
    engine, source, calls = stub_engine(settings, monkeypatch, StubOrienter(turned))
    manifest = engine.process(source, settings.data / "result")
    assert page_rotations(calls[0]["pdf_bytes_list"][0]) == [180]
    report = manifest["orientation"]
    assert report["enabled"] is True and report["skipped_reason"] is None and report["checked_pages"] == 1
    assert report["model_sha256"] == orientation.MODEL_SHA256 and report["strategy"] == "tiles8+center"
    assert report["pages"] == [{"page": 1, "rotated": 180, "confidence": 0.91,
                                "probs": {"0": 0.02, "90": 0.03, "180": 0.91, "270": 0.04}, "warning": None}]


def test_text_layer_pdf_in_auto_mode_skips_orienter(settings, monkeypatch):
    import mineru.utils.pdf_classify as pdf_classify
    monkeypatch.setattr(pdf_classify, "classify", lambda pdf_bytes: "txt")
    stub = StubOrienter(orientation.Decision(180, 0.9, (0.03, 0.03, 0.9, 0.04)))
    engine, source, calls = stub_engine(settings, monkeypatch, stub, suffix=".pdf")
    manifest = engine.process(source, settings.data / "result", parse_method="auto")
    assert stub.calls == 0 and manifest["orientation"]["skipped_reason"] == "text_layer"
    assert calls[0]["pdf_bytes_list"][0] == source.read_bytes()
    # Scanned PDF in auto mode is checked.
    monkeypatch.setattr(pdf_classify, "classify", lambda pdf_bytes: "ocr")
    manifest = engine.process(source, settings.data / "result-2", parse_method="auto")
    assert stub.calls == 1 and manifest["orientation"]["pages"][0]["rotated"] == 180


def test_disabled_passes_read_fn_bytes_unchanged(settings, monkeypatch):
    turned = orientation.Decision(180, 0.91, (0.02, 0.03, 0.91, 0.04))
    stub = StubOrienter(turned)
    engine, source, calls = stub_engine(settings, monkeypatch, stub)
    manifest = engine.process(source, settings.data / "result", auto_rotate=False)
    assert stub.calls == 0 and calls[0]["pdf_bytes_list"][0] == image_to_pdf(source)
    assert manifest["orientation"]["enabled"] is False and manifest["orientation"]["skipped_reason"] == "disabled"
    # Server-wide off, job default follows it; a job may still opt in.
    engine.settings = replace(settings, auto_rotate=False)
    assert engine.process(source, settings.data / "result-2")["orientation"]["skipped_reason"] == "disabled"
    assert engine.process(source, settings.data / "result-3", auto_rotate=True)["orientation"]["pages"][0]["rotated"] == 180


def test_orienter_failure_never_fails_the_job(settings, monkeypatch):
    engine, source, calls = stub_engine(settings, monkeypatch, StubOrienter(error=RuntimeError("onnxruntime exploded")))
    manifest = engine.process(source, settings.data / "result")
    assert manifest["orientation"]["skipped_reason"].startswith("error")
    assert calls[0]["pdf_bytes_list"][0] == image_to_pdf(source)
    assert (settings.data / "result/document.md").read_text(encoding="utf-8") == "Tiếng Việt"


def test_txt_and_office_report_skip_reason(settings):
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.settings = settings
    engine.details = lambda: {}
    engine.orienter = None
    settings.data.mkdir()
    source = settings.data / "a.txt"
    source.write_text("Việt", encoding="utf-8")
    assert engine.process(source, settings.data / "r")["orientation"]["skipped_reason"] == "text_passthrough"
    assert orientation.skip_reason(".pptx", "auto", None, enabled=True) == "office"


def test_auto_rotate_idempotency_and_public_field(client):
    first = submit(client, auto_rotate="false")
    assert first.status_code == 202 and first.json()["auto_rotate"] is False
    assert submit(client, auto_rotate="false").status_code == 200
    assert submit(client, auto_rotate="true").status_code == 409
    assert submit(client).status_code == 409  # omitted = server default, a different request
    plain = submit(client, key="document-2")
    assert plain.status_code == 202 and plain.json()["auto_rotate"] is None
    assert submit(client, key="document-2").status_code == 200


def test_store_migrates_v1_database(settings):
    import sqlite3
    settings.data.mkdir()
    db = sqlite3.connect(settings.data / "engine.sqlite3")
    db.executescript("""
        CREATE TABLE jobs (id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL,
            document_id TEXT NOT NULL, filename TEXT NOT NULL, suffix TEXT NOT NULL, size INTEGER NOT NULL,
            input_sha256 TEXT NOT NULL, parse_method TEXT NOT NULL, inspection INTEGER NOT NULL,
            status TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, worker_id TEXT, lease_until REAL,
            result_path TEXT, manifest TEXT, error TEXT, error_code TEXT, created_at REAL NOT NULL,
            updated_at REAL NOT NULL, started_at REAL, finished_at REAL);
        INSERT INTO jobs (id, idempotency_key, fingerprint, document_id, filename, suffix, size, input_sha256,
            parse_method, inspection, status, created_at, updated_at)
            VALUES ('a', 'k', 'f', 'd', 'x.pdf', '.pdf', 1, 'h', 'auto', 0, 'completed', 1, 1);
        PRAGMA user_version=1;""")
    db.close()
    store = Store(settings.data)
    assert store.get("a")["auto_rotate"] is None and store.get("a")["dewarp"] is None
    Store(settings.data)  # idempotent
    with store.connect() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 4


def test_parse_switch_and_env(monkeypatch, tmp_path):
    assert parse_switch("ON") is True and parse_switch("off") is False
    with pytest.raises(ValueError):
        parse_switch("maybe")
    monkeypatch.setenv("OCR_ENGINE_AUTO_ROTATE", "off")
    monkeypatch.setenv("OCR_ENGINE_AUTO_ROTATE_MIN_CONF", "0.7")
    value = Settings.from_env()
    assert value.auto_rotate is False and value.auto_rotate_min_conf == 0.7


BUNDLE = Path(__file__).resolve().parents[1]


@pytest.mark.model
def test_warmup_orientation_check_with_real_model(settings):
    path = orientation.model_path(BUNDLE)
    if not path.is_file():
        pytest.skip("orientation model not installed")
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.orienter = orientation.PageOrienter(path)
    engine.check_orientation(Path(__file__).resolve().parents[1] / "examples/mineru_vi_test.png")

    class Wrong(StubOrienter):
        min_conf, min_margin = 0.6, 0.3
    engine.orienter = Wrong(orientation.Decision(0, 0.9, (0.9, 0.03, 0.03, 0.04)))
    with pytest.raises(RuntimeError, match="Orientation startup"):
        engine.check_orientation(Path(__file__).resolve().parents[1] / "examples/mineru_vi_test.png")


def test_source_preview_follows_engine_rotation(settings):
    from PIL import Image
    app = create_app(replace(settings, max_bytes=1024 * 1024), supervise=False)
    app.state.store.heartbeat("test", "ready", {})
    with TestClient(app) as c:
        buffer = io.BytesIO()
        image = Image.new("RGB", (400, 200), "white")
        image.putpixel((0, 0), (255, 0, 0))
        image.save(buffer, format="PNG")
        job = c.post("/v1/ocr/jobs", params={"filename": "photo.png"}, content=buffer.getvalue(),
                     headers={"Idempotency-Key": "rot", "Content-Type": "application/octet-stream"}).json()
        before = c.get(f"/api/jobs/{job['id']}/preview").json()  # still queued: as uploaded
        assert before["sizes"] == [[400, 200]] and before["rotations"] == {}
        upright = c.get(f"/api/jobs/{job['id']}/pages/1")
        with Image.open(io.BytesIO(upright.content)) as png:
            assert png.getpixel((0, 0))[:3] == (255, 0, 0)
        store = app.state.store
        store.claim("test")
        result = settings.data / "jobs" / job["id"] / "attempt-1/result"
        result.mkdir(parents=True)
        report = orientation.base_report(enabled=True)
        report["pages"] = [{"page": 1, "rotated": 90, "confidence": 0.9, "probs": {}, "warning": None}]
        store.finish(job["id"], "test", status="completed", manifest={"artifacts": {}, "orientation": report},
                     result_path=result.relative_to(settings.data).as_posix())
        after = c.get(f"/api/jobs/{job['id']}/preview").json()
        assert after["sizes"] == [[200, 400]] and after["rotations"] == {"1": 90}
        turned = c.get(f"/api/jobs/{job['id']}/pages/1")
        with Image.open(io.BytesIO(turned.content)) as png:
            assert png.size == (200, 400) and png.getpixel((0, 399))[:3] == (255, 0, 0)
        cache = settings.data / "jobs" / job["id"] / "preview"
        assert (cache / "source-1.png").is_file() and (cache / "source-1-r90.png").is_file()


# ---------------- dewarp (docs/design/DEWARP.md section 6.2) ----------------
import numpy as np


class StubDewarper:
    """Dewarper.run stand-in: records the BGR page it gets; 'flattens' by cropping 10 px when told to."""

    def __init__(self, flatten=False, error=None):
        self.flatten, self.error, self.seen = flatten, error, []

    def run(self, img, mode, safety_margin=None):
        if safety_margin is not None:  # refinement pass [7]: the stub page is flat after one pass
            return None, dict(reason="not_curved", d=0.01, c=5.0)
        self.seen.append(img.shape)  # first passes only
        if self.error:
            raise self.error
        if not self.flatten:
            return None, dict(reason="flat", d=0.0)
        out = np.ascontiguousarray(img[10:-10, 10:-10])
        return out, dict(reason="dewarped", d=0.3, c=25.0, d_after=0.01, margin=4, out_size=[out.shape[1], out.shape[0]])


def dewarp_engine(settings, monkeypatch, dewarper, decision=None, suffix=".png"):
    upright = orientation.Decision(0, 0.9, (0.9, 0.03, 0.03, 0.04))
    engine, source, calls = stub_engine(settings, monkeypatch, StubOrienter(decision or upright), suffix)
    engine.dewarper = dewarper
    return engine, source, calls


def jpeg_in(pdf_bytes):
    start = pdf_bytes.index(b"\xff\xd8\xff")
    return pdf_bytes[start:pdf_bytes.index(b"\xff\xd9", start) + 2]


def test_curved_image_is_flattened_and_parsed_from_the_corrected_copy(settings, monkeypatch):
    stub = StubDewarper(flatten=True)
    engine, source, calls = dewarp_engine(settings, monkeypatch, stub)
    manifest = engine.process(source, settings.data / "result")
    parsed = calls[0]["pdf_bytes_list"][0]
    assert parsed != image_to_pdf(source) and stub.seen == [(200, 300, 3)]
    copy = (settings.data / "result/corrected.jpg").read_bytes()
    assert jpeg_in(parsed) == copy  # MinerU parses exactly the kept copy
    with Image.open(io.BytesIO(copy)) as image:
        assert image.size == (280, 180)
    assert manifest["corrected"] == {"artifact": "corrected.jpg", "rotated_pages": [], "dewarped_pages": [1]}
    assert manifest["artifacts"]["corrected.jpg"]["size"] == len(copy)
    report = manifest["dewarp"]
    assert report["enabled"] is True and report["skipped_reason"] is None and report["thresholds"]["gain_tol"] == 0.15
    assert report["pages"][0]["reason"] == "dewarped" and report["pages"][0]["applied"] is True


def test_turned_and_curved_photo_is_rotated_before_dewarp(settings, monkeypatch):
    stub = StubDewarper(flatten=True)
    turned = orientation.Decision(90, 0.91, (0.02, 0.91, 0.03, 0.04))
    engine, source, calls = dewarp_engine(settings, monkeypatch, stub, turned)
    manifest = engine.process(source, settings.data / "result")
    assert stub.seen == [(300, 200, 3)]  # 300x200 landscape turned upright before flattening
    assert page_rotations(calls[0]["pdf_bytes_list"][0]) == [0]  # pixels already upright, no /Rotate left
    assert manifest["orientation"]["pages"][0]["rotated"] == 90
    assert manifest["corrected"] == {"artifact": "corrected.jpg", "rotated_pages": [1], "dewarped_pages": [1]}
    with Image.open(settings.data / "result/corrected.jpg") as image:
        assert image.size == (180, 280)


def test_flat_image_keeps_read_fn_bytes_and_no_copy(settings, monkeypatch):
    stub = StubDewarper()
    engine, source, calls = dewarp_engine(settings, monkeypatch, stub)
    manifest = engine.process(source, settings.data / "result")
    assert calls[0]["pdf_bytes_list"][0] == image_to_pdf(source) and stub.seen
    assert manifest["corrected"] is None and "corrected.jpg" not in manifest["artifacts"]
    assert manifest["dewarp"]["pages"][0]["reason"] == "flat"
    assert not (settings.data / "result/corrected.jpg").exists()


def test_turned_flat_photo_keeps_rotate_input_and_saves_upright_copy(settings, monkeypatch):
    turned = orientation.Decision(180, 0.91, (0.02, 0.03, 0.91, 0.04))
    engine, source, calls = dewarp_engine(settings, monkeypatch, StubDewarper(), turned)
    manifest = engine.process(source, settings.data / "result")
    assert page_rotations(calls[0]["pdf_bytes_list"][0]) == [180]  # unchanged from auto-rotate alone
    assert manifest["corrected"] == {"artifact": "corrected.jpg", "rotated_pages": [1], "dewarped_pages": []}
    with Image.open(settings.data / "result/corrected.jpg") as image:
        assert image.size == (300, 200)
    # Same with dewarp off: the copy is kept, the OCR input is what auto-rotate alone produced.
    manifest = engine.process(source, settings.data / "result-off", dewarp=False)
    assert manifest["dewarp"]["skipped_reason"] == "disabled" and manifest["corrected"]["dewarped_pages"] == []


def test_uncertain_orientation_skips_dewarp(settings, monkeypatch):
    stub = StubDewarper(flatten=True)
    unsure = orientation.Decision(0, 0.5, (0.5, 0.4, 0.05, 0.05), warning="uncertain")
    engine, source, calls = dewarp_engine(settings, monkeypatch, stub, unsure)
    manifest = engine.process(source, settings.data / "result")
    assert stub.seen == [] and manifest["dewarp"]["skipped_reason"] == "orientation_uncertain"
    assert calls[0]["pdf_bytes_list"][0] == image_to_pdf(source) and manifest["corrected"] is None
    # Auto-rotate off: the user vouches for the orientation, dewarp still runs.
    manifest = engine.process(source, settings.data / "result-2", auto_rotate=False)
    assert stub.seen == [(200, 300, 3)] and manifest["corrected"]["dewarped_pages"] == [1]


def test_dewarp_disabled_or_failing_leaves_input_unchanged(settings, monkeypatch):
    stub = StubDewarper(flatten=True)
    engine, source, calls = dewarp_engine(settings, monkeypatch, stub)
    manifest = engine.process(source, settings.data / "result", dewarp=False)
    assert stub.seen == [] and manifest["dewarp"]["enabled"] is False and manifest["dewarp"]["skipped_reason"] == "disabled"
    assert calls[0]["pdf_bytes_list"][0] == image_to_pdf(source)
    engine.settings = replace(settings, dewarp=False)
    assert engine.process(source, settings.data / "result-2")["dewarp"]["skipped_reason"] == "disabled"
    assert engine.process(source, settings.data / "result-3", dewarp=True)["corrected"]["dewarped_pages"] == [1]
    engine.settings = settings
    engine.dewarper = StubDewarper(error=RuntimeError("onnxruntime exploded"))
    manifest = engine.process(source, settings.data / "result-4")
    assert manifest["dewarp"]["skipped_reason"].startswith("error") and manifest["corrected"] is None
    assert calls[-1]["pdf_bytes_list"][0] == image_to_pdf(source)
    engine.dewarper = None
    assert engine.process(source, settings.data / "result-5")["dewarp"]["skipped_reason"].startswith("error")


def test_pdf_is_never_dewarped_and_turned_pdf_keeps_corrected_pdf(settings, monkeypatch):
    stub = StubDewarper(flatten=True)
    turned = orientation.Decision(180, 0.91, (0.02, 0.03, 0.91, 0.04))
    engine, source, calls = dewarp_engine(settings, monkeypatch, stub, turned, suffix=".pdf")
    manifest = engine.process(source, settings.data / "result", parse_method="ocr")
    assert stub.seen == [] and manifest["dewarp"]["skipped_reason"] == "not_image"
    parsed = calls[0]["pdf_bytes_list"][0]
    assert page_rotations(parsed) == [180] and (settings.data / "result/corrected.pdf").read_bytes() == parsed
    assert manifest["corrected"] == {"artifact": "corrected.pdf", "rotated_pages": [1], "dewarped_pages": []}


def test_dewarp_idempotency_public_field_and_env(client, monkeypatch):
    first = submit(client, dewarp="false")
    assert first.status_code == 202 and first.json()["dewarp"] is False
    assert submit(client, dewarp="false").status_code == 200
    assert submit(client, dewarp="true").status_code == 409
    assert submit(client).status_code == 409
    plain = submit(client, key="document-2")
    assert plain.status_code == 202 and plain.json()["dewarp"] is None
    monkeypatch.setenv("OCR_ENGINE_DEWARP", "off")
    monkeypatch.setenv("OCR_ENGINE_DEWARP_THREADS", "2")
    value = Settings.from_env()
    assert value.dewarp is False and value.dewarp_threads == 2
    monkeypatch.delenv("OCR_ENGINE_DEWARP")
    assert Settings.from_env().dewarp is True  # default on


def test_source_preview_shows_corrected_copy_once_finished(settings):
    app = create_app(replace(settings, max_bytes=1024 * 1024), supervise=False)
    app.state.store.heartbeat("test", "ready", {})
    with TestClient(app) as c:
        buffer = io.BytesIO()
        Image.new("RGB", (400, 200), "white").save(buffer, format="PNG")
        job = c.post("/v1/ocr/jobs", params={"filename": "photo.png"}, content=buffer.getvalue(),
                     headers={"Idempotency-Key": "flat", "Content-Type": "application/octet-stream"}).json()
        assert c.get(f"/api/jobs/{job['id']}/preview").json()["sizes"] == [[400, 200]]
        store = app.state.store
        store.claim("test")
        result = settings.data / "jobs" / job["id"] / "attempt-1/result"
        result.mkdir(parents=True)
        Image.new("RGB", (180, 380), (0, 0, 255)).save(result / "corrected.jpg", quality=95)
        report = orientation.base_report(enabled=True)
        report["pages"] = [{"page": 1, "rotated": 90, "confidence": 0.9, "probs": {}, "warning": None}]
        corrected = {"artifact": "corrected.jpg", "rotated_pages": [1], "dewarped_pages": [1]}
        store.finish(job["id"], "test", status="completed", result_path=result.relative_to(settings.data).as_posix(),
                     manifest={"artifacts": {"corrected.jpg": {}}, "orientation": report, "corrected": corrected})
        info = c.get(f"/api/jobs/{job['id']}/preview").json()
        assert info["sizes"] == [[180, 380]] and info["rotations"] == {}
        assert info["corrected"] == {"rotated_pages": [1], "dewarped_pages": [1]}
        page = c.get(f"/api/jobs/{job['id']}/pages/1")
        with Image.open(io.BytesIO(page.content)) as png:
            assert png.size == (180, 380) and png.getpixel((5, 5))[2] > 200  # the copy, not a re-turned upload
        assert c.get(f"/v1/ocr/jobs/{job['id']}/artifacts/corrected.jpg").status_code == 200


@pytest.mark.model
def test_warmup_dewarp_check_with_real_models(settings):
    from mineru_vietocr_engine import dewarp
    if not (dewarp.model_dir(BUNDLE) / dewarp.GRID_MODEL_NAME).is_file():
        pytest.skip("dewarp models not installed")
    fixture = Path(__file__).resolve().parents[1] / "examples/mineru_vi_test.png"
    engine = DocumentEngine.__new__(DocumentEngine)
    engine.dewarper = dewarp.load(BUNDLE)
    engine.check_dewarp(fixture)
    engine.dewarper = StubDewarper(flatten=True)  # would flatten the flat fixture: must block readiness
    with pytest.raises(RuntimeError, match="Dewarp startup"):
        engine.check_dewarp(fixture)
