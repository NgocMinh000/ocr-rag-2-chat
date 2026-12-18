"""Khung các service mới (mini_backend, qa, chat): health, request id, cấu hình; không cần GPU hay mạng."""
import subprocess
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from chat_service.app import create_app as create_chat
from chat_service.settings import Settings as ChatSettings
from mini_backend.app import create_app as create_backend
from mini_backend.settings import Settings as BackendSettings
from qa_service.app import create_app as create_qa
from qa_service.settings import Settings as QASettings
from service_common import forward_headers


def fake_http(up: set[str], seen: list | None = None) -> httpx.AsyncClient:
    """Client giả: host:port trong `up` trả 200, còn lại lỗi kết nối. Ghi lại request vào `seen`."""
    def handler(request: httpx.Request):
        if seen is not None:
            seen.append(request)
        if f"{request.url.host}:{request.url.port}" in up:
            return httpx.Response(200, json={"ok": True})
        raise httpx.ConnectError("down", request=request)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
def backend_settings(tmp_path):
    return BackendSettings(data=tmp_path / "backend", files=tmp_path / "files")


def test_backend_health(backend_settings):
    with TestClient(create_backend(backend_settings, http=fake_http({"127.0.0.1:8780"}))) as client:
        assert client.get("/health/live").json() == {"status": "live", "service": "backend"}
        ready = client.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["checks"]["storage"]["ok"]
    assert backend_settings.files.is_dir() and (backend_settings.files.stat().st_mode & 0o777) == 0o700
    with TestClient(create_backend(backend_settings, http=fake_http(set()))) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 503 and not ready.json()["checks"]["ocr"]["ok"]


def test_qa_ready_needs_qdrant_not_llm(tmp_path):
    class Stub:  # retriever đã nạp, kho rỗng
        def check_collection(self):
            return {"ok": True, "points": 0}

    settings = QASettings(bundle=tmp_path)
    with TestClient(create_qa(settings, http=fake_http({"127.0.0.1:6333"}), retriever=Stub())) as client:
        body = client.get("/health/ready").json()
        assert body["status"] == "ready" and body["checks"]["llm"]["ok"] is False
    with TestClient(create_qa(settings, http=fake_http({"127.0.0.1:8090"}), retriever=Stub())) as client:
        assert client.get("/health/ready").status_code == 503


def test_chat_ready_needs_backend_and_qa(tmp_path):
    settings = ChatSettings(data=tmp_path / "chat")
    with TestClient(create_chat(settings, http=fake_http({"127.0.0.1:8781", "127.0.0.1:8782"}))) as client:
        assert client.get("/health/ready").status_code == 200
    with TestClient(create_chat(settings, http=fake_http({"127.0.0.1:8781"}))) as client:
        body = client.get("/health/ready").json()
        assert body["status"] == "unavailable" and not body["checks"]["qa"]["ok"]


def test_request_id_is_kept_and_forwarded(tmp_path):
    seen = []
    app = create_chat(ChatSettings(data=tmp_path / "chat"), http=fake_http({"127.0.0.1:8781", "127.0.0.1:8782"}, seen))

    @app.get("/echo-forward")
    async def echo():
        return forward_headers()

    with TestClient(app) as client:
        response = client.get("/health/ready", headers={"X-Request-ID": "abc-123"})
        assert response.headers["X-Request-ID"] == "abc-123"
        assert {r.headers.get("X-Request-ID") for r in seen} == {"abc-123"}  # chuyển tiếp sang backend/qa
        assert client.get("/echo-forward", headers={"X-Request-ID": "r1"}).json() == {"X-Request-ID": "r1"}
        generated = client.get("/health/live", headers={"X-Request-ID": "bad id; x"}).headers["X-Request-ID"]
        assert generated != "bad id; x" and len(generated) == 16


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_ENGINE_BUNDLE", str(tmp_path))
    monkeypatch.setenv("QA_TOP_K", "40")
    with pytest.raises(ValueError, match="QA_TOP_K"):
        QASettings.from_env()
    monkeypatch.setenv("QA_TOP_K", "8")
    monkeypatch.setenv("QA_ANALYZE", "off")
    monkeypatch.setenv("QA_LLM_URL", "http://127.0.0.1:9999/v1/")
    settings = QASettings.from_env()
    assert (settings.top_k, settings.analyze, settings.llm_url) == (8, "off", "http://127.0.0.1:9999/v1")
    assert settings.embed_dir == tmp_path / "models/bge-m3"
    monkeypatch.setenv("QA_ANALYZE", "sometimes")
    with pytest.raises(ValueError, match="QA_ANALYZE"):
        QASettings.from_env()
    monkeypatch.setenv("BACKEND_OCR_URL", "127.0.0.1:8780")
    with pytest.raises(ValueError, match="BACKEND_OCR_URL"):
        BackendSettings.from_env()
    monkeypatch.delenv("BACKEND_OCR_URL")
    backend = BackendSettings.from_env()
    assert backend.files == tmp_path / "var/files" and backend.ocr_url == "http://127.0.0.1:8780"
    assert ChatSettings.from_env().data == tmp_path / "var/chat"


def test_backend_and_chat_do_not_load_torch():
    code = ("import sys; import mini_backend.app, mini_backend.serve, chat_service.app, chat_service.serve, qa_service.app; "
            "assert 'torch' not in sys.modules, 'torch'")
    subprocess.run([sys.executable, "-c", code], check=True)
