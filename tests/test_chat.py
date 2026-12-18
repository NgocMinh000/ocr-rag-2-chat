"""chat (bước 7) với qa và mini_backend giả: phiên, gửi câu hỏi (SSE chuyển tiếp đúng thứ tự), lưu tin nhắn, lịch
sử gửi sang qa, lỗi qa, proxy tài liệu."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from chat_service import qa_client
from chat_service.app import create_app
from chat_service.settings import Settings

SOURCE = {"id": "p1", "document_id": "d1", "filename": "quy-che.pdf", "text": "Sinh viên cần 120 tín chỉ.", "page": 2,
          "bbox": [100, 200, 900, 260], "page_width": 1000, "page_height": 1000, "rerank_score": 0.93}


def sse_body(*events):
    return "".join(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for name, data in events)


def answered(text="Cần 120 tín chỉ [1].", query=None):
    return [("stage", {"stage": "retrieving", "position": None}), ("sources", {"query": "q", "sources": [SOURCE]}),
            ("stage", {"stage": "generating", "position": None}), ("answer", {"text": text}),
            ("done", {"status": "answered", "answer": text, "query": query or "q", "citations": [{**SOURCE, "n": 1}],
                      "sources": [SOURCE], "timing_ms": {"total": 3100.0}})]


class Fakes:
    def __init__(self):
        self.qa_replies: list = []
        self.qa_requests: list[dict] = []
        self.backend_requests: list[httpx.Request] = []
        self.backend_up = True

    def __call__(self, request: httpx.Request):
        if request.url.port == 8782:
            if request.url.path.startswith("/health"):
                return httpx.Response(200, json={"status": "ready"})
            self.qa_requests.append(json.loads(request.content))
            assert request.headers["accept"] == "text/event-stream"
            reply = self.qa_replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, httpx.Response):
                return reply
            return httpx.Response(200, text=sse_body(*reply), headers={"content-type": "text/event-stream"})
        if request.url.port == 8781:
            if not self.backend_up:
                raise httpx.ConnectError("down", request=request)
            if request.url.path.startswith("/health"):
                return httpx.Response(200, json={"status": "ready"})
            body = request.read()
            self.backend_requests.append(request)
            if request.method == "POST":
                return httpx.Response(201, json={"document_id": "d9", "size": len(body)},
                                      headers={"location": "/api/documents/d9", "x-internal": "drop me"})
            if request.url.path.endswith("/pages/3"):
                return httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png", "cache-control": "private"})
            if request.method == "DELETE":
                return httpx.Response(409, json={"detail": "Tài liệu đang được xử lý"})
            return httpx.Response(200, json={"items": [], "total": 0, "query": str(request.url.query, "ascii")})
        raise httpx.ConnectError("unknown host", request=request)


@pytest.fixture
def fakes():
    return Fakes()


@pytest.fixture
def client(tmp_path, fakes):
    app = create_app(Settings(data=tmp_path / "chat"), http=httpx.AsyncClient(transport=httpx.MockTransport(fakes)))
    with TestClient(app) as c:
        yield c


def events(response):
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def new_conversation(client, client_id="trinh-duyet-1"):
    return client.post("/api/conversations", json={}, headers={"X-Client-ID": client_id}).json()


def test_ask_streams_and_saves(client, fakes):
    conv = new_conversation(client)
    assert conv["title"] == "Phiên mới"
    fakes.qa_replies.append(answered())
    response = client.post(f"/api/conversations/{conv['id']}/messages",
                           json={"content": "Cần bao nhiêu tín chỉ để tốt nghiệp?", "document_ids": ["d1"]})
    assert response.headers["content-type"].startswith("text/event-stream")
    got = events(response)
    assert [n for n, _ in got] == ["message", "stage", "sources", "stage", "answer", "done", "saved"]
    assert got[0][1]["role"] == "user" and got[-1][1]["role"] == "assistant" and got[-1][1]["status"] == "answered"
    assert fakes.qa_requests[0] == {"question": "Cần bao nhiêu tín chỉ để tốt nghiệp?", "history": [], "document_ids": ["d1"]}

    stored = client.get(f"/api/conversations/{conv['id']}").json()
    assert stored["title"] == "Cần bao nhiêu tín chỉ để tốt nghiệp?"
    user, assistant = stored["messages"]
    assert user["content"].startswith("Cần bao nhiêu") and user["document_ids"] == ["d1"]
    assert assistant["citations"][0]["n"] == 1 and assistant["sources"][0]["page"] == 2 and assistant["timing"]["total"] == 3100.0

    # câu nối tiếp mang lịch sử
    fakes.qa_replies.append(answered("Có [1].", query="Sinh viên học vượt có được không?"))
    client.post(f"/api/conversations/{conv['id']}/messages", json={"content": "Còn học vượt thì sao?"})
    assert fakes.qa_requests[1]["history"] == [{"role": "user", "content": "Cần bao nhiêu tín chỉ để tốt nghiệp?"},
                                               {"role": "assistant", "content": "Cần 120 tín chỉ [1]."}]
    listing = client.get("/api/conversations", headers={"X-Client-ID": "trinh-duyet-1"}).json()["items"]
    assert [c["id"] for c in listing] == [conv["id"]]
    assert client.get("/api/conversations", headers={"X-Client-ID": "khac"}).json()["items"] == []


def test_qa_errors_are_saved(client, fakes):
    conv = new_conversation(client)
    url = f"/api/conversations/{conv['id']}/messages"
    fakes.qa_replies.append([("stage", {"stage": "retrieving"}), ("sources", {"query": "q", "sources": [SOURCE]}),
                             ("error", {"code": "llm_timeout", "message": "LLM quá 120 s"})])
    got = events(client.post(url, json={"content": "Câu một"}))
    assert [n for n, _ in got][-2:] == ["error", "saved"]
    assert got[-1][1]["status"] == "error" and got[-1][1]["error"] == "llm_timeout" and got[-1][1]["sources"]

    fakes.qa_replies.append(httpx.ConnectError("qa down"))
    got = events(client.post(url, json={"content": "Câu hai"}))
    assert [n for n, _ in got] == ["message", "error", "saved"] and got[1][1]["code"] == "qa_unavailable"

    fakes.qa_replies.append(httpx.Response(503, json={"detail": "busy"}))
    got = events(client.post(url, json={"content": "Câu ba"}))
    assert got[1][1]["code"] == "qa_unavailable" and "503" in got[1][1]["message"]

    fakes.qa_replies.append([("stage", {"stage": "retrieving"})])  # qa đóng luồng không có kết quả
    assert events(client.post(url, json={"content": "Câu bốn"}))[-1][1]["status"] == "error"

    messages = client.get(f"/api/conversations/{conv['id']}").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 4
    # lượt lỗi không đi vào lịch sử gửi qa
    fakes.qa_replies.append(answered())
    client.post(url, json={"content": "Câu năm"})
    assert fakes.qa_requests[-1]["history"] == []


def test_conversation_validation_and_delete(client, fakes):
    assert client.post("/api/conversations/khong-co/messages", json={"content": "x"}).status_code == 404
    conv = new_conversation(client)
    url = f"/api/conversations/{conv['id']}"
    assert client.post(url + "/messages", json={"content": "   "}).status_code == 422
    assert client.post(url + "/messages", json={"content": "x" * 2001}).status_code == 422
    assert client.post(url + "/messages", json={"content": "x", "extra": 1}).status_code == 422
    assert client.delete(url).status_code == 204 and client.get(url).status_code == 404
    assert new_conversation(client, client_id="bad id!")["client_id"] == ""


def test_history_selection():
    msgs = [{"role": "user", "content": f"hỏi {i}"} if i % 2 == 0 else
            {"role": "assistant", "content": f"đáp {i}", "status": "answered" if i != 3 else "insufficient_evidence"}
            for i in range(10)]
    got = qa_client.history(msgs, turns=2)
    assert [m["content"] for m in got] == ["hỏi 6", "đáp 7", "hỏi 8", "đáp 9"]
    assert "hỏi 2" not in [m["content"] for m in qa_client.history(msgs, turns=10)]  # lượt bị từ chối bị bỏ
    assert qa_client.history(msgs, turns=0) == []
    long = [{"role": "user", "content": "a" * 1500}, {"role": "assistant", "content": "b" * 1500, "status": "answered"}] * 3
    assert len(qa_client.history(long, turns=6)) == 2  # cắt theo tổng độ dài


def test_documents_proxy(client, fakes):
    created = client.post("/api/documents", files={"file": ("Quy chế.pdf", b"%PDF-1.4 abc", "application/pdf")})
    assert created.status_code == 201 and created.headers["location"] == "/api/documents/d9"
    assert "x-internal" not in created.headers
    sent = fakes.backend_requests[-1]
    assert sent.url.path == "/api/documents" and sent.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b"%PDF-1.4 abc" in sent.content and "Quy ch".encode() in sent.content
    assert client.get("/api/documents", params={"status": "ready", "limit": 5}).json()["query"] == "status=ready&limit=5"
    page = client.get("/api/documents/d1/pages/3")
    assert page.content == b"\x89PNG" and page.headers["content-type"] == "image/png"
    busy = client.delete("/api/documents/d1")
    assert busy.status_code == 409 and busy.json()["detail"] == "Tài liệu đang được xử lý"
    fakes.backend_up = False
    assert client.get("/api/documents").status_code == 502


def test_ui_and_status(client, fakes):
    page = client.get("/")
    assert page.status_code == 200 and 'id="question"' in page.text
    assert client.get("/static/app.js").status_code == 200 and ".innerHTML" not in client.get("/static/app.js").text
    status = client.get("/api/status").json()
    assert status["qa"]["ok"] and status["backend"]["ok"]
    fakes.backend_up = False
    assert client.get("/api/status").json()["backend"]["ok"] is False
