"""qa phần trả lời: phân tích, prompt, trích dẫn, hàng đợi LLM, /v1/answer (JSON và SSE). LLM giả, không cần GPU."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from qa_service import analyze, citations, prompts
from qa_service.app import create_app
from qa_service.llm import Busy, LLMGate
from qa_service.retrieval import Retriever
from qa_service.settings import Settings
from service_contracts import AnswerStatus, ChatMessage, Source
from test_index import FakeEmbedder
from test_qa_retrieval import FakeReranker, store  # noqa: F401  (fixture)


def source(n, text="nội dung", **extra):
    return Source(id=f"p{n}", document_id="d", filename="a.pdf", text=text, page=n, **extra)


# ---------------------------------------------------------------- phần thuần

def test_chitchat_and_rewrite_parsing():
    assert analyze.chitchat_kind("Xin chào!") == "greeting"
    assert analyze.chitchat_kind("cảm ơn nhé") == "thanks"
    assert analyze.chitchat_kind("Chào bạn, điều kiện tốt nghiệp là gì?") is None
    assert analyze.parse_rewrite("Điều kiện tốt nghiệp của sinh viên là gì?\n", "còn cái đó?").query.startswith("Điều kiện")
    clarify = analyze.parse_rewrite("HỎI LẠI: Bạn muốn hỏi về tài liệu nào?", "cái đó?")
    assert clarify.clarify == "Bạn muốn hỏi về tài liệu nào?"
    assert analyze.parse_rewrite("", "câu gốc").query == "câu gốc"
    assert analyze.parse_rewrite("x" * 2000, "ngắn").query == "ngắn"  # LLM trả lời thay vì viết lại
    messages = analyze.rewrite_messages("còn nó?", [ChatMessage(role="user", content="Anthocyanin là gì?"),
                                                    ChatMessage(role="assistant", content="Là sắc tố [1].")])
    assert "Người dùng: Anthocyanin là gì?" in messages[1]["content"] and "Câu hỏi cuối: còn nó?" in messages[1]["content"]


def test_citation_check():
    sources = [source(1), source(2), source(3)]
    ok = citations.check("A [1][3]. B [2, 3]. C [7].", sources)
    assert ok.status is AnswerStatus.answered and ok.cited == [1, 3, 2] and ok.invalid == [7]
    assert [c.n for c in ok.citations] == [1, 2, 3] and ok.citations[0].page == 1
    assert citations.check("Theo [1-3] thì…", sources).cited == [1, 2, 3]
    assert citations.check("KHÔNG ĐỦ THÔNG TIN", sources).status is AnswerStatus.insufficient_evidence
    assert citations.check("Không đủ thông tin.", sources).status is AnswerStatus.insufficient_evidence
    assert citations.check("Trả lời không trích dẫn.", sources).status is AnswerStatus.insufficient_evidence
    assert citations.check("Chỉ số sai [9].", sources).status is AnswerStatus.insufficient_evidence
    assert citations.strip_invalid("A [1]. C [7]. D [2][8].", [7, 8]) == "A [1]. C. D [2]."


def test_prompt_budget_and_labels():
    sources = [source(0, "a " * 300, page_headers=["MEKONG QUÝ 2"], section_path=["I", "Tài sản"]),
               source(1, "b " * 300), source(2, "c " * 300)]
    count = prompts.TokenCounter(None)
    prompt = prompts.build("Tài sản?", sources, [], budget=450, count=count)
    assert len(prompt.sources) == 2 and prompt.context_tokens <= 450
    user = prompt.messages[-1]["content"]
    assert user.startswith("Nguồn:\n[1] a.pdf, trang 1, MEKONG QUÝ 2, mục Tài sản\n") and user.endswith("Câu hỏi: Tài sản?")
    huge = prompts.build("?", [source(0, "x " * 5000)], [], budget=100, count=count)
    assert len(huge.sources) == 1 and huge.context_tokens < 400  # nguồn đầu quá dài: cắt, không bỏ
    history = [ChatMessage(role="user", content=f"q{i}") for i in range(6)]
    assert [m["content"] for m in prompts.build("?", sources[:1], history, budget=900, count=count).messages[1:-1]] == ["q2", "q3", "q4", "q5"]


def test_gate_positions_busy_and_cancel():
    async def scenario():
        gate = LLMGate(max_waiting=1)
        assert gate.reserve() == 0
        async with gate.hold():
            assert gate.reserve() == 1          # một người đang chạy
            with pytest.raises(Busy):
                gate.reserve()                  # đã có 1 người chờ
            gate.cancel_reservation()
            assert gate.reserve() == 1
            waiter = asyncio.create_task(gate.hold().__aenter__())
            await asyncio.sleep(0)
        await waiter                            # người chờ vào được khi người trước xong
        assert gate.waiting == 0
        gate._lock.release()
    asyncio.run(scenario())


# ---------------------------------------------------------------- /v1/answer

class FakeLLM:
    """Trả lần lượt các câu trong `replies` (str, hoặc Exception để mô phỏng lỗi); ghi lại request."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, request: httpx.Request):
        if request.url.port == 6333:
            return httpx.Response(200)
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 10}})


def client_for(tmp_path, store, llm, **settings):  # noqa: F811
    retriever = Retriever(embedder=FakeEmbedder(), store=store, reranker=FakeReranker())
    app = create_app(Settings(bundle=tmp_path, **settings), http=httpx.AsyncClient(transport=httpx.MockTransport(llm)),
                     retriever=retriever)
    return TestClient(app)


def test_answer_json(tmp_path, store):  # noqa: F811
    llm = FakeLLM("Hà Nội là thủ đô của Việt Nam [1]. Xem thêm [9].")
    with client_for(tmp_path, store, llm) as c:
        body = c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?", "options": {"debug": True}}).json()
    assert body["status"] == "answered" and body["answer"] == "Hà Nội là thủ đô của Việt Nam [1]. Xem thêm."
    assert [x["n"] for x in body["citations"]] == [1] and "Hà Nội" in body["citations"][0]["text"]
    assert body["debug"]["invalid_citations"] == [9] and body["llm_usage"] == {"prompt_tokens": 100, "completion_tokens": 10}
    assert {"retrieve", "rerank", "queue", "llm", "total"} <= body["timing_ms"].keys()
    sent = llm.requests[0]
    assert sent["enable_thinking"] is False and sent["max_tokens"] == 512 and sent["model"] == "qwen3.5-4b"
    assert ".pdf, trang 1\nMục 1" in sent["messages"][-1]["content"]


@pytest.mark.parametrize("reply", ["KHÔNG ĐỦ THÔNG TIN", "Hà Nội là thủ đô."])
def test_answer_rejected_after_llm(tmp_path, store, reply):  # noqa: F811
    with client_for(tmp_path, store, FakeLLM(reply)) as c:
        body = c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"}).json()
    assert body["status"] == "insufficient_evidence" and body["citations"] == [] and body["sources"]
    assert body["answer"].startswith("Mình không tìm thấy thông tin")


def test_answer_rejected_before_llm_and_chitchat(tmp_path, store):  # noqa: F811
    llm = FakeLLM()
    with client_for(tmp_path, store, llm, evidence_threshold=0.9) as c:
        low = c.post("/v1/answer", json={"question": "giá vàng SJC hôm nay"}).json()
        hello = c.post("/v1/answer", json={"question": "Xin chào"}).json()
    assert low["status"] == "insufficient_evidence" and "llm" not in low["timing_ms"]
    assert hello["status"] == "chitchat" and hello["sources"] == []
    assert llm.requests == []  # không lời gọi LLM nào


def test_answer_with_history_rewrites_and_clarifies(tmp_path, store):  # noqa: F811
    history = [{"role": "user", "content": "Bài báo đo hoạt tính chống oxy hóa bằng gì?"},
               {"role": "assistant", "content": "Bằng phương pháp DPPH [1]."}]
    llm = FakeLLM("Phương pháp DPPH đo hoạt tính chống oxy hóa như thế nào?", "Dùng DPPH để đo [1].")
    with client_for(tmp_path, store, llm) as c:
        body = c.post("/v1/answer", json={"question": "Nó đo thế nào?", "history": history}).json()
        assert body["status"] == "answered" and body["query"].startswith("Phương pháp DPPH")
        assert llm.requests[0]["max_tokens"] == 80 and "Câu hỏi cuối: Nó đo thế nào?" in llm.requests[0]["messages"][1]["content"]
        assert "(Câu hỏi đầy đủ: Phương pháp DPPH" in llm.requests[1]["messages"][-1]["content"]
        assert [m["content"] for m in llm.requests[1]["messages"][1:3]] == [h["content"] for h in history]
        llm.replies = ["HỎI LẠI: Bạn muốn hỏi về tài liệu nào?"]
        clarify = c.post("/v1/answer", json={"question": "Cái kia sao?", "history": history}).json()
        assert clarify["status"] == "clarify" and clarify["answer"] == "Bạn muốn hỏi về tài liệu nào?"
        llm.replies = [httpx.ReadTimeout("slow"), "Dùng DPPH [1]."]  # viết lại lỗi: dùng câu gốc, vẫn trả lời
        assert c.post("/v1/answer", json={"question": "Nó đo thế nào?", "history": history}).json()["status"] == "answered"


def test_answer_llm_errors(tmp_path, store):  # noqa: F811
    with client_for(tmp_path, store, FakeLLM(httpx.ReadTimeout("slow"), httpx.ConnectError("down"))) as c:
        timeout = c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"})
        assert timeout.status_code == 504 and timeout.json()["code"] == "llm_timeout"
        down = c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"})
        assert down.status_code == 502 and down.json()["code"] == "llm_unavailable"
    assert TestClient  # giữ import


def sse(response):
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_answer_sse(tmp_path, store):  # noqa: F811
    with client_for(tmp_path, store, FakeLLM("Hà Nội [1].", httpx.ConnectError("down"))) as c:
        response = c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"},
                          headers={"Accept": "text/event-stream", "X-Request-ID": "sse-1"})
        assert response.headers["content-type"].startswith("text/event-stream") and response.headers["x-request-id"] == "sse-1"
        events = sse(response)
        assert [name for name, _ in events] == ["stage", "sources", "stage", "answer", "done"]
        assert [d.get("stage") for n, d in events if n == "stage"] == ["retrieving", "generating"]
        assert events[3][1] == {"text": "Hà Nội [1]."} and events[4][1]["status"] == "answered"
        failed = sse(c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"}, headers={"Accept": "text/event-stream"}))
        assert failed[-1] == ("error", {"code": "llm_unavailable", "message": failed[-1][1]["message"]})


def test_answer_sse_unexpected_error(tmp_path, store):  # noqa: F811
    with client_for(tmp_path, store, FakeLLM(RuntimeError("bug"))) as c:
        events = sse(c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"}, headers={"Accept": "text/event-stream"}))
    assert events[-1][0] == "error" and events[-1][1]["code"] == "internal"


def test_soft_refusal_and_rewrite_citations(tmp_path, store):  # noqa: F811
    assert citations.soft_refusal("Nguồn cung cấp không nêu con số cụ thể, chỉ nói FED được kỳ vọng hạ lãi suất [1].")
    assert citations.soft_refusal("Bảng cân đối kế toán trong nguồn [1] không chứa thông tin về lợi nhuận.")
    assert not citations.soft_refusal("Màu hạt hoàn toàn không có sự tương quan với anthocyanin [1].")
    assert not citations.soft_refusal("Tổng tài sản là 207 tỷ [1]. Tài liệu không nêu lợi nhuận.")  # chỉ xét câu đầu
    messages = analyze.rewrite_messages("Câu chuyện muốn nói gì?", [ChatMessage(role="assistant", content="Hoa và lá [1][2].")])
    assert "[1]" not in messages[1]["content"]
    assert analyze.parse_rewrite("Câu chuyện hoa và lá [1] muốn nói gì?", "x").query == "Câu chuyện hoa và lá muốn nói gì?"
    with client_for(tmp_path, store, FakeLLM("Tài liệu không nêu thủ đô của Pháp, chỉ nói về Hà Nội [1].")) as c:
        body = c.post("/v1/answer", json={"question": "Thủ đô của Pháp là gì?"}).json()
    assert body["status"] == "insufficient_evidence" and body["answer"].startswith("Tài liệu không nêu")
    assert [x["n"] for x in body["citations"]] == [1]


def test_metrics(tmp_path, store):  # noqa: F811
    llm = FakeLLM("Hà Nội [1].", httpx.ReadTimeout("slow"), RuntimeError("bug"))
    with client_for(tmp_path, store, llm) as c:
        c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"})
        c.post("/v1/answer", json={"question": "Xin chào"})
        c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"})       # llm_timeout
        c.post("/v1/answer", json={"question": "Thủ đô của Việt Nam là gì?"}, headers={"Accept": "text/event-stream"})
        response = c.get("/metrics")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/plain; version=0.0.4")
    lines = set(response.text.splitlines())
    expected = {'qa_answers_total{status="answered"} 1', 'qa_answers_total{status="chitchat"} 1',
                'qa_answers_total{status="clarify"} 0', 'qa_errors_total{code="llm_timeout"} 1',
                'qa_errors_total{code="internal"} 1', 'qa_llm_failures_total{code="llm_timeout"} 1',
                'qa_llm_tokens_total{kind="completion"} 10', 'qa_answer_seconds_count 2',
                'qa_answer_seconds_bucket{le="+Inf"} 2', 'qa_llm_seconds_count{purpose="answer"} 1',
                'qa_llm_seconds_count{purpose="rewrite"} 0', 'qa_models_loaded 1', 'qa_llm_waiting 0', 'qa_llm_running 0'}
    assert expected <= lines, expected - lines
    assert not any("Thủ đô" in line for line in lines)  # không lộ nội dung câu hỏi
