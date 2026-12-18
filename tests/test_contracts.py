"""Hợp đồng giữa các service (service_contracts): ví dụ JSON trong docs/SERVICES.md phải parse được."""
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

import ocr_index
from service_contracts import (DEFAULT_PORTS, EMBED_MODEL, AnswerRequest, AnswerResult, AnswerStatus, Citation,
                               Document, DocumentEvent, DocumentStatus, RetrieveRequest, Source, StageEvent)

DOC = Path(__file__).resolve().parents[1] / "docs/SERVICES.md"


def test_embed_model_matches_indexer():
    assert EMBED_MODEL == ocr_index.EMBED_MODEL


def test_default_ports_are_distinct_and_documented():
    ports = list(DEFAULT_PORTS.values())
    assert len(set(ports)) == len(ports)
    assert 8765 not in ports  # đang bị tiến trình khác chiếm trên máy chạy
    text = DOC.read_text(encoding="utf-8")
    for name, port in DEFAULT_PORTS.items():
        assert str(port) in text, f"docs/SERVICES.md thiếu cổng {port} của {name}"


def test_document_example():
    document = Document.model_validate({
        "document_id": "6f1c", "filename": "quy-che.pdf", "suffix": ".pdf", "size": 1234567, "sha256": "ab",
        "status": "ready", "job_id": "j1", "pages": 11, "points": 58, "error": None,
        "created_at": "2026-12-18T08:00:00Z", "updated_at": "2026-12-18T08:01:00Z", "duplicate": False,
        "future_field": "bỏ qua"})
    assert document.status is DocumentStatus.ready
    with pytest.raises(ValidationError):
        Document.model_validate({**document.model_dump(), "status": "unknown"})


def test_document_event_round_trip():
    event = DocumentEvent(event_id="e1", type="document.ready", document_id="d1", job_id="j1",
                          status=DocumentStatus.ready, occurred_at="2026-12-18T08:00:00Z")
    again = DocumentEvent.model_validate_json(event.model_dump_json())
    assert again == event and again.version == 1
    with pytest.raises(ValidationError):
        DocumentEvent(event_id="e1", type="document.renamed", document_id="d1", status="ready",
                      occurred_at="2026-12-18T08:00:00Z")


def test_answer_request_limits():
    request = AnswerRequest.model_validate({"question": "Sinh viên cần bao nhiêu tín chỉ?",
                                            "history": [{"role": "user", "content": "chào"},
                                                        {"role": "assistant", "content": "Chào bạn"}]})
    assert request.document_ids is None and request.options.limit == 5
    for bad in ({"question": ""}, {"question": "x" * 2001}, {"question": "a", "history": [{"role": "user", "content": "b"}] * 13},
                {"question": "a", "document_ids": []}, {"question": "a", "history": [{"role": "system", "content": "b"}]},
                {"question": "a", "unknown": 1}, {"question": "a", "options": {"limit": 11}}):
        with pytest.raises(ValidationError):
            AnswerRequest.model_validate(bad)


def test_answer_result_example():
    source = {"id": "p1", "document_id": "6f1c", "job_id": "j1", "filename": "quy-che.pdf", "unit_ids": ["u1"],
              "text": "Sinh viên phải tích lũy tối thiểu 120 tín chỉ.", "page": 3, "bbox": [1, 2, 3, 4],
              "bboxes": [[1, 2, 3, 4]], "page_width": 1191, "page_height": 1684, "rerank_score": 0.91}
    result = AnswerResult.model_validate({
        "status": "answered", "answer": "Sinh viên cần tối thiểu 120 tín chỉ [1].",
        "query": "Sinh viên cần bao nhiêu tín chỉ để tốt nghiệp?",
        "citations": [{"n": 1, **source}], "sources": [source],
        "timing_ms": {"retrieve": 210, "llm": 18400, "total": 18800},
        "llm_usage": {"prompt_tokens": 2600, "completion_tokens": 120}})
    assert result.status is AnswerStatus.answered
    assert isinstance(result.citations[0], Citation) and result.citations[0].n == 1
    assert {s.value for s in AnswerStatus} == {"answered", "insufficient_evidence", "clarify", "chitchat"}
    with pytest.raises(ValidationError):
        Source.model_validate({**source, "page": -1})


def test_retrieve_and_stream_models():
    assert RetrieveRequest(query="tín chỉ").mode == "hybrid"
    with pytest.raises(ValidationError):
        RetrieveRequest(query="tín chỉ", mode="bm25")
    assert StageEvent.model_validate({"stage": "queued", "position": 2}).position == 2


def test_answer_status_values_are_documented():
    text = DOC.read_text(encoding="utf-8")
    for status in AnswerStatus:
        assert re.search(rf"`{status.value}`", text), status
