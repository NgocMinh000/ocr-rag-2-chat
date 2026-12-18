"""Model của hợp đồng API; ví dụ JSON và ý nghĩa từng trường ở docs/SERVICES.md mục 5.

Model trả về (Document, Source, AnswerResult, …) bỏ qua trường lạ để bên nhận không vỡ khi bên gửi thêm trường;
model nhận vào từ người gọi (AnswerRequest, RetrieveRequest) từ chối trường lạ để lỗi gõ sai lộ ra sớm.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION = 1

# Model embedding mà point trong Qdrant phải mang (payload "embed_model"); phải trùng ocr_index.EMBED_MODEL
# (có test kiểm tra). Để ở đây để mini_backend/chat không phải import ocr_index.
EMBED_MODEL = "BAAI/bge-m3@5617a9f"

# Cổng mặc định, chỉ nghe 127.0.0.1. Chọn ngoài các cổng đang dùng trên máy (8000, 8090, 8123, 8765, 9000, …).
DEFAULT_PORTS = {"ocr": 8780, "backend": 8781, "qa": 8782, "chat": 8783}


class _Response(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- tài liệu (mini_backend)

class DocumentStatus(str, Enum):
    uploaded = "uploaded"      # đã lưu file, chưa gửi được sang Service 1
    processing = "processing"  # Service 1: queued / processing / storing
    indexing = "indexing"      # Service 1: completed, index pending / indexing
    ready = "ready"            # đã có trong Qdrant
    failed = "failed"
    deleted = "deleted"


TERMINAL_DOCUMENT_STATUSES = frozenset({DocumentStatus.ready, DocumentStatus.failed, DocumentStatus.deleted})


class Document(_Response):
    document_id: str
    filename: str
    suffix: str
    size: int = Field(ge=0)
    sha256: str
    status: DocumentStatus
    job_id: str | None = None
    pages: int | None = None
    points: int | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    duplicate: bool = False


class DocumentList(_Response):
    items: list[Document]
    total: int = Field(ge=0)
    limit: int
    offset: int


DocumentEventType = Literal["document.submitted", "document.processing", "document.indexing", "document.ready",
                            "document.failed", "document.deleted"]


class DocumentEvent(_Response):
    """Một dòng outbox; khi có Kafka được publish vào topic document-status, key = document_id."""
    event_id: str
    type: DocumentEventType
    document_id: str
    job_id: str | None = None
    status: DocumentStatus
    error: str | None = None
    occurred_at: datetime
    version: int = CONTRACT_VERSION


# ---------------------------------------------------------------- nguồn và trích dẫn (qa)

class Source(_Response):
    """Một nguồn sau truy hồi/rerank: một chunk, hoặc vài chunk liền kề cùng tài liệu đã gộp."""
    id: str                                   # id point Qdrant (chunk đầu khi đã gộp)
    document_id: str
    job_id: str | None = None
    filename: str
    unit_ids: list[str] = Field(default_factory=list)
    kind: str | None = None
    text: str
    page: int = Field(ge=0)                   # đếm từ 0 như payload Qdrant; ảnh trang dùng page + 1
    bbox: list[float] | None = None
    bboxes: list[list[float]] | None = None
    page_width: float | None = None
    page_height: float | None = None
    section_path: list[str] = Field(default_factory=list)
    page_headers: list[str] = Field(default_factory=list)  # header trang (tên tạp chí, công ty, kỳ báo cáo…); không embed
    chunk_index: int | None = None
    low_quality: bool = False
    score: float | None = None                # điểm truy hồi (RRF/cosine/sparse), chỉ so được trong cùng mode
    rerank_score: float | None = None         # 0..1 khi đã rerank


class Citation(Source):
    n: int = Field(ge=1)                      # số [n] trong câu trả lời


# ---------------------------------------------------------------- hỏi đáp (qa)

class ChatMessage(_Request):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AnswerOptions(_Request):
    limit: int = Field(5, ge=1, le=10)        # số nguồn tối đa đưa vào prompt
    debug: bool = False


class AnswerRequest(_Request):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=12)
    document_ids: list[str] | None = Field(None, min_length=1, max_length=100)
    options: AnswerOptions = Field(default_factory=AnswerOptions)


class AnswerStatus(str, Enum):
    answered = "answered"
    insufficient_evidence = "insufficient_evidence"
    clarify = "clarify"
    chitchat = "chitchat"


class AnswerResult(_Response):
    status: AnswerStatus
    answer: str
    query: str                                # câu đem đi tìm (đã viết lại nếu có lịch sử)
    citations: list[Citation] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    llm_usage: dict[str, int] | None = None
    debug: dict[str, Any] | None = None


class RetrieveRequest(_Request):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(10, ge=1, le=50)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    rerank: bool = True
    document_ids: list[str] | None = Field(None, min_length=1, max_length=100)


class RetrieveResult(_Response):
    query: str
    results: list[Source]
    took_ms: float
    timing_ms: dict[str, float] = Field(default_factory=dict)   # retrieve, rerank
    top_rerank: float | None = None           # điểm rerank cao nhất trước khi lọc; None khi không rerank


# ---------------------------------------------------------------- sự kiện SSE của /v1/answer

StreamEventName = Literal["stage", "sources", "answer", "done", "error"]


class Stage(str, Enum):
    queued = "queued"
    analyzing = "analyzing"
    retrieving = "retrieving"
    generating = "generating"


class StageEvent(_Response):
    stage: Stage
    position: int | None = None               # vị trí trong hàng chờ LLM khi stage = queued


class SourcesEvent(_Response):
    query: str
    sources: list[Source]


class ErrorCode(str, Enum):
    llm_timeout = "llm_timeout"
    llm_unavailable = "llm_unavailable"
    busy = "busy"
    search_unavailable = "search_unavailable"
    internal = "internal"


class ErrorEvent(_Response):
    code: ErrorCode
    message: str
