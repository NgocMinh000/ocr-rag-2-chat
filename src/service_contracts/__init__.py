"""Hợp đồng dữ liệu giữa các service (ocr, mini_backend, qa, chat). Chỉ có model Pydantic và hằng số, không logic.

Đổi một model ở đây là đổi hợp đồng: tăng CONTRACT_VERSION và sửa mọi bên dùng nó trong cùng commit.
Xem docs/SERVICES.md mục 5.
"""
from .models import (
    CONTRACT_VERSION,
    DEFAULT_PORTS,
    EMBED_MODEL,
    AnswerOptions,
    AnswerRequest,
    AnswerResult,
    AnswerStatus,
    ChatMessage,
    Citation,
    Document,
    DocumentEvent,
    DocumentList,
    DocumentEventType,
    DocumentStatus,
    ErrorCode,
    ErrorEvent,
    RetrieveRequest,
    RetrieveResult,
    Source,
    SourcesEvent,
    Stage,
    StageEvent,
    StreamEventName,
)

__all__ = [
    "CONTRACT_VERSION", "DEFAULT_PORTS", "EMBED_MODEL", "AnswerOptions", "AnswerRequest", "AnswerResult",
    "AnswerStatus", "ChatMessage", "Citation", "Document", "DocumentEvent", "DocumentEventType", "DocumentList", "DocumentStatus",
    "ErrorCode", "ErrorEvent", "RetrieveRequest", "RetrieveResult", "Source", "SourcesEvent", "Stage", "StageEvent",
    "StreamEventName",
]
