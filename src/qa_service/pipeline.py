"""Pipeline /v1/answer (docs/SERVICES.md mục 6): xã giao → phân tích → truy hồi + rerank → ngưỡng dẫn chứng →
prompt → LLM → hậu kiểm trích dẫn. Phát sự kiện theo thứ tự để chat stream cho người dùng (SSE)."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Awaitable, Callable

from service_contracts import (AnswerRequest, AnswerResult, AnswerStatus, ErrorCode, ErrorEvent, SourcesEvent, Stage,
                               StageEvent)

from . import analyze, citations, prompts
from .llm import LLMClient, LLMError, LLMGate, LLMReply
from .metrics import Metrics
from .settings import Settings

INSUFFICIENT = ("Mình không tìm thấy thông tin đủ tin cậy trong các tài liệu hiện có để trả lời câu hỏi này. "
                "Bạn có thể diễn đạt lại câu hỏi, nêu rõ tên tài liệu, hoặc tải lên tài liệu có chứa thông tin đó.")
ANSWER_MAX_TOKENS = 512
REWRITE_MAX_TOKENS = 80
REWRITE_TIMEOUT = 20.0  # quá thì dùng câu gốc, không bắt người dùng chờ thêm

Event = tuple[str, dict[str, Any]]


class QAFailure(Exception):
    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _event(name: str, model) -> Event:
    return name, model.model_dump(mode="json")


class AnswerPipeline:
    def __init__(self, settings: Settings, *, get_retriever: Callable[[], Awaitable[Any]], retrieve_slot: asyncio.Semaphore,
                 llm: LLMClient, gate: LLMGate, count: Callable[[str], int], logger: logging.Logger,
                 metrics: Metrics | None = None):
        self.settings, self.get_retriever, self.retrieve_slot = settings, get_retriever, retrieve_slot
        self.llm, self.gate, self.count, self.logger = llm, gate, count, logger
        self.metrics = metrics or Metrics()

    async def _llm(self, messages, *, purpose: str, max_tokens: int, timeout: float | None = None,
                   start: Stage | None = None) -> AsyncIterator[Event]:
        """Xếp hàng rồi gọi LLM. Phát stage=queued khi phải chờ, stage=`start` khi tới lượt; sự kiện cuối là
        ("_reply", {"reply": LLMReply, "queue_ms": …}). Người gọi bỏ dở (client ngắt) vẫn trả lại chỗ trong hàng."""
        position = self.gate.reserve()
        try:
            if position:
                yield _event("stage", StageEvent(stage=Stage.queued, position=position))
        except BaseException:
            self.gate.cancel_reservation()
            raise
        waited = time.monotonic()
        async with self.gate.hold():
            queue_ms = (time.monotonic() - waited) * 1000
            if start is not None:
                yield _event("stage", StageEvent(stage=start))
            try:
                reply = await self.llm.chat(messages, max_tokens=max_tokens, timeout=timeout)
            except LLMError as exc:
                self.metrics.llm_failed(exc.code)
                raise
            self.metrics.llm_call(purpose, reply.seconds)
        yield "_reply", {"reply": reply, "queue_ms": queue_ms}

    async def events(self, request: AnswerRequest) -> AsyncIterator[Event]:
        """Các sự kiện của một câu hỏi; ghi số đo khi kết thúc (done → status, error → code, ngoại lệ → internal)."""
        try:
            async for name, data in self._events(request):
                if name == "done":
                    self.metrics.answered(data["status"], data["timing_ms"].get("total", 0.0), data.get("llm_usage"))
                elif name == "error":
                    self.metrics.failed(data["code"])
                yield name, data
        except Exception:
            self.metrics.failed(ErrorCode.internal.value)
            raise

    async def _events(self, request: AnswerRequest) -> AsyncIterator[Event]:
        started = time.monotonic()
        settings, timing, usage = self.settings, {}, {}
        debug: dict[str, Any] | None = {} if request.options.debug else None
        question = request.question.strip()

        def finish(status: AnswerStatus, answer: str, query: str, **extra) -> Event:
            timing["total"] = round((time.monotonic() - started) * 1000, 1)
            result = AnswerResult(status=status, answer=answer, query=query, timing_ms=timing,
                                  llm_usage=usage or None, debug=debug, **extra)
            self.logger.info("answer status=%s sources=%d citations=%d total=%.0fms", status.value,
                             len(result.sources), len(result.citations), timing["total"])
            return _event("done", result)

        def add_usage(reply: LLMReply):
            for key, value in reply.usage.items():
                usage[key] = usage.get(key, 0) + value

        kind = analyze.chitchat_kind(question)
        if kind:
            yield finish(AnswerStatus.chitchat, analyze.CHITCHAT_REPLIES[kind], question)
            return

        # 1. Phân tích: viết lại câu hỏi nối tiếp thành câu độc lập (một lời gọi LLM ngắn).
        query = question
        if settings.analyze == "always" or (settings.analyze == "auto" and request.history):
            yield _event("stage", StageEvent(stage=Stage.analyzing))
            try:
                async for name, data in self._llm(analyze.rewrite_messages(question, request.history),
                                                  purpose="rewrite", max_tokens=REWRITE_MAX_TOKENS,
                                                  timeout=REWRITE_TIMEOUT):
                    if name != "_reply":
                        yield name, data
                        continue
                    reply = data["reply"]
                    add_usage(reply)
                    timing["analyze"] = round(reply.seconds * 1000, 1)
                    result = analyze.parse_rewrite(reply.text, question)
                    if debug is not None:
                        debug["rewrite"] = reply.text
                    if result.clarify:
                        yield finish(AnswerStatus.clarify, result.clarify, question)
                        return
                    query = result.query
            except LLMError as exc:
                if exc.code == "busy":
                    yield _event("error", ErrorEvent(code=ErrorCode.busy, message=str(exc)))
                    return
                self.logger.warning("rewrite failed, using original question: %s", exc)
                if debug is not None:
                    debug["rewrite_error"] = str(exc)

        # 2. Truy hồi + rerank (không lọc ở đây: nguồn yếu vẫn trả để người dùng tự xem khi bị từ chối).
        yield _event("stage", StageEvent(stage=Stage.retrieving))
        try:
            retriever = await self.get_retriever()
            async with self.retrieve_slot:
                found = await asyncio.to_thread(retriever.retrieve, query, limit=min(request.options.limit, settings.top_k),
                                                candidates=settings.candidates, document_ids=request.document_ids)
        except Exception as exc:
            detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
            self.logger.error("retrieval failed: %s", detail)
            yield _event("error", ErrorEvent(code=ErrorCode.search_unavailable, message=str(detail)[:300]))
            return
        timing.update(found.timing_ms)
        sources = found.sources
        yield _event("sources", SourcesEvent(query=query, sources=sources))
        if debug is not None:
            debug["top_rerank"] = found.top_rerank

        # 3. Ngưỡng dẫn chứng: không đủ thì từ chối ngay, không tốn lượt LLM.
        if not sources or (found.top_rerank is not None and found.top_rerank < settings.evidence_threshold):
            yield finish(AnswerStatus.insufficient_evidence, INSUFFICIENT, query, sources=sources)
            return

        # 4. Prompt: nguồn đủ điểm, cắt theo ngân sách token.
        usable = [s for s in sources if s.rerank_score is None or s.rerank_score >= settings.min_rerank] or sources[:1]
        prompt = prompts.build(question if query == question else f"{question}\n(Câu hỏi đầy đủ: {query})",
                               usable, request.history, budget=settings.context_tokens, count=self.count)
        if debug is not None:
            debug["prompt"] = prompt.messages
            debug["context_tokens"] = prompt.context_tokens

        # 5. LLM.
        try:
            async for name, data in self._llm(prompt.messages, purpose="answer", max_tokens=ANSWER_MAX_TOKENS,
                                           start=Stage.generating):
                if name != "_reply":
                    yield name, data
                    continue
                reply = data["reply"]
                timing["queue"] = round(data["queue_ms"], 1)
        except LLMError as exc:
            yield _event("error", ErrorEvent(code=ErrorCode(exc.code), message=str(exc)))
            return
        add_usage(reply)
        timing["llm"] = round(reply.seconds * 1000, 1)
        if debug is not None:
            debug["raw_answer"] = reply.text
            debug["finish_reason"] = reply.finish_reason

        # 6. Hậu kiểm trích dẫn.
        checked = citations.check(reply.text, prompt.sources)
        if debug is not None:
            debug["invalid_citations"] = checked.invalid
        answer = citations.strip_invalid(reply.text, checked.invalid)
        if checked.soft:  # tài liệu không có đúng điều được hỏi: giữ lời giải thích (nói tài liệu có gì) và trích dẫn
            yield "answer", {"text": answer}
            yield finish(AnswerStatus.insufficient_evidence, answer, query, citations=checked.citations, sources=sources)
            return
        if checked.status is not AnswerStatus.answered:
            yield finish(AnswerStatus.insufficient_evidence, INSUFFICIENT, query, sources=sources)
            return
        yield "answer", {"text": answer}
        yield finish(AnswerStatus.answered, answer, query, citations=checked.citations, sources=sources)

    async def run(self, request: AnswerRequest) -> AnswerResult:
        """Không stream: trả kết quả cuối hoặc ném QAFailure."""
        async for name, data in self.events(request):
            if name == "done":
                return AnswerResult.model_validate(data)
            if name == "error":
                raise QAFailure(ErrorCode(data["code"]), data["message"])
        raise QAFailure(ErrorCode.internal, "Pipeline kết thúc không có kết quả")
