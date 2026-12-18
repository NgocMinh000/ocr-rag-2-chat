"""Gọi LLM qua API kiểu OpenAI (/chat/completions) và xếp hàng: một lời gọi một lúc trong process qa.

Server :8090 (Qwen3.5-4B, của user `llm`) tự khóa toàn cục và không stream; qa xếp hàng riêng để biết vị trí chờ
(báo cho người dùng) và từ chối sớm khi quá đông thay vì treo. Đổi backend LLM chỉ cần đổi QA_LLM_URL/QA_LLM_MODEL.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import httpx

from service_common import forward_headers


class LLMError(Exception):
    code = "llm_unavailable"


class LLMTimeout(LLMError):
    code = "llm_timeout"


class Busy(LLMError):
    code = "busy"


@dataclass
class LLMReply:
    text: str
    finish_reason: str | None
    usage: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0


class LLMClient:
    def __init__(self, http: httpx.AsyncClient, url: str, model: str, *, timeout: float = 120):
        self.http, self.url, self.model, self.timeout = http, url.rstrip("/"), model, timeout

    async def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float = 0.0,
                   timeout: float | None = None) -> LLMReply:
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                   "enable_thinking": False}  # Qwen: tắt chế độ suy nghĩ (chậm gấp nhiều lần, không cần cho RAG)
        timeout = timeout or self.timeout
        started = time.monotonic()
        try:
            response = await self.http.post(f"{self.url}/chat/completions", json=payload, timeout=timeout,
                                             headers=forward_headers())
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"LLM không trả lời sau {timeout:.0f} s") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Không gọi được LLM: {type(exc).__name__}: {exc}"[:300]) from exc
        if not response.is_success:
            raise LLMError(f"LLM trả HTTP {response.status_code}: {response.text[:200]}")
        try:
            body = response.json()
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"LLM trả dữ liệu không đúng dạng: {response.text[:200]}") from exc
        usage = {k: int(v) for k, v in (body.get("usage") or {}).items() if isinstance(v, (int, float))}
        return LLMReply(text=text.strip(), finish_reason=choice.get("finish_reason"), usage=usage,
                        seconds=round(time.monotonic() - started, 3))


class LLMGate:
    """Một lời gọi LLM một lúc. reserve() trả vị trí chờ (0 = vào ngay) hoặc ném Busy khi đã có max_waiting người chờ;
    sau đó `async with gate.hold():` để chiếm lượt. Luôn gọi hold() sau reserve() (kể cả khi bị hủy giữa chừng)."""

    def __init__(self, max_waiting: int):
        self.max_waiting = max_waiting
        self._lock = asyncio.Lock()
        self._waiting = 0

    @property
    def waiting(self) -> int:
        return self._waiting

    @property
    def running(self) -> bool:
        return self._lock.locked()

    def reserve(self) -> int:
        """Số lời gọi đứng trước (đang chạy + đang chờ). Quá max_waiting người chờ thì Busy."""
        ahead = self._waiting + (1 if self._lock.locked() else 0)
        if ahead > self.max_waiting:
            raise Busy(f"Đang có {ahead} câu hỏi trước bạn đang chờ LLM; thử lại sau")
        self._waiting += 1
        return ahead

    def cancel_reservation(self) -> None:
        """Trả lại chỗ đã reserve() mà không vào hold() (người gọi bỏ dở)."""
        self._waiting -= 1

    def hold(self):
        gate = self

        class _Hold:
            async def __aenter__(self):
                try:
                    await gate._lock.acquire()
                finally:
                    gate._waiting -= 1

            async def __aexit__(self, *exc):
                gate._lock.release()

        return _Hold()
