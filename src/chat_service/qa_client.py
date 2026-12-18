"""Gọi qa POST /v1/answer (SSE) và đọc từng sự kiện; dựng lịch sử hội thoại gửi kèm."""
from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from service_common import forward_headers

HISTORY_CHARS = 4500          # ~1.500 token tiếng Việt: lịch sử dài hơn thì bỏ tin cũ nhất
MESSAGE_CHARS = 2000          # mỗi tin nhắn cắt bớt trước khi gửi (qa chỉ dùng phần đầu)
ANSWERED = {"answered", "clarify", "chitchat"}


def history(messages: list[dict[str, Any]], turns: int) -> list[dict[str, str]]:
    """Các lượt gần nhất (user + trả lời) trước câu hỏi hiện tại. Bỏ lượt mà trợ lý lỗi hoặc từ chối: câu từ chối cố
    định không giúp hiểu câu hỏi nối tiếp, chỉ tốn ngữ cảnh."""
    pairs: list[list[dict[str, str]]] = []
    pending: dict[str, Any] | None = None
    for message in messages:
        if message["role"] == "user":
            pending = message
        elif pending is not None:
            if message["status"] in ANSWERED:
                pairs.append([{"role": "user", "content": pending["content"][:MESSAGE_CHARS]},
                              {"role": "assistant", "content": message["content"][:MESSAGE_CHARS]}])
            pending = None
    pairs = pairs[-turns:] if turns else []
    while pairs and sum(len(m["content"]) for pair in pairs for m in pair) > HISTORY_CHARS:
        pairs.pop(0)
    return [m for pair in pairs for m in pair]


class QAError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


async def answer_events(http: httpx.AsyncClient, url: str, body: dict[str, Any], *,
                        timeout: float) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Từng (event, data) từ qa. Không kết nối được / qa trả HTTP lỗi → QAError (chưa phát sự kiện nào)."""
    request = http.build_request("POST", f"{url}/v1/answer", json=body,
                                 headers={**forward_headers(), "Accept": "text/event-stream"},
                                 timeout=httpx.Timeout(timeout, connect=5))
    try:
        response = await http.send(request, stream=True)
    except httpx.HTTPError as exc:
        raise QAError("qa_unavailable", f"Không kết nối được service qa: {type(exc).__name__}") from exc
    try:
        if response.status_code != 200:
            await response.aread()
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text[:300]
            raise QAError("qa_unavailable", f"qa trả HTTP {response.status_code}: {str(detail)[:300]}")
        name, data = None, []
        try:
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].strip())
                elif not line and name:
                    yield name, json.loads("\n".join(data)) if data else {}
                    name, data = None, []
        except httpx.HTTPError as exc:
            raise QAError("qa_unavailable", f"Mất kết nối với qa giữa chừng: {type(exc).__name__}") from exc
    finally:
        await response.aclose()
