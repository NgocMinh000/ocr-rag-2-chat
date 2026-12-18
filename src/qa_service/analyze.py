"""Phân tích câu hỏi trước khi truy hồi: câu xã giao (luật, không gọi LLM) và viết lại câu hỏi nối tiếp (LLM).

QA_ANALYZE: auto = chỉ viết lại khi có lịch sử; always = luôn qua LLM (bắt được câu mơ hồ cần hỏi lại); off = không.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from service_contracts import ChatMessage

_CHITCHAT = {
    "greeting": ("xin chào", "chào", "chào bạn", "chào em", "chào anh", "chào chị", "hello", "hi", "alo", "hey"),
    "thanks": ("cảm ơn", "cám ơn", "cảm ơn bạn", "cảm ơn nhiều", "cảm ơn nhé", "thanks", "thank you", "ok cảm ơn"),
    "bye": ("tạm biệt", "bye", "goodbye", "hẹn gặp lại"),
}
CHITCHAT_REPLIES = {
    "greeting": "Chào bạn! Mình trả lời câu hỏi dựa trên các tài liệu đã tải lên hệ thống. Bạn muốn tìm hiểu điều gì?",
    "thanks": "Không có gì! Bạn cần hỏi thêm gì về tài liệu thì cứ hỏi nhé.",
    "bye": "Tạm biệt bạn!",
}
CLARIFY_PREFIX = "HỎI LẠI:"

REWRITE_SYSTEM = (
    "Nhiệm vụ: viết lại câu hỏi cuối cùng của người dùng thành MỘT câu hỏi độc lập, đủ ý để tra cứu trong tài liệu, "
    "dựa vào lịch sử hội thoại (thay đại từ như 'nó', 'cái đó', 'ở trên' bằng đối tượng cụ thể). "
    "Giữ nguyên tên riêng, số liệu, mã số. Không trả lời câu hỏi. Chỉ trả về đúng một dòng là câu hỏi đã viết lại.\n"
    f"Nếu hoàn toàn không xác định được người dùng muốn hỏi gì, trả về một dòng bắt đầu bằng '{CLARIFY_PREFIX}' "
    "kèm một câu hỏi ngắn để người dùng làm rõ."
)


_CITE = re.compile(r"\s*\[\d+(?:\s*[,\-–]\s*\d+)*\]")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def chitchat_kind(question: str) -> str | None:
    """Loại câu xã giao khi cả câu (bỏ dấu câu, chữ thường) khớp một mẫu, có thể kèm 'nhé/ạ/nha'."""
    text = _norm(question)
    text = re.sub(r"\s+(nhé|nha|ạ|à|nhá|bạn)$", "", text)
    for kind, phrases in _CHITCHAT.items():
        if text in phrases:
            return kind
    return None


@dataclass
class Analysis:
    query: str                       # câu đem đi truy hồi
    clarify: str | None = None       # khác None: hỏi lại người dùng thay vì trả lời
    rewritten: bool = False


def rewrite_messages(question: str, history: list[ChatMessage], *, max_chars: int = 600) -> list[dict[str, str]]:
    lines = []
    for message in history[-6:]:
        who = "Người dùng" if message.role == "user" else "Trợ lý"
        content = " ".join(_CITE.sub("", message.content).split())  # [1] trong câu trả lời cũ bị chép vào câu viết lại
        lines.append(f"{who}: {content[:max_chars]}{'…' if len(content) > max_chars else ''}")
    lines.append(f"Câu hỏi cuối: {question}")
    return [{"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": "Lịch sử hội thoại:\n" + "\n".join(lines)}]


def parse_rewrite(reply: str, question: str) -> Analysis:
    line = next((part.strip() for part in reply.splitlines() if part.strip()), "")
    line = " ".join(_CITE.sub("", line).split()).strip('"“”').strip()
    if line.upper().startswith(CLARIFY_PREFIX):
        ask = line[len(CLARIFY_PREFIX):].strip()
        return Analysis(query=question, clarify=ask or "Bạn có thể nói rõ hơn bạn muốn hỏi về tài liệu nào không?")
    if not line or len(line) > 4 * len(question) + 300:  # rỗng hoặc LLM trả lời thay vì viết lại: dùng câu gốc
        return Analysis(query=question)
    return Analysis(query=line, rewritten=line != question)
