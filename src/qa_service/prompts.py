"""Dựng prompt trả lời: hướng dẫn hệ thống + nguồn [1]..[k] (cắt theo ngân sách token) + lượt gần nhất + câu hỏi."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from service_contracts import ChatMessage, Source

NOT_ENOUGH = "KHÔNG ĐỦ THÔNG TIN"

SYSTEM = f"""Bạn là trợ lý trả lời câu hỏi dựa trên tài liệu được cung cấp.
- Chỉ dùng thông tin trong các nguồn được đánh số [1], [2], … ở tin nhắn của người dùng. Không dùng kiến thức ngoài.
- Sau mỗi câu có thông tin lấy từ nguồn, ghi số nguồn trong ngoặc vuông, ví dụ [1] hoặc [1][3].
- Nếu các nguồn không chứa câu trả lời, chỉ trả lời đúng một dòng: {NOT_ENOUGH}
- Không lấy con số hay chi tiết của một đại lượng khác thay cho đại lượng được hỏi. Nếu nguồn chỉ có thông tin liên
  quan mà không có đúng điều được hỏi, câu đầu tiên nói rõ tài liệu không nêu điều đó, rồi mới tóm tắt điều tài liệu có.
- Trả lời bằng tiếng Việt, ngắn gọn, giữ nguyên số liệu, tên riêng, mã số như trong nguồn.

Ví dụ:
Nguồn:
[1] quy-che.pdf, trang 3
Sinh viên phải tích lũy tối thiểu 120 tín chỉ để được xét tốt nghiệp.
[2] quy-che.pdf, trang 5
Điểm trung bình tích lũy từ 2,0 trở lên mới được xét tốt nghiệp.
Câu hỏi: Điều kiện tốt nghiệp là gì?
Trả lời: Sinh viên cần tích lũy tối thiểu 120 tín chỉ [1] và có điểm trung bình tích lũy từ 2,0 trở lên [2]."""


class TokenCounter:
    """Đếm token bằng tokenizer.json của LLM (thư viện tokenizers); không có thì ước lượng số ký tự / 3."""

    def __init__(self, tokenizer_dir: Path | None = None):
        self._tokenizer = None
        self.kind = "chars/3"
        if tokenizer_dir is not None:
            path = Path(tokenizer_dir)
            path = path / "tokenizer.json" if path.is_dir() else path
            if path.is_file():
                from tokenizers import Tokenizer
                self._tokenizer = Tokenizer.from_file(str(path))
                self.kind = f"tokenizer:{path.parent.name}"

    def __call__(self, text: str) -> int:
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
        return len(text) // 3 + 1


def source_label(n: int, source: Source) -> str:
    parts = [f"[{n}] {source.filename}, trang {source.page + 1}"]
    if source.page_headers:
        parts.append(" · ".join(source.page_headers))
    if source.section_path:
        parts.append(f"mục {source.section_path[-1]}")
    return ", ".join(parts)


@dataclass
class Prompt:
    messages: list[dict[str, str]]
    sources: list[Source]            # nguồn thực sự có trong prompt, theo số [1]..[k]
    context_tokens: int


def build(question: str, sources: list[Source], history: list[ChatMessage], *, budget: int,
          count: Callable[[str], int], history_turns: int = 2, history_chars: int = 800) -> Prompt:
    blocks, used, total = [], [], 0
    for source in sources:
        block = f"{source_label(len(used) + 1, source)}\n{source.text.strip()}"
        cost = count(block)
        if used and total + cost > budget:
            break
        if not used and cost > budget:  # nguồn đầu quá dài: cắt bớt thay vì bỏ
            block = block[: max(200, len(block) * budget // cost)] + "…"
            cost = count(block)
        blocks.append(block)
        used.append(source)
        total += cost
    messages = [{"role": "system", "content": SYSTEM}]
    for message in history[-2 * history_turns:]:
        content = message.content if len(message.content) <= history_chars else message.content[:history_chars] + "…"
        messages.append({"role": message.role, "content": content})
    messages.append({"role": "user", "content": "Nguồn:\n" + "\n\n".join(blocks) + f"\n\nCâu hỏi: {question}"})
    return Prompt(messages=messages, sources=used, context_tokens=total)
