"""Hậu kiểm câu trả lời bằng code (không gọi LLM): tách trích dẫn [n], bỏ số không có, nhận câu "không đủ thông tin"."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from service_contracts import AnswerStatus, Citation, Source

from .prompts import NOT_ENOUGH

# [1], [1][3], [1, 3], [1,2,3], [1-3] (khoảng)
_GROUP = re.compile(r"\[(\d{1,2}(?:\s*[,;–-]\s*\d{1,2})*)\]")


def _numbers(group: str) -> list[int]:
    out = []
    for part in re.split(r"\s*[,;]\s*", group):
        if re.fullmatch(r"\d{1,2}\s*[–-]\s*\d{1,2}", part):
            a, b = (int(x) for x in re.split(r"\s*[–-]\s*", part))
            out += list(range(a, b + 1)) if 0 < b - a <= 10 else [a, b]
        else:
            out.append(int(part))
    return out


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).upper().replace(".", " ").split())


def says_not_enough(answer: str) -> bool:
    """LLM trả đúng (hoặc mở đầu bằng) câu báo không đủ thông tin."""
    folded = _fold(answer)
    return folded.startswith(NOT_ENOUGH) or folded in {NOT_ENOUGH, f"{NOT_ENOUGH}!"}


# "Từ chối mềm": câu đầu nói tài liệu không có điều được hỏi (kèm trích dẫn tới phần liên quan). Chỉ xét câu đầu,
# để câu trả lời đúng có thêm một câu "tài liệu không nêu …" ở cuối vẫn là answered.
_SOFT = re.compile(r"(nguồn|tài liệu|văn bản|bảng|bài)[^.\n]{0,60}?(không|chưa)\s+(hề\s+)?"
                   r"(chứa|nêu|đề cập|có thông tin|cung cấp|ghi|nói|cho biết|có số liệu|có dữ liệu)")


def soft_refusal(answer: str) -> bool:
    first = re.split(r"(?<=[.!?])\s|\n", answer.strip(), maxsplit=1)[0]
    return bool(_SOFT.search(unicodedata.normalize("NFC", first).lower()))


@dataclass
class Checked:
    status: AnswerStatus
    citations: list[Citation] = field(default_factory=list)
    invalid: list[int] = field(default_factory=list)       # số [n] không ứng với nguồn nào
    cited: list[int] = field(default_factory=list)          # số hợp lệ, theo thứ tự xuất hiện
    soft: bool = False                                      # từ chối mềm: giữ lời giải thích và trích dẫn của LLM


def check(answer: str, sources: list[Source]) -> Checked:
    if says_not_enough(answer):
        return Checked(AnswerStatus.insufficient_evidence)
    cited, invalid = [], []
    for match in _GROUP.finditer(answer):
        for n in _numbers(match.group(1)):
            if 1 <= n <= len(sources):
                if n not in cited:
                    cited.append(n)
            elif n not in invalid:
                invalid.append(n)
    if not cited:
        return Checked(AnswerStatus.insufficient_evidence, invalid=invalid)
    citations = [Citation(n=n, **sources[n - 1].model_dump()) for n in sorted(cited)]
    if soft_refusal(answer):
        return Checked(AnswerStatus.insufficient_evidence, citations=citations, invalid=invalid, cited=cited, soft=True)
    return Checked(AnswerStatus.answered, citations=citations, invalid=invalid, cited=cited)


def strip_invalid(answer: str, invalid: list[int]) -> str:
    """Bỏ các trích dẫn chỉ gồm số không hợp lệ, ví dụ [7] khi chỉ có 5 nguồn."""
    if not invalid:
        return answer

    def keep(match):
        numbers = _numbers(match.group(1))
        return "" if all(n in invalid for n in numbers) else match.group(0)

    return re.sub(r"\s*" + _GROUP.pattern, keep, answer)
