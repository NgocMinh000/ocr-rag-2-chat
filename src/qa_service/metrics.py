"""Số đo của qa cho GET /metrics (định dạng văn bản Prometheus 0.0.4), giữ trong bộ nhớ, mất khi khởi động lại.

Không thêm thư viện: chỉ bộ đếm và histogram cố định. Không có nhãn nào chứa nội dung câu hỏi hay tên tài liệu.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

# Giây. Câu trả lời thường 2–7 s (docs/EVALUATION.md); đuôi dài là lúc chờ hàng đợi LLM.
ANSWER_BUCKETS = (1, 2, 3, 5, 8, 13, 20, 30, 60, 120)
LLM_BUCKETS = (0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60, 120)


class Histogram:
    def __init__(self, buckets: Iterable[float]):
        self.buckets = tuple(buckets)
        self.counts = [0] * len(self.buckets)
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.sum += value
        self.count += 1
        for i, bound in enumerate(self.buckets):
            if value <= bound:
                self.counts[i] += 1

    def lines(self, name: str, labels: str = "") -> list[str]:
        sep = "," if labels else ""
        out = [f'{name}_bucket{{{labels}{sep}le="{_num(b)}"}} {c}' for b, c in zip(self.buckets, self.counts)]
        out.append(f'{name}_bucket{{{labels}{sep}le="+Inf"}} {self.count}')
        suffix = f"{{{labels}}}" if labels else ""
        out += [f"{name}_sum{suffix} {self.sum:.3f}", f"{name}_count{suffix} {self.count}"]
        return out


def _num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


class Metrics:
    def __init__(self):
        self.answers: Counter[str] = Counter()        # theo status
        self.errors: Counter[str] = Counter()         # theo ErrorCode
        self.llm_failures: Counter[str] = Counter()   # lời gọi LLM lỗi theo mã (gồm cả bước viết lại câu hỏi)
        self.tokens: Counter[str] = Counter()         # prompt / completion
        self.answer_seconds = Histogram(ANSWER_BUCKETS)
        self.llm_seconds = {"rewrite": Histogram(LLM_BUCKETS), "answer": Histogram(LLM_BUCKETS)}

    def answered(self, status: str, total_ms: float, usage: dict[str, int] | None) -> None:
        self.answers[status] += 1
        self.answer_seconds.observe(total_ms / 1000)
        for kind in ("prompt", "completion"):
            self.tokens[kind] += int((usage or {}).get(f"{kind}_tokens", 0))

    def failed(self, code: str) -> None:
        self.errors[code] += 1

    def llm_call(self, purpose: str, seconds: float) -> None:
        self.llm_seconds[purpose].observe(seconds)

    def llm_failed(self, code: str) -> None:
        self.llm_failures[code] += 1

    def render(self, *, ready: bool, models_loaded: bool, llm_waiting: int, llm_running: bool) -> str:
        lines = ["# TYPE qa_ready gauge", f"qa_ready {int(ready)}",
                 "# TYPE qa_models_loaded gauge", f"qa_models_loaded {int(models_loaded)}",
                 "# HELP qa_llm_waiting Câu hỏi đang chờ tới lượt LLM.", "# TYPE qa_llm_waiting gauge",
                 f"qa_llm_waiting {llm_waiting}",
                 "# TYPE qa_llm_running gauge", f"qa_llm_running {int(llm_running)}",
                 "# HELP qa_answers_total Câu hỏi đã trả kết quả, theo status.", "# TYPE qa_answers_total counter"]
        for status in sorted(set(self.answers) | {"answered", "insufficient_evidence", "clarify", "chitchat"}):
            lines.append(f'qa_answers_total{{status="{status}"}} {self.answers[status]}')
        lines += ["# HELP qa_errors_total Câu hỏi kết thúc bằng lỗi, theo code.", "# TYPE qa_errors_total counter"]
        lines += [f'qa_errors_total{{code="{code}"}} {n}' for code, n in sorted(self.errors.items())]
        lines += ["# TYPE qa_llm_failures_total counter"]
        lines += [f'qa_llm_failures_total{{code="{code}"}} {n}' for code, n in sorted(self.llm_failures.items())]
        lines += ["# TYPE qa_llm_tokens_total counter"]
        lines += [f'qa_llm_tokens_total{{kind="{kind}"}} {self.tokens[kind]}' for kind in ("prompt", "completion")]
        lines += ["# HELP qa_answer_seconds Thời gian từ lúc nhận tới kết quả (không tính câu lỗi).",
                  "# TYPE qa_answer_seconds histogram", *self.answer_seconds.lines("qa_answer_seconds")]
        lines += ["# HELP qa_llm_seconds Thời gian một lời gọi LLM (không tính chờ hàng đợi).",
                  "# TYPE qa_llm_seconds histogram"]
        for purpose, hist in self.llm_seconds.items():
            lines += hist.lines("qa_llm_seconds", f'purpose="{purpose}"')
        return "\n".join(lines) + "\n"
