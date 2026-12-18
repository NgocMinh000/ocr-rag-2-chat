"""Cấu hình qa từ biến môi trường (xem config/qa.env.example và docs/SERVICES.md mục 6).

Ngưỡng rerank chưa có giá trị chốt: chúng được hiệu chỉnh ở bước 4 trên bộ câu hỏi đánh giá.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from service_common import bundle_root, env_choice, env_float, env_int, env_path, env_str, env_url


@dataclass(frozen=True)
class Settings:
    bundle: Path
    qdrant_url: str = "http://127.0.0.1:6333"
    collection: str = "ocr_chunks"
    embed_model_dir: Path | None = None       # rỗng: <bundle>/models/bge-m3
    search_threads: int = 4                   # luồng CPU embed câu hỏi
    rerank_model_dir: Path | None = None      # rỗng: <bundle>/models/bge-reranker-v2-m3
    rerank_device: str = "cuda:0"
    rerank_text: str = "section"              # text | section | header; section tốt nhất (docs/EVALUATION.md)
    rerank: bool = True                       # off: chỉ truy hồi, không nạp reranker
    llm_url: str = "http://127.0.0.1:8090/v1"
    llm_model: str = "qwen3.5-4b"
    llm_timeout: int = 120
    max_waiting: int = 3                      # số câu hỏi chờ LLM tối đa; quá thì trả busy
    analyze: str = "auto"                     # auto (chỉ khi có lịch sử) | always | off
    candidates: int = 30
    top_k: int = 5
    # Điểm rerank cao nhất < ngưỡng → insufficient_evidence, không gọi LLM. Chốt 18/12/2026 (docs/EVALUATION.md):
    # câu có đáp án thấp nhất 0.097, câu ngoài phạm vi cao nhất 0.044.
    evidence_threshold: float = 0.05
    min_rerank: float = 0.02                  # nguồn dưới điểm này không đưa vào prompt
    context_tokens: int = 2500
    llm_tokenizer: Path | None = None         # tokenizer Qwen để đếm token prompt; rỗng: ước lượng

    def __post_init__(self):
        if self.top_k > self.candidates:
            raise ValueError("QA_TOP_K không được lớn hơn QA_CANDIDATES")
        if not 0 <= self.min_rerank <= 1 or not 0 <= self.evidence_threshold <= 1:
            raise ValueError("QA_MIN_RERANK và QA_EVIDENCE_THRESHOLD phải trong [0, 1]")

    @property
    def embed_dir(self) -> Path:
        return self.embed_model_dir or self.bundle / "models/bge-m3"

    @property
    def rerank_dir(self) -> Path:
        return self.rerank_model_dir or self.bundle / "models/bge-reranker-v2-m3"

    @classmethod
    def from_env(cls) -> "Settings":
        def optional_path(name):
            return env_path(name, Path(".")) if env_str(name, "") else None

        return cls(bundle=bundle_root(),
                   qdrant_url=env_url("QA_QDRANT_URL", cls.qdrant_url),
                   collection=env_str("QA_QDRANT_COLLECTION", cls.collection),
                   embed_model_dir=optional_path("QA_EMBED_MODEL"),
                   search_threads=env_int("QA_SEARCH_THREADS", cls.search_threads),
                   rerank_model_dir=optional_path("QA_RERANK_MODEL"),
                   rerank_device=env_str("QA_RERANK_DEVICE", cls.rerank_device),
                   rerank_text=env_choice("QA_RERANK_TEXT", cls.rerank_text, ("text", "section", "header")),
                   rerank=env_choice("QA_RERANK", "on", ("on", "off")) == "on",
                   llm_url=env_url("QA_LLM_URL", cls.llm_url),
                   llm_model=env_str("QA_LLM_MODEL", cls.llm_model),
                   llm_timeout=env_int("QA_LLM_TIMEOUT", cls.llm_timeout),
                   max_waiting=env_int("QA_MAX_WAITING", cls.max_waiting, minimum=0),
                   analyze=env_choice("QA_ANALYZE", cls.analyze, ("auto", "always", "off")),
                   candidates=env_int("QA_CANDIDATES", cls.candidates),
                   top_k=env_int("QA_TOP_K", cls.top_k),
                   evidence_threshold=env_float("QA_EVIDENCE_THRESHOLD", cls.evidence_threshold),
                   min_rerank=env_float("QA_MIN_RERANK", cls.min_rerank),
                   context_tokens=env_int("QA_CONTEXT_TOKENS", cls.context_tokens),
                   llm_tokenizer=optional_path("QA_LLM_TOKENIZER"))
