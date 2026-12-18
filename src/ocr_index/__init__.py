"""Embedding BGE-M3 (dense + sparse) và lưu/tìm chunk OCR trong Qdrant. Torch chỉ được import khi tạo embedder."""
from .pipeline import EMBED_MODEL, IndexConfig, index_result, search

__all__ = ["EMBED_MODEL", "IndexConfig", "index_result", "search"]
