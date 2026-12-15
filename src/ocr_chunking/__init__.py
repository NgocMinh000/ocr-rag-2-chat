"""Chuẩn hóa và chia chunk output OCR (policy ocr-chunk-v2) để embedding. Thuật toán nằm trong normalize.py."""
from .normalize import POLICY_VERSION, chunk_result, load_tokenizer, normalize_dir

__all__ = ["POLICY_VERSION", "chunk_result", "load_tokenizer", "normalize_dir"]
