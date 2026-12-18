"""Rerank cặp (câu hỏi, đoạn) bằng BAAI/bge-reranker-v2-m3 (cross-encoder XLM-RoBERTa, 1 logit).

Điểm = sigmoid(logit) trong 0..1, như FlagReranker(normalize=True). Nạp một lần rồi dùng lại; torch chỉ được
import khi khởi tạo. V100 không có BF16: GPU chạy fp16, CPU chạy fp32.
"""
from __future__ import annotations

from pathlib import Path

FILES = ("config.json", "model.safetensors", "tokenizer.json")
MODEL = "BAAI/bge-reranker-v2-m3@953dc6f"


class Reranker:
    def __init__(self, model_dir: Path, *, device: str = "cuda:0", max_length: int = 512, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        missing = [name for name in FILES if not (model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"bge-reranker-v2-m3 thiếu {', '.join(missing)} trong {model_dir} "
                                    "(chạy bin/fetch-reranker-model.sh)")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"QA_RERANK_DEVICE={device} nhưng không có CUDA; đặt QA_RERANK_DEVICE=cpu")
        self.torch = torch
        self.device = torch.device(device)
        self.fp16 = self.device.type == "cuda"
        self.max_length, self.batch_size = max_length, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, dtype=torch.float16 if self.fp16 else torch.float32).to(self.device).eval()

    def score(self, query: str, texts: list[str]) -> list[float]:
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # độ dài gần nhau trong một batch
        out = [0.0] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = self.tokenizer([query] * len(idx), [texts[i] for i in idx], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt").to(self.device)
                logits = self.model(**batch).logits.view(-1).float()
                for i, value in zip(idx, torch.sigmoid(logits).cpu().tolist()):
                    out[i] = value
        return out

    def details(self) -> dict:
        return {"model": MODEL, "device": str(self.device), "fp16": self.fp16, "max_length": self.max_length}
