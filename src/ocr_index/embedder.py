"""BGE-M3 (BAAI/bge-m3) dense + sparse embedding, như FlagEmbedding BGEM3FlagModel nhưng chỉ dùng transformers.

- dense: hidden state của token đầu (CLS), chuẩn hóa L2 → 1024 chiều, so bằng cosine.
- sparse (lexical weights): relu(sparse_linear(hidden state)) cho từng token, gộp theo token id lấy max,
  bỏ các token đặc biệt (cls, eos, pad, unk). Điểm sparse = tích vô hướng của hai túi trọng số.

Nạp một lần rồi dùng lại; import torch/transformers chỉ khi khởi tạo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DIM = 1024
FILES = ("config.json", "pytorch_model.bin", "sparse_linear.pt", "tokenizer.json")


@dataclass
class Embedding:
    dense: list[float]
    sparse: dict[int, float]


class BGEM3Embedder:
    def __init__(self, model_dir: Path, *, device: str = "cuda:0", fp16: bool | None = None,
                 max_length: int = 512, batch_size: int = 32, threads: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        model_dir = Path(model_dir)
        missing = [name for name in FILES if not (model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"BGE-M3 thiếu {', '.join(missing)} trong {model_dir} (chạy bin/fetch-embedding-model.sh)")
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.device = torch.device(device)
        self.fp16 = self.device.type == "cuda" if fp16 is None else fp16
        dtype = torch.float16 if self.fp16 else torch.float32
        self.max_length, self.batch_size = max_length, batch_size
        from transformers.utils import logging as hf_logging
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # checkpoint có pooler mà ta bỏ (add_pooling_layer=False): cảnh báo vô hại
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModel.from_pretrained(model_dir, add_pooling_layer=False, dtype=dtype).to(self.device).eval()
        finally:
            hf_logging.set_verbosity(verbosity)
        self.sparse_linear = torch.nn.Linear(self.model.config.hidden_size, 1)
        self.sparse_linear.load_state_dict(torch.load(model_dir / "sparse_linear.pt", map_location="cpu", weights_only=True))
        self.sparse_linear = self.sparse_linear.to(self.device, dtype=dtype).eval()
        t = self.tokenizer
        self.unused = {i for i in (t.cls_token_id, t.eos_token_id, t.pad_token_id, t.unk_token_id) if i is not None}

    def encode(self, texts: list[str]) -> list[Embedding]:
        torch = self.torch
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # độ dài gần nhau trong một batch
        out: list[Embedding | None] = [None] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = self.tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt").to(self.device)
                hidden = self.model(**batch).last_hidden_state
                dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).cpu().tolist()
                weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float().cpu().tolist()
                ids = batch["input_ids"].cpu().tolist()
                for row, i in enumerate(idx):
                    lexical: dict[int, float] = {}
                    for token, weight in zip(ids[row], weights[row]):
                        if token in self.unused or weight <= 0:
                            continue
                        if weight > lexical.get(token, 0.0):
                            lexical[token] = weight
                    out[i] = Embedding(dense[row], lexical)
        return out  # type: ignore[return-value]

    def details(self) -> dict:
        return {"model": "BAAI/bge-m3", "device": str(self.device), "fp16": self.fp16, "max_length": self.max_length}
