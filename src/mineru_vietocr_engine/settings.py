"""Serving configuration; importing this module never imports Torch/MinerU."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    bundle: Path
    data: Path
    device: str = "cuda:0"
    batch_size: int = 64
    window_size: int = 16
    max_pending: int = 32
    max_bytes: int = 250 * 1024 * 1024
    max_pages: int = 200
    max_pixels: int = 80_000_000
    job_timeout: int = 3600
    startup_timeout: int = 300
    allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")
    public_origin: str = ""
    # Server-side folders the web UI may browse and submit from (empty = feature off).
    server_file_roots: tuple[Path, ...] = ()
    # Detect pages turned 90/180/270 degrees and fix them before OCR (default for jobs without auto_rotate).
    auto_rotate: bool = True
    auto_rotate_min_conf: float = 0.6
    auto_rotate_min_margin: float = 0.3
    # Flatten curved page photos after auto-rotate, before OCR (default for jobs without dewarp). CPU/onnxruntime.
    dewarp: bool = True
    dewarp_threads: int = 4
    # Embed chunks (BGE-M3 dense + sparse) into Qdrant after each completed job (default for jobs without index).
    index: bool = True
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "ocr_chunks"
    embed_batch_size: int = 32
    # POST /v1/search in the API process (BGE-M3 on CPU, ~2.2 GB RAM). Turn off when the qa service does retrieval.
    search: bool = True
    # Query embedding runs on CPU in the API process so search works while the GPU is busy with OCR.
    search_threads: int = 4

    def index_config(self):
        from ocr_index import IndexConfig
        return IndexConfig(model_dir=Path(os.getenv("OCR_ENGINE_EMBED_MODEL") or self.bundle / "models/bge-m3"),
                           qdrant_url=self.qdrant_url, collection=self.qdrant_collection, batch_size=self.embed_batch_size)

    def __post_init__(self):
        if not self.device.startswith("cuda"):
            raise ValueError("Serving requires an NVIDIA CUDA GPU")
        for field in ("batch_size", "window_size", "dewarp_threads", "embed_batch_size", "search_threads", "max_pending", "max_bytes", "max_pages", "max_pixels", "job_timeout", "startup_timeout"):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")
        if not self.allowed_hosts:
            raise ValueError("Set OCR_ENGINE_ALLOWED_HOSTS to the server hostname/IP")
        if self.public_origin:
            origin = urlsplit(self.public_origin)
            if origin.scheme not in {"http", "https"} or not origin.netloc or origin.path or origin.query or origin.fragment or origin.username:
                raise ValueError("OCR_ENGINE_PUBLIC_ORIGIN must be an exact http(s) origin without path")
        if not 0 < self.auto_rotate_min_conf <= 1 or not 0 <= self.auto_rotate_min_margin <= 1:
            raise ValueError("OCR_ENGINE_AUTO_ROTATE_MIN_CONF must be in (0,1] and OCR_ENGINE_AUTO_ROTATE_MIN_MARGIN in [0,1]")
        roots = []
        for root in self.server_file_roots:
            root = Path(root)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError(f"OCR_ENGINE_SERVER_FILE_ROOTS entry must be an existing absolute directory: {root}")
            roots.append(root.resolve())
        object.__setattr__(self, "server_file_roots", tuple(dict.fromkeys(roots)))

    @classmethod
    def from_env(cls):
        return cls(
            bundle=Path(os.getenv("OCR_ENGINE_BUNDLE", ".")).resolve(),
            data=Path(os.getenv("OCR_ENGINE_DATA", "./var/engine-data")).resolve(),
            device=os.getenv("OCR_ENGINE_DEVICE", "cuda:0"),
            batch_size=int(os.getenv("OCR_ENGINE_BATCH_SIZE", "64")),
            window_size=int(os.getenv("OCR_ENGINE_WINDOW_SIZE", "16")),
            max_pending=int(os.getenv("OCR_ENGINE_MAX_PENDING", "32")),
            job_timeout=int(os.getenv("OCR_ENGINE_JOB_TIMEOUT", "3600")),
            startup_timeout=int(os.getenv("OCR_ENGINE_STARTUP_TIMEOUT", "300")),
            allowed_hosts=tuple(s.strip() for s in os.getenv("OCR_ENGINE_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(",") if s.strip()),
            public_origin=os.getenv("OCR_ENGINE_PUBLIC_ORIGIN", ""),
            server_file_roots=tuple(Path(s.strip()) for s in os.getenv("OCR_ENGINE_SERVER_FILE_ROOTS", "").split(os.pathsep) if s.strip()),
            auto_rotate=parse_switch(os.getenv("OCR_ENGINE_AUTO_ROTATE", "on"), "OCR_ENGINE_AUTO_ROTATE"),
            auto_rotate_min_conf=float(os.getenv("OCR_ENGINE_AUTO_ROTATE_MIN_CONF", "0.6")),
            auto_rotate_min_margin=float(os.getenv("OCR_ENGINE_AUTO_ROTATE_MIN_MARGIN", "0.3")),
            dewarp=parse_switch(os.getenv("OCR_ENGINE_DEWARP", "on"), "OCR_ENGINE_DEWARP"),
            dewarp_threads=int(os.getenv("OCR_ENGINE_DEWARP_THREADS", "4")),
            index=parse_switch(os.getenv("OCR_ENGINE_INDEX", "on"), "OCR_ENGINE_INDEX"),
            qdrant_url=os.getenv("OCR_ENGINE_QDRANT_URL", "http://127.0.0.1:6333"),
            qdrant_collection=os.getenv("OCR_ENGINE_QDRANT_COLLECTION", "ocr_chunks"),
            embed_batch_size=int(os.getenv("OCR_ENGINE_EMBED_BATCH_SIZE", "32")),
            search=parse_switch(os.getenv("OCR_ENGINE_SEARCH", "on"), "OCR_ENGINE_SEARCH"),
            search_threads=int(os.getenv("OCR_ENGINE_SEARCH_THREADS", "4")),
        )


def parse_switch(value: str, name: str = "value") -> bool:
    normalized = value.strip().lower()
    if normalized in {"on", "true", "1", "yes"}:
        return True
    if normalized in {"off", "false", "0", "no"}:
        return False
    raise ValueError(f"{name} must be on or off")
