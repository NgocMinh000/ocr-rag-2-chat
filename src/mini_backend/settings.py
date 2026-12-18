"""Cấu hình mini_backend từ biến môi trường (xem config/backend.env.example)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from service_common import bundle_root, env_int, env_path, env_url
from service_contracts import DEFAULT_PORTS


@dataclass(frozen=True)
class Settings:
    data: Path                     # SQLite (bước 6)
    files: Path                    # file gốc người dùng upload (thay MinIO); phải nằm trong OCR_ENGINE_SERVER_FILE_ROOTS
    ocr_url: str = f"http://127.0.0.1:{DEFAULT_PORTS['ocr']}"
    max_bytes: int = 250 * 1024 * 1024
    poll_seconds: int = 2

    @classmethod
    def from_env(cls) -> "Settings":
        root = bundle_root()
        return cls(data=env_path("BACKEND_DATA", root / "var/backend"),
                   files=env_path("BACKEND_FILES", root / "var/files"),
                   ocr_url=env_url("BACKEND_OCR_URL", cls.ocr_url),
                   max_bytes=env_int("BACKEND_MAX_BYTES", cls.max_bytes),
                   poll_seconds=env_int("BACKEND_POLL_SECONDS", cls.poll_seconds))
