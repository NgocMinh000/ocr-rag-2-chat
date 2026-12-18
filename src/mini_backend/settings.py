"""Cấu hình mini_backend từ biến môi trường (xem config/backend.env.example)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from service_common import bundle_root, env_float, env_int, env_path, env_url
from service_contracts import DEFAULT_PORTS


@dataclass(frozen=True)
class Settings:
    data: Path                     # SQLite (bước 6)
    files: Path                    # file gốc người dùng upload (thay MinIO); phải nằm trong OCR_ENGINE_SERVER_FILE_ROOTS
    ocr_url: str = f"http://127.0.0.1:{DEFAULT_PORTS['ocr']}"
    max_bytes: int = 250 * 1024 * 1024
    poll_seconds: float = 2
    # Gửi sang Service 1 lỗi tạm (chưa ready, hàng đợi đầy, mất kết nối) quá số lần này → failed. Giãn cách 2, 4, 8,
    # 16, 32, 60, 60… s: 8 lần ≈ 3 phút, đủ cho Service 1 warm-up GPU (~1 phút) sau khi khởi động.
    submit_attempts: int = 8
    retry_base_seconds: float = 2
    retry_max_seconds: float = 60
    ocr_timeout: float = 30                  # mỗi lời gọi Service 1 (from-server đọc cả file ở phía Service 1)

    @classmethod
    def from_env(cls) -> "Settings":
        root = bundle_root()
        return cls(data=env_path("BACKEND_DATA", root / "var/backend"),
                   files=env_path("BACKEND_FILES", root / "var/files"),
                   ocr_url=env_url("BACKEND_OCR_URL", cls.ocr_url),
                   max_bytes=env_int("BACKEND_MAX_BYTES", cls.max_bytes),
                   poll_seconds=env_float("BACKEND_POLL_SECONDS", cls.poll_seconds),
                   submit_attempts=env_int("BACKEND_SUBMIT_ATTEMPTS", cls.submit_attempts))
