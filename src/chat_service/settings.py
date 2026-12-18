"""Cấu hình chat từ biến môi trường (xem config/chat.env.example)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from service_common import bundle_root, env_int, env_path, env_url
from service_contracts import DEFAULT_PORTS


@dataclass(frozen=True)
class Settings:
    data: Path                                 # SQLite phiên và tin nhắn (bước 7)
    backend_url: str = f"http://127.0.0.1:{DEFAULT_PORTS['backend']}"
    qa_url: str = f"http://127.0.0.1:{DEFAULT_PORTS['qa']}"
    history_turns: int = 6                     # số lượt gần nhất gửi kèm câu hỏi sang qa

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(data=env_path("CHAT_DATA", bundle_root() / "var/chat"),
                   backend_url=env_url("CHAT_BACKEND_URL", cls.backend_url),
                   qa_url=env_url("CHAT_QA_URL", cls.qa_url),
                   history_turns=env_int("CHAT_HISTORY_TURNS", cls.history_turns, minimum=0))
