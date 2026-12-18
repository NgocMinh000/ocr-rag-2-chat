"""Lưu file gốc người dùng upload trên đĩa (thay MinIO trong giai đoạn demo).

Bố cục: `{root}/{document_id}{suffix}`, file đang nhận ở `{root}/tmp/`. Tên file người dùng không bao giờ thành
đường dẫn; đổi tên atomic sau khi fsync nên Service 1 (đọc qua from-server) không thấy file dở.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

SAFE_ID = set("0123456789abcdef")


class TooLarge(Exception):
    pass


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Incoming:
    """Một file đang nhận: ghi từng khúc, tính sha256 và kích thước, chặn quá `max_bytes`."""

    def __init__(self, path: Path, max_bytes: int):
        self.path, self.max_bytes = path, max_bytes
        self.size, self._hash = 0, hashlib.sha256()
        self._stream = open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")

    def write(self, data: bytes) -> None:
        self.size += len(data)
        if self.size > self.max_bytes:
            raise TooLarge(f"File vượt {self.max_bytes} byte")
        self._stream.write(data)
        self._hash.update(data)

    def finish(self) -> str:
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        return self._hash.hexdigest()

    def discard(self) -> None:
        if not self._stream.closed:
            self._stream.close()
        self.path.unlink(missing_ok=True)


class FileStorage:
    def __init__(self, root: Path, max_bytes: int):
        self.root, self.max_bytes = Path(root).resolve(), max_bytes
        self.tmp = self.root / "tmp"

    def prepare(self) -> int:
        """Tạo thư mục; xóa file dở còn lại từ lần chạy trước. Trả số file dở đã xóa."""
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.tmp.mkdir(mode=0o700, exist_ok=True)
        stale = list(self.tmp.glob("*.part"))
        for path in stale:
            path.unlink(missing_ok=True)
        return len(stale)

    def incoming(self) -> Incoming:
        return Incoming(self.tmp / f"{uuid.uuid4().hex}.part", self.max_bytes)

    def path(self, document_id: str, suffix: str) -> Path:
        if not document_id or set(document_id) - SAFE_ID or not suffix.startswith(".") or "/" in suffix:
            raise ValueError("document_id/suffix không hợp lệ")
        return self.root / f"{document_id}{suffix}"

    def commit(self, incoming: Incoming, document_id: str, suffix: str) -> Path:
        target = self.path(document_id, suffix)
        os.replace(incoming.path, target)
        _fsync_dir(self.root)
        return target

    def delete(self, document_id: str, suffix: str) -> None:
        self.path(document_id, suffix).unlink(missing_ok=True)

    def writable(self) -> bool:
        return self.tmp.is_dir() and os.access(self.tmp, os.W_OK) and os.access(self.root, os.W_OK)
