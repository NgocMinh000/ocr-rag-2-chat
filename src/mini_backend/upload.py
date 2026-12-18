"""Nhận upload multipart/form-data theo luồng: ghi thẳng vào `{files}/tmp`, tính sha256 và chặn kích thước khi
đang nhận (không qua file tạm của Starlette, không giữ cả file trong RAM)."""
from __future__ import annotations

import asyncio
import re
import unicodedata
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import unquote

from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import ClientDisconnect, Request

from .storage import FileStorage, Incoming, TooLarge

MAX_FILENAME = 240  # giới hạn của Service 1
_FILENAME_STAR = re.compile(rb"filename\*\s*=\s*([^;]+)", re.IGNORECASE)


class UploadError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


@dataclass
class Received:
    filename: str
    suffix: str
    size: int
    sha256: str
    incoming: Incoming


def clean_filename(raw: str) -> str:
    """Tên hiển thị an toàn: bỏ đường dẫn, ký tự điều khiển; chuẩn NFC; cắt giữ đuôi. Không dùng làm đường dẫn."""
    name = PureWindowsPath(PurePosixPath(raw).name).name
    name = "".join(c for c in unicodedata.normalize("NFC", name) if unicodedata.category(c)[0] != "C").strip(" .")
    if len(name) > MAX_FILENAME:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: MAX_FILENAME - len(ext) - 1] + "." + ext) if dot and len(ext) < 16 else name[:MAX_FILENAME]
    return name


def _disposition_filename(header: bytes, options: dict[bytes, bytes]) -> str | None:
    star = _FILENAME_STAR.search(header)
    if star:  # RFC 5987: filename*=UTF-8''Quy%20ch%E1%BA%BF.pdf (parse_options_header bỏ qua dạng này)
        charset, _, value = star.group(1).strip().strip(b'"').decode("latin-1").partition("''")
        try:
            return unquote(value or charset, encoding=(charset if value else "utf-8") or "utf-8", errors="strict")
        except (LookupError, UnicodeDecodeError):
            pass
    raw = options.get(b"filename")
    if raw is None:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


async def receive_file(request: Request, storage: FileStorage, suffixes: frozenset[str], *, field: str = "file") -> Received:
    """Đọc trường `field` của form. Lỗi → UploadError (400/413/415); file dở đã được xóa."""
    content_type, params = parse_options_header(request.headers.get("content-type", ""))
    boundary = params.get(b"boundary")
    if content_type != b"multipart/form-data" or not boundary:
        raise UploadError(400, f"Cần multipart/form-data có trường '{field}'")
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > storage.max_bytes + 1024 * 1024:
        raise UploadError(413, f"File vượt giới hạn {storage.max_bytes} byte")

    state: dict = {"headers": {}, "field": b"", "value": b"", "target": False, "file": None, "filename": None}

    def on_part_begin():
        state.update(headers={}, field=b"", value=b"", target=False)

    def on_header_field(data, start, end):
        state["field"] += data[start:end]

    def on_header_value(data, start, end):
        state["value"] += data[start:end]

    def on_header_end():
        state["headers"][state["field"].lower()] = state["value"]
        state.update(field=b"", value=b"")

    def on_headers_finished():
        header = state["headers"].get(b"content-disposition", b"")
        _, options = parse_options_header(header)
        if options.get(b"name") != field.encode() or state["file"] is not None:
            return  # trường khác hoặc file thứ hai: bỏ qua
        raw = _disposition_filename(header, options)
        if raw is None:
            raise UploadError(400, f"Trường '{field}' phải là file")
        filename = clean_filename(raw)
        suffix = PurePosixPath(filename).suffix.lower()
        if not filename or not suffix:
            raise UploadError(400, "Tên file không hợp lệ hoặc không có đuôi")
        if suffix not in suffixes:
            raise UploadError(415, f"Không hỗ trợ đuôi {suffix}; hỗ trợ: {' '.join(sorted(suffixes))}")
        state.update(target=True, file=storage.incoming(), filename=filename)

    def on_part_data(data, start, end):
        if state["target"]:
            state["file"].write(data[start:end])

    def on_part_end():
        state["target"] = False

    parser = MultipartParser(boundary, dict(on_part_begin=on_part_begin, on_header_field=on_header_field,
                                            on_header_value=on_header_value, on_header_end=on_header_end,
                                            on_headers_finished=on_headers_finished, on_part_data=on_part_data,
                                            on_part_end=on_part_end))
    try:
        async for chunk in request.stream():
            parser.write(chunk)
        parser.finalize()
        incoming: Incoming | None = state["file"]
        if incoming is None:
            raise UploadError(400, f"Thiếu trường file '{field}'")
        if incoming.size == 0:
            raise UploadError(400, "File rỗng")
        sha256 = await asyncio.to_thread(incoming.finish)
    except BaseException as exc:
        if state["file"] is not None:
            state["file"].discard()
        if isinstance(exc, TooLarge):
            raise UploadError(413, f"File vượt giới hạn {storage.max_bytes} byte") from None
        if isinstance(exc, ClientDisconnect):
            raise UploadError(400, "Client ngắt kết nối khi đang upload") from None
        if isinstance(exc, (UploadError, asyncio.CancelledError)):
            raise
        if isinstance(exc, Exception):
            raise UploadError(400, f"Form multipart lỗi: {type(exc).__name__}") from None
        raise
    return Received(state["filename"], PurePosixPath(state["filename"]).suffix.lower(), incoming.size, sha256, incoming)
