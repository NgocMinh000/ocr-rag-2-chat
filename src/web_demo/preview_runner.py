"""Bounded source preview in an isolated process, independent of OCR outputs."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


def docx_text(source: Path) -> dict:
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        rich_preview = (source.stat().st_size <= 32 * 1024 * 1024 and len(members) <= 10000
                        and sum(member.file_size for member in members) <= 64 * 1024 * 1024
                        and all(not member.flag_bits & 1 for member in members))
        info = archive.getinfo("word/document.xml")
        if info.file_size > 32 * 1024 * 1024:
            raise ValueError("DOCX XML quá lớn để xem trước.")
        xml = archive.read(info)
    if b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
        raise ValueError("DOCX XML không hợp lệ.")
    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    lines = []
    length = 0
    truncated = False
    for paragraph in root.findall(".//w:body//w:p", ns):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", ns))
        length += len(text)
        if length > 1_000_000:
            truncated = True
            break
        lines.append(text)
    return dict(kind="docx", text="\n\n".join(lines), truncated=truncated, rich_preview=rich_preview)


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".jp2", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def image_preview(source: Path, output: Path, page_number: int | None):
    """Single-page preview, upright like MinerU's images_bytes_to_pdf_bytes (EXIF transpose, first frame)."""
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 80_000_000
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened) or opened
        width, height = image.size
        if not (width > 0 and height > 0):
            raise ValueError("Kích thước ảnh không hợp lệ.")
        if page_number is None:
            output.write_text(json.dumps(dict(kind="pdf", source="image", pages=1, sizes=[[width, height]])), encoding="utf-8")
            return
        if page_number != 1:
            raise ValueError("Trang không tồn tại.")
        image = image.convert("RGB")
        image.thumbnail((1600, 1600))
        image.save(output, format="PNG")


def rotate_png(output: Path, rotate: int):
    """Turn a rendered page counter-clockwise by ``rotate`` degrees, as the engine did before OCR."""
    if not rotate:
        return
    if rotate not in (90, 180, 270):
        raise ValueError("Góc xoay không hợp lệ.")
    from PIL import Image
    with Image.open(output) as image:
        turned = image.rotate(rotate, expand=True)
    turned.save(output, format="PNG")


def preview(source: Path, output: Path, page_number: int | None, rotate: int = 0):
    if rotate and page_number is None:
        raise ValueError("--rotate chỉ dùng khi dựng một trang.")
    _preview(source, output, page_number)
    if page_number is not None:
        rotate_png(output, rotate)


def _preview(source: Path, output: Path, page_number: int | None):
    if source.suffix.lower() in IMAGE_SUFFIXES:
        image_preview(source, output, page_number)
        return
    if source.suffix == ".docx":
        output.write_text(json.dumps(docx_text(source), ensure_ascii=False), encoding="utf-8")
        return
    import pypdfium2 as pdfium
    document = pdfium.PdfDocument(source)
    try:
        count = len(document)
        if not 0 < count <= 200:
            raise ValueError("PDF phải có từ 1 đến 200 trang.")
        if page_number is None:
            sizes = []
            for index in range(count):
                page = document[index]
                try:
                    sizes.append(list(page.get_size()))
                finally:
                    page.close()
            output.write_text(json.dumps(dict(kind="pdf", pages=count, sizes=sizes)), encoding="utf-8")
            return
        if not 1 <= page_number <= count:
            raise ValueError("Trang không tồn tại.")
        page = document[page_number - 1]
        try:
            width, height = page.get_size()
            if not all(math.isfinite(n) and n > 0 for n in (width, height)):
                raise ValueError("Kích thước trang không hợp lệ.")
            if shutil.which("pdftoppm"):
                result = subprocess.run(["pdftoppm", "-f", str(page_number), "-l", str(page_number),
                                         "-singlefile", "-scale-to", "1600", "-png", str(source)],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=25, check=True)
                output.write_bytes(result.stdout)
            else:
                # Portable bundle fallback: no system Poppler installation required.
                bitmap = page.render(scale=1600 / max(width, height))
                try:
                    bitmap.to_pil().save(output, format="PNG")
                finally:
                    bitmap.close()
        finally:
            page.close()
    finally:
        document.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--page", type=int)
    parser.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
    args = parser.parse_args()
    preview(args.source, args.output, args.page, args.rotate)
