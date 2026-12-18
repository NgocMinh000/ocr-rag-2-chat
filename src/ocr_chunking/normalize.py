"""Chuẩn hóa output MinerU+VietOCR thành markdown sạch và embedding units (chunk) để đưa vào vector store.

Bản duy nhất của thuật toán: CLI (`python -m ocr_chunking`), server (`/api/jobs/{id}/chunks`, qua
chunk_result()) và công cụ đánh giá trong tools/eval đều dùng module này.

Đầu vào: một thư mục output của engine (content_list.json, manifest.json, debug/middle.json nếu có).
Đầu ra (trong --out/<tên thư mục>):
  document.normalized.md  markdown đã làm sạch, theo thứ tự đọc
  units.jsonl             mỗi dòng một embedding unit (schema: xem README.md)
  report.json             thống kê chuẩn hóa

Đếm token bằng tokenizer BGE-M3 (thư viện `tokenizers`, file tokenizer.json lấy từ --tokenizer,
biến môi trường NORMALIZE_TOKENIZER hoặc cache HuggingFace). Thiếu tokenizer thì ước lượng
số từ × 1.6 và ghi rõ trong report.json.
"""
from __future__ import annotations

import argparse
import functools
import os
import hashlib
import html
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

POLICY_VERSION = "ocr-chunk-v2"

# Ngân sách tính bằng token BGE-M3 (không tính <s></s>). TOKENS_PER_WORD chỉ dùng khi thiếu tokenizer.
TOKENS_PER_WORD = 1.6
MAX_TOKENS = 380
MIN_TOKENS = 40
TABLE_MAX_TOKENS = 380

FURNITURE = {"header", "footer", "page_number", "page_footnote"}

# --------------------------------------------------------------------------- text


_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_SPACE_LIKE = re.compile(r"[  -   　\t]")
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
_LATEX_SPAN = re.compile(r"(\$\$.+?\$\$|\$[^$]+\$)", re.DOTALL)


_TOKENIZER = None
TOKEN_COUNTER = "estimate(words*1.6)"


def _find_tokenizer() -> Path | None:
    env = os.environ.get("NORMALIZE_TOKENIZER")
    if env:
        return Path(env)
    # models/bge-m3 của repo (bin/fetch-embedding-model.sh), rồi tới cache Hugging Face.
    for base in filter(None, (os.environ.get("OCR_ENGINE_BUNDLE"), Path(__file__).resolve().parents[2])):
        local = Path(base) / "models/bge-m3/tokenizer.json"
        if local.is_file():
            return local
    roots = [os.environ.get("HF_HUB_CACHE"),
             os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None,
             os.path.expanduser("~/.cache/huggingface/hub")]
    for r in filter(None, roots):
        hits = sorted(Path(r).glob("models--BAAI--bge-m3/snapshots/*/tokenizer.json"))
        if hits:
            return hits[-1]
    return None


def load_tokenizer(path: Path | None) -> None:
    """Nạp tokenizer BGE-M3; không được thì giữ ước lượng."""
    global _TOKENIZER, TOKEN_COUNTER
    path = path or _find_tokenizer()
    if not path or not path.exists():
        print("cảnh báo: không thấy tokenizer.json của BGE-M3, dùng ước lượng số từ × 1.6", file=sys.stderr)
        return
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("cảnh báo: thiếu thư viện tokenizers, dùng ước lượng số từ × 1.6", file=sys.stderr)
        return
    _TOKENIZER = Tokenizer.from_file(str(path))
    TOKEN_COUNTER = f"bge-m3:{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"  # cùng file → cùng nhãn
    est_tokens.cache_clear()


@functools.lru_cache(maxsize=65536)
def est_tokens(text: str) -> int:
    """Số token của text (BGE-M3 nếu đã nạp tokenizer, không tính token đặc biệt)."""
    if _TOKENIZER is not None:
        return len(_TOKENIZER.encode(text, add_special_tokens=False).ids)
    return int(len(text.split()) * TOKENS_PER_WORD + 0.999)


# Dấu thanh với vần oa/oe/uy mở (không phụ âm cuối): đưa về kiểu truyền thống hòa/khỏe/thúy
# (giống underthesea.text_normalize). NFC không gộp được "hoà" và "hòa".
_TONES = {"\u0300", "\u0301", "\u0309", "\u0303", "\u0323"}
_TONE_FIX = re.compile(r"([qQ]?)([oOuU])([^\W\d_])(?![^\W\d_])")


def _fix_tone_placement(s: str) -> str:
    def sub(m: re.Match) -> str:
        q, v1, v2 = m.groups()
        d2 = unicodedata.normalize("NFD", v2)
        base2 = "".join(c for c in d2 if c not in _TONES)
        tone = [c for c in d2 if c in _TONES]
        pair = (v1 + base2).lower()
        if not tone or pair not in ("oa", "oe", "uy") or (q and pair == "uy"):
            return m.group(0)  # "quý": u thuộc phụ âm qu, dấu luôn ở y
        return q + unicodedata.normalize("NFC", v1 + tone[0]) + base2
    return _TONE_FIX.sub(sub, s)


def compact_latex(expr: str) -> str:
    """'\\frac { \\pi } { 2 }' -> '\\frac{\\pi}{2}'; bỏ \\left/\\right, gộp khoảng trắng."""
    s = re.sub(r"\\(left|right)(?=[\\()\[\]{}|.])", "", expr)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*([{}^_])\s*", r"\1", s)
    s = re.sub(r"\s*([()\[\],;=+])\s*", r"\1", s)
    return s


def _clean_plain(s: str) -> str:
    s = _MD_ESCAPE.sub(r"\1", s)
    # Ngắt dòng cứng của markdown ('  \n') và xuống dòng trong khối: nối thành một đoạn.
    s = re.sub(r"[ ]*\n[ ]*", " ", s)
    s = re.sub(r" {2,}", " ", s)
    # Khoảng trắng trước dấu câu đóng; sau dấu mở.
    s = re.sub(r" +([,.;:!?%)\]}])(?=\s|$)", r"\1", s)
    s = re.sub(r"([(\[{]) +", r"\1", s)
    return _fix_tone_placement(s)


def clean_text(raw: str) -> str:
    """Chuẩn hóa văn bản OCR. Giữ nguyên LaTeX (chỉ nén khoảng trắng)."""
    if not raw:
        return ""
    s = unicodedata.normalize("NFC", raw).translate(_ZERO_WIDTH)
    s = _SPACE_LIKE.sub(" ", s)
    s = "".join(ch for ch in s if ch == "\n" or unicodedata.category(ch)[0] != "C")
    parts = _LATEX_SPAN.split(s)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            inner = part.strip("$")
            out.append(f"${compact_latex(inner)}$")
        else:
            out.append(_clean_plain(part))
    s = "".join(out)
    s = re.sub(r" {2,}", " ", s)
    return s.strip()


# ---------------------------------------------------------------- quality signal

_VN_SYLLABLE = re.compile(
    r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
    r"[aeiouy]{1,3}(ng|nh|ch|[cmnpt])?$"
)


def _strip_marks(word: str) -> str:
    base = unicodedata.normalize("NFD", word.lower()).replace("đ", "d")
    return "".join(ch for ch in base if not unicodedata.combining(ch)).replace("đ", "d")


# Từ chức năng tiếng Anh: đoạn tiếng Anh thật (abstract, tài liệu tham khảo) có nhiều, chuỗi rác OCR thì không.
_EN_FUNCTION = frozenset("the of and in to a an is are was were for with on by as from that at or be this which".split())


def quality(text: str) -> dict[str, Any]:
    plain = _LATEX_SPAN.sub(" ", text)
    words = re.findall(r"[^\W\d_]+", plain)
    valid = sum(1 for w in words if _VN_SYLLABLE.match(_strip_marks(w)))
    en = sum(1 for w in words if w.lower() in _EN_FUNCTION)
    ratio = valid / len(words) if words else None
    lang = None if not words else "vi" if ratio >= 0.5 else "en" if en / len(words) >= 0.08 else "unknown"
    return {
        "words": len(words),
        "lang": lang,
        "vnSyllableRatio": round(ratio, 3) if words else None,
        "unknownChars": len(re.findall(r"(?<=\s)\?(?=\s)|(?<=\w)\?(?=\w)|\[\?", plain)),
    }


# ------------------------------------------------------------------------- table


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._span = (1, 1)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            def num(k):
                try:
                    return max(1, int(a.get(k) or 1))
                except ValueError:
                    return 1
            self._cell = []
            self._span = (num("rowspan"), num("colspan"))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(("".join(self._cell), *self._span))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def table_grid(table_html: str) -> list[list[str]]:
    p = _TableParser()
    p.feed(table_html or "")
    grid: list[list[str | None]] = []
    for r, row in enumerate(p.rows):
        while len(grid) <= r:
            grid.append([])
        c = 0
        for text, rs, cs in row:
            while c < len(grid[r]) and grid[r][c] is not None:
                c += 1
            val = clean_text(html.unescape(text))
            for dr in range(rs):
                while len(grid) <= r + dr:
                    grid.append([])
                target = grid[r + dr]
                while len(target) < c + cs:
                    target.append(None)
                for dc in range(cs):
                    # Ô gộp ngang: chỉ ghi giá trị ở cột đầu để không nhân bản text.
                    target[c + dc] = val if dc == 0 else ""
            c += cs
    width = max((len(r) for r in grid), default=0)
    return [[(x or "") for x in r] + [""] * (width - len(r)) for r in grid if any(r)]


def _is_header_row(row: list[str]) -> bool:
    cells = [c for c in row if c]
    if len(cells) < 2:
        return False
    numeric = sum(1 for c in cells if re.fullmatch(r"[\d.,%\s\-–()]+", c))
    return numeric / len(cells) < 0.5


def table_row_texts(grid: list[list[str]]) -> tuple[list[str], list[str]]:
    if not grid:
        return [], []
    ncols = max(len(r) for r in grid)
    if len(grid) <= 3 and ncols >= 2 * len(grid):
        # Bảng ngang (bảng biến thiên, bảng giá trị): cột đầu là nhãn của mỗi hàng.
        return [], [f"{r[0]}: " + " | ".join(v for v in r[1:] if v) if r[0] else " | ".join(v for v in r if v)
                    for r in grid if any(r)]
    header = grid[0] if len(grid) > 1 and _is_header_row(grid[0]) else []
    body = grid[1:] if header else grid
    rows = []
    for row in body:
        if header:
            pairs = [f"{h}: {v}" if h else v for h, v in zip(header, row) if v]
            rows.append("; ".join(pairs))
        else:
            rows.append(" | ".join(v for v in row if v))
    return header, [r for r in rows if r.strip()]


def table_markdown(grid: list[list[str]]) -> str:
    if not grid:
        return ""
    esc = lambda c: c.replace("|", "\\|")
    head = grid[0]
    lines = ["| " + " | ".join(esc(c) for c in head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in grid[1:]]
    return "\n".join(lines)


# ------------------------------------------------------------------------ blocks


@dataclass
class Block:
    index: int
    kind: str
    page: int
    bbox: list[float]
    text: str
    raw: str
    level: int = 0
    grid: list[list[str]] | None = None
    caption: str = ""
    section: list[str] = field(default_factory=list)
    # Khối rỗng mà MinerU đã nối chữ vào khối này (đoạn chạy sang cột/trang khác): (index, bbox).
    cont: list[tuple[int, list[float]]] = field(default_factory=list)


def _join(parts) -> str:
    return " ".join(clean_text(p) for p in parts if p and clean_text(p))


def load_blocks(items: list[dict[str, Any]]) -> list[Block]:
    blocks: list[Block] = []
    section: list[tuple[int, str]] = []
    for i, it in enumerate(items):
        t = it.get("type", "text")
        page = int(it.get("page_idx", 0))
        bbox = [float(v) for v in it.get("bbox") or [0, 0, 0, 0]]
        if t == "text" and it.get("text_level"):
            title = clean_text(it.get("text", ""))
            num = re.match(r"^(\d+(?:\.\d+)*)\.?\s", title)
            level = len(num.group(1).split(".")) if num else int(it["text_level"])
            section = [s for s in section if s[0] < level] + [(level, title)]
            b = Block(i, "title", page, bbox, title, it.get("text", ""), level=level)
        elif t in ("text", "list", "ref_text"):
            raw = it.get("text") or "\n".join(it.get("list_items") or [])
            b = Block(i, "text", page, bbox, clean_text(raw), raw)
            if not b.text and t == "text":
                # MinerU nối đoạn văn chạy sang cột sau vào khối trước và để lại khối rỗng giữ bbox.
                prev = next((x for x in reversed(blocks) if x.kind not in FURNITURE), None)
                if prev is not None and prev.kind == "text" and prev.text:
                    prev.cont.append((i, bbox))
        elif t == "equation":
            raw = it.get("text", "")
            inner = raw.strip().strip("$").strip()
            b = Block(i, "equation", page, bbox, f"$${compact_latex(inner)}$$" if inner else "", raw)
        elif t == "table":
            grid = table_grid(it.get("table_body", ""))
            cap = _join(it.get("table_caption") or [])
            foot = _join(it.get("table_footnote") or [])
            b = Block(i, "table", page, bbox, foot, it.get("table_body", ""), grid=grid, caption=cap)
        elif t in ("image", "chart"):
            cap = _join(it.get(f"{t}_caption") or [])
            foot = _join(it.get(f"{t}_footnote") or [])
            content = clean_text(it.get("content") or "")
            text = " ".join(x for x in (cap, content, foot) if x)
            b = Block(i, f"{t}_caption", page, bbox, text, json.dumps(
                {k: it.get(k) for k in it if k.endswith(("caption", "footnote")) or k == "content"},
                ensure_ascii=False), caption=cap)
        elif t in FURNITURE:
            b = Block(i, t, page, bbox, clean_text(it.get("text", "")), it.get("text", ""))
        else:
            raw = it.get("text") or ""
            b = Block(i, t, page, bbox, clean_text(raw), raw)
        b.section = [s[1] for s in section if not (b.kind == "title" and s[1] == b.text and s is section[-1])]
        blocks.append(b)
    return blocks


# ------------------------------------------------------------------------- units


def _union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _same_column(a: list[float], b: list[float]) -> bool:
    """Hai block chồng nhau theo phương ngang >= 50% bề rộng block hẹp hơn."""
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    narrow = min(a[2] - a[0], b[2] - b[0])
    return narrow > 0 and overlap >= 0.5 * narrow


def _split_sentences(text: str) -> list[str]:
    # Không cắt sau số thứ tự/viết tắt ('3.1.', 'TP.') hay số thập phân.
    parts = re.split(r"(?<=[.!?;])\s+(?=[\"“(\[]?[A-ZĐÀ-Ỹ0-9])", text)
    out: list[str] = []
    for p in parts:
        if out and (re.search(r"(^|\s)(\d+(\.\d+)+\.|\d{1,2}\.|[A-ZĐ][A-Za-zđ]?\.)$", out[-1]) or est_tokens(p) < 4):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def _pack(pieces: list[str], budget: int, overlap: int = 1, sep: str = " ") -> list[str]:
    chunks: list[list[str]] = []
    cur: list[str] = []
    for piece in pieces:
        words = piece.split()
        if est_tokens(piece) > budget:  # câu quá dài: cắt theo từ, mỗi mảnh vừa ngân sách
            sub, acc = [], []
            for w in words:
                if acc and est_tokens(" ".join(acc + [w])) > budget:
                    sub.append(" ".join(acc))
                    acc = []
                acc.append(w)
            if acc:
                sub.append(" ".join(acc))
        else:
            sub = [piece]
        for s in sub:
            if cur and est_tokens(" ".join(cur + [s])) > budget:
                chunks.append(cur)
                cur = cur[-overlap:] if overlap and est_tokens(" ".join(cur[-overlap:] + [s])) <= budget else []
            cur.append(s)
    if cur:
        chunks.append(cur)
    return [sep.join(c) for c in chunks]


@dataclass
class Draft:
    kind: str
    page: int
    blocks: list[Block]
    text: str
    section: list[str]
    chunk_index: int = 0
    chunk_count: int = 1


def build_drafts(blocks: list[Block]) -> tuple[list[Draft], list[Block]]:
    furniture = [b for b in blocks if b.kind in FURNITURE]
    content = [b for b in blocks if b.kind not in FURNITURE and (b.text or b.grid or b.kind == "title")]

    # 1) Mỗi block nội dung -> một hoặc nhiều draft.
    drafts: list[Draft] = []
    for b in content:
        if b.kind == "table":
            header, rows = table_row_texts(b.grid or [])
            prefix = b.caption or (f"Bảng – {b.section[-1]}" if b.section else "Bảng")
            chunks = _pack(rows, TABLE_MAX_TOKENS - est_tokens(prefix), overlap=0, sep="\n") if rows else []
            if b.text:  # footnote của bảng
                chunks = chunks + [b.text] if chunks else [b.text]
            n = len(chunks)
            for k, c in enumerate(chunks):
                drafts.append(Draft("table", b.page, [b], f"{prefix}\n{c}", b.section, k, n))
            if not chunks and b.caption:
                drafts.append(Draft("table", b.page, [b], b.caption, b.section))
        elif b.kind == "title":
            drafts.append(Draft("title", b.page, [b], b.text, b.section))
        else:
            pieces = _split_sentences(b.text) if est_tokens(b.text) > MAX_TOKENS else [b.text]
            chunks = _pack(pieces, MAX_TOKENS) if len(pieces) > 1 or est_tokens(b.text) > MAX_TOKENS else [b.text]
            for k, c in enumerate(chunks):
                drafts.append(Draft(b.kind, b.page, [b], c, b.section, k, len(chunks)))

    # 2) Gắn tiêu đề vào khối ngay sau nó (cùng trang, đủ ngân sách).
    merged: list[Draft] = []
    i = 0
    while i < len(drafts):
        d = drafts[i]
        if d.kind == "title":
            titles = [d]
            while i + 1 < len(drafts) and drafts[i + 1].kind == "title" and drafts[i + 1].page == d.page:
                i += 1
                titles.append(drafts[i])
            nxt = drafts[i + 1] if i + 1 < len(drafts) else None
            head = "\n".join(t.text for t in titles)
            if nxt and nxt.kind != "title" and nxt.page == d.page and nxt.chunk_index == 0 \
                    and est_tokens(head + " " + nxt.text) <= MAX_TOKENS + 40:
                nxt.text = head + "\n" + nxt.text
                nxt.blocks = [b for t in titles for b in t.blocks] + nxt.blocks
                i += 1
                merged.append(nxt)
            else:
                merged.append(Draft("title", d.page, [b for t in titles for b in t.blocks], head, d.section))
        else:
            merged.append(d)
        i += 1

    # 3) Gộp khối quá ngắn (không phải bảng) với khối liền kề cùng trang.
    out: list[Draft] = []
    for d in merged:
        prev = out[-1] if out else None
        can_merge = (
            prev is not None and prev.page == d.page
            and prev.kind != "table" and d.kind != "table"
            and prev.chunk_count == 1 and d.chunk_count == 1
            and prev.section == d.section
            and (est_tokens(prev.text) < MIN_TOKENS or est_tokens(d.text) < MIN_TOKENS)
            and _same_column(prev.blocks[-1].bbox, d.blocks[0].bbox)
            and est_tokens(prev.text + " " + d.text) <= MAX_TOKENS
        )
        if can_merge:
            prev.text = prev.text + "\n" + d.text
            prev.blocks += d.blocks
            prev.kind = prev.kind if prev.kind == d.kind else "text"
        else:
            out.append(d)
    return out, furniture


def build_units(src: Path, drafts: list[Draft], page_sizes: dict[int, tuple[float, float]],
                manifest: dict[str, Any], furniture: list[Block]):
    source_key = (manifest.get("input") or {}).get("sha256") or src.name
    engine = manifest.get("engine") or {}
    units, seen = [], set()
    skipped: list[dict[str, Any]] = []
    for order, d in enumerate(drafts):
        text = d.text.strip()
        if not text:
            continue
        if len(text.split()) <= 3 and not re.search(r"[^\W\d_]{2,}", text):  # số/ký hiệu lẻ
            skipped.append({"reason": "too_short_no_words", "text": text,
                            "blockIndices": [b.index for b in d.blocks]})
            continue
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        first = d.blocks[0]
        w, hgt = page_sizes.get(d.page, (1000.0, 1000.0))
        norm = _union([b.bbox for b in d.blocks])
        to_px = lambda bb: [round(bb[0] / 1000 * w, 1), round(bb[1] / 1000 * hgt, 1),
                            round(bb[2] / 1000 * w, 1), round(bb[3] / 1000 * hgt, 1)]
        block_key = "+".join(str(b.index) for b in d.blocks)
        parent_id = str(uuid5(NAMESPACE_URL, f"{source_key}:ocr:{d.page}:{first.index}"))
        unit_id = str(uuid5(NAMESPACE_URL, f"{source_key}:ocr:{d.page}:{block_key}:{d.chunk_index}"))
        q = quality(text)
        ctx = " > ".join(d.section[-2:])
        embed_text = text if not ctx or any(text.startswith(t) for t in d.section) else f"{ctx}\n{text}"
        units.append({
            "unitId": unit_id,
            "sourceKey": source_key,
            "modality": "text",
            "sourceType": "ocr",
            "kind": d.kind,
            "text": text,
            "embedText": embed_text,
            "pageIndex": d.page,
            "pageWidth": w,
            "pageHeight": hgt,
            "bbox": to_px(norm),
            "coordinateSystem": "pixel",
            "readingOrder": order,
            "chunkIndex": d.chunk_index,
            "chunkCount": d.chunk_count,
            "parentBlockId": parent_id,
            "contentHash": h,
            "metadata": {
                "policy": POLICY_VERSION,
                "fileName": (manifest.get("input") or {}).get("name"),
                "sectionPath": d.section,
                "pageHeaders": [b.text for b in furniture if b.kind == "header" and b.page == d.page and b.text],
                "blockIndices": [b.index for b in d.blocks],
                "blockKinds": [b.kind for b in d.blocks],
                "bboxes": ([to_px(bb) for b in d.blocks for bb in [b.bbox] + [c[1] for c in b.cont]]
                           if len(d.blocks) > 1 or any(b.cont for b in d.blocks) else None),
                "continuationBlocks": [c[0] for b in d.blocks for c in b.cont] or None,
                "coordinateSpace": "corrected_page",
                "tokens": {"text": est_tokens(text), "embed": est_tokens(embed_text), "counter": TOKEN_COUNTER},
                "quality": q,
                # Không phải tiếng Việt và cũng không phải tiếng Anh: nhiều khả năng OCR rác.
                "lowQuality": bool(q["words"] >= 5 and q["vnSyllableRatio"] < 0.3 and q["lang"] != "en"),
                "engine": {k: engine.get(k) for k in ("mineru_version", "vietocr_version", "checkpoint_sha256")},
            },
        })
    return units, skipped


# ---------------------------------------------------------------------- markdown


def render_markdown(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        if b.kind in FURNITURE:
            continue
        if b.kind == "title":
            out.append("#" * min(6, b.level + 1) + " " + b.text)
        elif b.kind == "table":
            if b.caption:
                out.append(f"**{b.caption}**")
            if b.grid:
                out.append(table_markdown(b.grid))
            if b.text:
                out.append(f"*{b.text}*")
        elif b.kind in ("image_caption", "chart_caption"):
            if b.text:
                out.append(f"*{b.text}*")
        elif b.text:
            out.append(b.text)
    return "\n\n".join(out) + "\n"


# --------------------------------------------------------------------------- main


def page_sizes_of(doc: Path) -> dict[int, tuple[float, float]]:
    mid = doc / "debug" / "middle.json"
    if mid.exists():
        info = json.loads(mid.read_text(encoding="utf-8")).get("pdf_info", [])
        return {int(p.get("page_idx", i)): tuple(map(float, p["page_size"]))
                for i, p in enumerate(info) if p.get("page_size")}
    return {}


def normalize_dir(doc: Path, out_root: Path) -> dict[str, Any]:
    items = json.loads((doc / "content_list.json").read_text(encoding="utf-8"))
    mf = doc / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    sizes = page_sizes_of(doc)
    blocks = load_blocks(items)
    drafts, furniture = build_drafts(blocks)
    units, skipped = build_units(doc, drafts, sizes, manifest, furniture)

    out = out_root / doc.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "document.normalized.md").write_text(render_markdown(blocks), encoding="utf-8")
    with (out / "units.jsonl").open("w", encoding="utf-8") as fh:
        for u in units:
            fh.write(json.dumps(u, ensure_ascii=False) + "\n")
    toks = [u["metadata"]["tokens"]["text"] for u in units]
    etoks = [u["metadata"]["tokens"]["embed"] for u in units]
    report = {
        "doc": doc.name,
        "blocks": len(blocks),
        "furnitureExcluded": [{"kind": b.kind, "text": b.text} for b in furniture],
        "units": len(units),
        "skippedUnits": skipped,
        "unitKinds": {k: sum(1 for u in units if u["kind"] == k) for k in sorted({u["kind"] for u in units})},
        "tokenCounter": TOKEN_COUNTER,
        "tokens": {"min": min(toks, default=0), "max": max(toks, default=0),
                   "mean": round(sum(toks) / len(toks), 1) if toks else 0,
                   "embedMax": max(etoks, default=0)},
        "lowQualityUnits": sum(1 for u in units if u["metadata"]["lowQuality"]),
        "pageSizeSource": "debug/middle.json" if sizes else "none (bbox giữ thang 0-1000)",
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="thư mục output của engine (chứa content_list.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, help="tokenizer.json của BGE-M3 (mặc định: tự tìm)")
    args = ap.parse_args(argv)
    load_tokenizer(args.tokenizer)
    for d in args.inputs:
        if not (d / "content_list.json").exists():
            print(f"bỏ qua {d}: không có content_list.json", file=sys.stderr)
            continue
        r = normalize_dir(d, args.out)
        print(f"{r['doc'][:40]:40s} blocks={r['blocks']:3d} units={r['units']:3d} "
              f"tok={r['tokens']} lowQ={r['lowQualityUnits']} furniture={len(r['furnitureExcluded'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ------------------------------------------------------------------- server

_TOKENIZER_TRIED = False


def chunk_result(result_dir: Path) -> dict[str, Any]:
    """Chunk một thư mục kết quả của engine cho server/web demo. Chỉ đọc; không ghi gì vào thư mục kết quả.

    bbox trả về theo thang 0–1000 của content_list (không có debug/middle.json trong job server),
    web demo đặt chúng lên ảnh trang theo phần trăm.
    """
    global _TOKENIZER_TRIED
    if not _TOKENIZER_TRIED:
        _TOKENIZER_TRIED = True
        env = os.environ.get("OCR_ENGINE_CHUNK_TOKENIZER")
        load_tokenizer(Path(env) if env else None)
    items = json.loads((result_dir / "content_list.json").read_text(encoding="utf-8"))
    mf = result_dir / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
    blocks = load_blocks(items)
    drafts, furniture = build_drafts(blocks)
    units, skipped = build_units(result_dir, drafts, {}, manifest, furniture)
    toks = [u["metadata"]["tokens"]["text"] for u in units]
    return {
        "policy": POLICY_VERSION,
        "tokenCounter": TOKEN_COUNTER,
        "maxTokens": MAX_TOKENS,
        "blocks": len(blocks),
        "pages": sorted({b.page for b in blocks}),
        "units": units,
        "skipped": skipped,
        "furniture": [{"kind": b.kind, "page": b.page, "bbox": b.bbox, "text": b.text} for b in furniture],
        "tokens": {"min": min(toks, default=0), "max": max(toks, default=0),
                   "mean": round(sum(toks) / len(toks), 1) if toks else 0},
    }
