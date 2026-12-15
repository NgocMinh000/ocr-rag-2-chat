"""Prototype v2: dựng lại PDF sạch theo từng dòng từ middle.json của MinerU (kiểu 1: trang trắng, chữ gõ lại).

.venv/bin/python -I experiments/rebuild/rebuild.py RESULT_DIR OUT.pdf [--page-image ẢNH] [--report OUT.json]
  RESULT_DIR: kết quả `engine.sh run --debug` (debug/middle.json, images/, manifest.json, corrected.jpg nếu có).
  --page-image: ảnh trang MinerU đã đọc; mặc định corrected.jpg; không có thì phải truyền ảnh gốc.

So với v1:
- Công thức (trong dòng và tách dòng) cắt từ ảnh trang rồi dán, không in mã LaTeX.
- Bảng có HTML đáng ngờ (lẫn LaTeX, hàng thiếu cột) thì dán ảnh bảng thay vì vẽ lại.
- Vùng có chữ mà MinerU bỏ sót (det PP-OCRv5 thấy chữ nhưng không thuộc khối nào) được dán ảnh cắt.
- Cỡ chữ: thân bài gom về một cỡ; chú thích trong [0.8, 1] x thân bài; header/footer >= 0.7 x thân bài.
- Căn hàng: mọi span (chữ và công thức) của một dòng đặt lên cùng một đường tâm (trung vị theo bề rộng các span
  chữ), nên dòng nghiêng/cong còn sót sau nắn và khung det cao thấp do dấu được in thẳng hàng; các khối một dòng
  nằm cùng hàng (header trái/phải...) kéo về chung một đường tâm.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
from bs4 import BeautifulSoup
from PIL import Image, ImageOps
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]  # thư mục gốc repo (models/dewarp/det.onnx)
FONTS = {
    "Serif": HERE / "fonts/Tinos-Regular.ttf",
    "Serif-Bold": HERE / "fonts/Tinos-Bold.ttf",
    "Sans": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    "Sans-Bold": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
}
PAGE_W = 595.0
TZ_MIN, TZ_MAX, TZ_SHRINK = 0.6, 1.3, 0.85
MIN_SHRINK = 0.8          # một span không nhỏ hơn 0.8 cỡ của khối (giữ cỡ đều trong dòng)
ALIGN = True              # căn mọi span của một dòng lên cùng đường tâm (tắt: --no-align)
ROW_OVERLAP = 0.5         # khối một dòng chồng dọc >= 50 % và không chồng ngang -> cùng hàng
TITLE_TYPES = {"title"}
CAPTION_TYPES = {"image_caption", "image_footnote", "table_caption", "table_footnote", "chart_caption",
                 "chart_footnote", "page_footnote"}
MARGIN_TYPES = {"header", "footer", "page_number", "aside_text"}
LATEX = re.compile(r"\\[a-zA-Z]+|[{}^_]")


def register():
    for name, path in FONTS.items():
        pdfmetrics.registerFont(TTFont(name, str(path)))
    for fam in ("Serif", "Sans"):
        pdfmetrics.registerFontFamily(fam, normal=fam, bold=f"{fam}-Bold", italic=fam, boldItalic=f"{fam}-Bold")


def iter_blocks(block):
    if block.get("lines"):
        yield block
    for child in block.get("blocks", []):
        yield from iter_blocks(child)


def is_text(s) -> bool:
    return s["type"] == "text" and s.get("content", "").strip() != ""


def load_page_image(result: Path, explicit: Path | None) -> np.ndarray:
    if explicit:
        path = explicit
    elif (result / "corrected.jpg").exists():
        path = result / "corrected.jpg"
    else:
        raise SystemExit(f"{result}: không có corrected.jpg, truyền ảnh gốc bằng --page-image")
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im) or im
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)


class Page:
    def __init__(self, info, result: Path, img: np.ndarray):
        self.info, self.result, self.img = info, result, img
        self.pw, self.ph = info["page_size"]
        self.s = PAGE_W / self.pw
        self.W, self.H = PAGE_W, self.ph * self.s
        self.px = img.shape[1] / self.pw  # pixel ảnh trên 1 đơn vị trang
        self.blocks = info["para_blocks"] + info["discarded_blocks"]
        self.report = dict(inline_eq=0, eq_crops=0, tables_drawn=0, tables_as_image=[], missed_regions=0, shrunk_spans=0)

    def rect(self, b):
        x0, y0, x1, y1 = b
        return x0 * self.s, self.H - y1 * self.s, (x1 - x0) * self.s, (y1 - y0) * self.s

    def crop(self, b, pad=0.0):
        h, w = self.img.shape[:2]
        x0, y0, x1, y1 = (int(round(v * self.px)) for v in b)
        p = int(round(pad * self.px))
        x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(w, x1 + p), min(h, y1 + p)
        if x1 <= x0 or y1 <= y0:
            return None
        rgb = cv2.cvtColor(whiten(self.img[y0:y1, x0:x1]), cv2.COLOR_BGR2RGB)
        return ImageReader(Image.fromarray(rgb))

    @staticmethod
    def text_h(line):
        """Chiều cao phần chữ của dòng: trung vị chiều cao các span chữ (span công thức làm dòng cao lên)."""
        hs = [s["bbox"][3] - s["bbox"][1] for s in line["spans"] if is_text(s)]
        return statistics.median(hs) if hs else None

    @staticmethod
    def line_center(line):
        """Tâm dọc của dòng: trung vị có trọng số (bề rộng) tâm các span chữ; không có chữ thì tâm bbox dòng."""
        sp = [(x["bbox"][2] - x["bbox"][0], (x["bbox"][1] + x["bbox"][3]) / 2) for x in line["spans"] if is_text(x)]
        if not sp:
            return (line["bbox"][1] + line["bbox"][3]) / 2
        sp.sort(key=lambda t: t[1])
        half, acc = sum(w for w, _ in sp) / 2, 0
        for w, cy in sp:
            acc += w
            if acc >= half:
                return cy

    def align_rows(self):
        """id(line) -> tâm chung, cho các khối một dòng nằm cùng hàng."""
        items = []
        for b in self.blocks:
            for blk in iter_blocks(b):
                lines = [l for l in blk["lines"] if any(is_text(x) for x in l["spans"])]
                if len(blk["lines"]) == 1 and lines:
                    items.append((lines[0], self.line_center(lines[0])))
        parent = list(range(len(items)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, (a, _) in enumerate(items):
            for j in range(i + 1, len(items)):
                b = items[j][0]
                A, B = a["bbox"], b["bbox"]
                ov = min(A[3], B[3]) - max(A[1], B[1])
                mh = min(A[3] - A[1], B[3] - B[1])
                if mh > 0 and ov / mh >= ROW_OVERLAP and (A[2] <= B[0] or B[2] <= A[0]):
                    parent[find(i)] = find(j)
        groups = {}
        for i, (line, cy) in enumerate(items):
            groups.setdefault(find(i), []).append((line, cy))
        self.row_cy = {id(l): statistics.median(c for _, c in g) for g in groups.values() if len(g) > 1 for l, _ in g}

    def center_for(self, line):
        if not ALIGN:
            return None
        return self.row_cy.get(id(line), self.line_center(line))

    def raw(self, line):
        return self.text_h(line) * self.s * self.ratio

    def calibrate(self):
        ratios = []
        for b in self.blocks:
            for blk in iter_blocks(b):
                for line in blk["lines"]:
                    for sp in line["spans"]:
                        if is_text(sp) and len(sp["content"]) >= 12:
                            lh = (sp["bbox"][3] - sp["bbox"][1]) * self.s
                            width = (sp["bbox"][2] - sp["bbox"][0]) * self.s
                            if lh > 0:
                                ratios.append(width / pdfmetrics.stringWidth(sp["content"], "Serif", 1) / lh)
        self.ratio = statistics.median(ratios) if ratios else 0.72
        self.block_size, weighted = {}, []
        for b in self.blocks:
            for blk in iter_blocks(b):
                raws = [self.raw(l) for l in blk["lines"] if any(is_text(s) for s in l["spans"])]
                if raws:
                    self.block_size[id(blk)] = statistics.median(raws)
                    if blk["type"] in ("text", "list"):
                        weighted += [self.block_size[id(blk)]] * len(raws)
        self.body = statistics.median(weighted) if weighted else 10.0

    def size_for(self, blk):
        size, kind, body = self.block_size.get(id(blk), self.body), blk["type"], self.body
        if kind in TITLE_TYPES:
            return max(size, body)
        if kind in CAPTION_TYPES:
            return min(body, max(size, 0.8 * body))
        if kind in MARGIN_TYPES:
            return min(body, max(size, 0.7 * body))
        return body if 0.6 * body <= size <= 1.35 * body else size


def draw_text_span(c, pg: Page, kind, s, size, cy=None):
    font = "Serif-Bold" if kind in TITLE_TYPES else ("Sans" if kind in MARGIN_TYPES else "Serif")
    txt = s["content"]
    x, y, w, h = pg.rect(s["bbox"])
    sz = size
    natural = pdfmetrics.stringWidth(txt, font, sz)
    tz = w / natural if natural else 1
    if tz < TZ_MIN:  # OCR ra nhiều chữ hơn chỗ: thu cỡ (có sàn) rồi bóp ngang cho vừa
        sz = max(size * MIN_SHRINK, sz * tz / TZ_SHRINK)
        tz = w / pdfmetrics.stringWidth(txt, font, sz)
        pg.report["shrunk_spans"] += 1
    tz = min(TZ_MAX, tz)
    asc, desc = pdfmetrics.getAscentDescent(font, sz)
    mid = pg.H - cy * pg.s if cy is not None else y + h / 2
    t = c.beginText(x, mid - (asc + desc) / 2)
    t.setFont(font, sz)
    t.setHorizScale(tz * 100)
    t.textOut(txt)
    c.drawText(t)


def paste(c, pg: Page, bbox, pad=0.0, reader=None):
    reader = reader or pg.crop(bbox, pad)
    if reader is None:
        return
    x0, y0, x1, y1 = bbox
    x, y, w, h = pg.rect((x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    c.drawImage(reader, x, y, w, h, preserveAspectRatio=True, anchor="c", mask="auto")


def whiten(bgr: np.ndarray) -> np.ndarray:
    """Làm trắng nền giấy của mảnh cắt kiểu tài liệu (ít màu, phần lớn sáng): kéo nền về 255, giữ nét mực.
    Ảnh chụp/ảnh màu thì trả nguyên."""
    if bgr.size == 0:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if np.median(hsv[..., 1]) > 60 or np.percentile(gray, 50) < 0.55 * np.percentile(gray, 95):
        return bgr  # nhiều màu, hoặc tối phần lớn: ảnh chụp
    k = max(15, (min(gray.shape) // 8) | 1)
    bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))  # nền sáng cục bộ (xoá nét mực)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    norm = np.clip(gray / np.maximum(bg, 1) * 255, 0, 255)
    lo = np.percentile(norm, 1)
    norm = np.clip((norm - lo) / max(1, 235 - lo) * 255, 0, 255)  # nền >= 235 thành trắng hẳn
    return cv2.cvtColor(norm.astype(np.uint8), cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- bảng
def table_grid(html):
    rows = BeautifulSoup(html, "lxml").find_all("tr")
    grid, spans, occ, ncols = {}, [], set(), 0
    for r, tr in enumerate(rows):
        c = 0
        for td in tr.find_all(["td", "th"]):
            while (r, c) in occ:
                c += 1
            rs, cs = int(td.get("rowspan", 1)), int(td.get("colspan", 1))
            grid[(r, c)] = (td.get_text(" ", strip=True), cs)
            occ.update((r + i, c + j) for i in range(rs) for j in range(cs))
            if rs > 1 or cs > 1:
                spans.append(("SPAN", (c, r), (c + cs - 1, r + rs - 1)))
            c += cs
            ncols = max(ncols, c)
    return grid, spans, len(rows), ncols, occ


def table_suspicious(html) -> str | None:
    grid, _, nrows, ncols, occ = table_grid(html)
    if not nrows or not ncols:
        return "empty"
    if any(LATEX.search(t) for t, _ in grid.values()):
        return "latex"
    short = sum(1 for r in range(nrows) if sum((r, c) in occ for c in range(ncols)) < ncols)
    if nrows > 1 and short / nrows > 0.3:
        return "ragged_rows"
    return None


def col_widths(grid, ncols, size, W, pad=4):
    nat = [pdfmetrics.stringWidth("0", "Sans", size) * 2 + pad] * ncols
    for (r, c), (txt, cs) in grid.items():
        if cs == 1:
            nat[c] = max(nat[c], pdfmetrics.stringWidth(txt, "Sans", size) + pad)
    if sum(nat) <= W:
        return [n * W / sum(nat) for n in nat]
    fair = W / ncols
    small = sum(n for n in nat if n <= fair)
    big = sum(n for n in nat if n > fair)
    return [n if n <= fair else (W - small) * n / big for n in nat]


def make_table(html, size, W):
    grid, spans, nrows, ncols, _ = table_grid(html)
    st = ParagraphStyle("c", fontName="Sans", fontSize=size, leading=size * 1.18)
    data = [[Paragraph(escape(grid.get((r, c), ("", 1))[0]), st) for c in range(ncols)] for r in range(nrows)]
    t = Table(data, colWidths=col_widths(grid, ncols, size, W))
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2), *spans]))
    return t


def draw_table(c, pg: Page, span):
    html = span.get("html", "")
    why = table_suspicious(html)
    x, y, w, h = pg.rect(span["bbox"])
    best = None
    if why is None:
        lo, hi = 3.5, pg.body
        for _ in range(14):
            mid = (lo + hi) / 2
            t = make_table(html, mid, w)
            _, th = t.wrap(w, 1e6)
            if th <= h * 1.03:
                lo, best = mid, t
            else:
                hi = mid
        if best is None or lo < 0.55 * pg.body:
            why, best = "too_dense", None
    if best is None:
        pg.report["tables_as_image"].append(why)
        return draw_image(c, pg, span)
    pg.report["tables_drawn"] += 1
    _, th = best.wrap(w, 1e6)
    best.drawOn(c, x, y + h - th)


def erase_foreign(pg: Page, bgr: np.ndarray, bbox, owner) -> np.ndarray:
    """Tô trắng phần ảnh cắt trùng với chữ/công thức của khối khác (đã được dựng lại ở chỗ của nó)."""
    x0, y0, x1, y1 = bbox
    h, w = bgr.shape[:2]
    sx, sy = w / max(1e-6, x1 - x0), h / max(1e-6, y1 - y0)
    for top in pg.blocks:
        if top is owner:
            continue
        for blk in iter_blocks(top):
            for line in blk["lines"]:
                for sp in line["spans"]:
                    if sp["type"] not in ("text", "inline_equation"):
                        continue
                    a = sp["bbox"]
                    ix0, iy0, ix1, iy1 = max(a[0], x0), max(a[1], y0), min(a[2], x1), min(a[3], y1)
                    if ix1 > ix0 and iy1 > iy0:
                        cv2.rectangle(bgr, (int((ix0 - x0) * sx), int((iy0 - y0) * sy)),
                                      (int((ix1 - x0) * sx), int((iy1 - y0) * sy)), (255, 255, 255), -1)
    return bgr


def draw_image(c, pg: Page, span, owner=None):
    p = span.get("image_path")
    f = pg.result / "images" / p if p else None
    if f and f.exists():
        bgr = erase_foreign(pg, whiten(cv2.imread(str(f))), span["bbox"], owner)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return paste(c, pg, span["bbox"], reader=ImageReader(Image.fromarray(rgb)))
    paste(c, pg, span["bbox"])


# --------------------------------------------------------------------------- vùng bị bỏ sót
def missed_regions(pg: Page, probe, min_frac=0.6):
    """Hộp (đơn vị trang) gom các vùng det có chữ mà phần lớn nằm ngoài mọi khối MinerU, trong vùng nội dung."""
    reg = probe.regions(pg.img)
    dh, dw = reg.det_hw
    k = dw / pg.pw  # det px / đơn vị trang
    covered = np.zeros((dh, dw), np.uint8)
    boxes = [blk["bbox"] for b in pg.blocks for blk in [b, *b.get("blocks", [])]]
    # nới mỗi khối 0.4 x chiều cao chữ: phần thò ra của công thức/ngoặc/dấu không bị coi là vùng bỏ sót
    hs = [x["bbox"][3] - x["bbox"][1] for b in pg.blocks for blk in iter_blocks(b) for l in blk["lines"]
          for x in l["spans"] if is_text(x)]
    m = max(2, int(0.4 * (statistics.median(hs) if hs else 10) * k))
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(covered, (int(x0 * k) - m, int(y0 * k) - m), (int(x1 * k) + m, int(y1 * k) + m), 1, -1)
    if not boxes:
        return []
    bx0, by0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    bx1, by1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    valid = np.nonzero(reg.valid)[0]
    miss = np.zeros((dh, dw), np.uint8)
    thick = []
    for lab in valid:
        m = reg.labels == lab
        if covered[m].mean() > 1 - min_frac:
            continue
        ys, xs = np.nonzero(m)
        cx, cy = xs.mean() / k, ys.mean() / k
        if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):  # ngoài vùng nội dung: nền ảnh chụp
            continue
        miss[m] = 1
        thick.append(reg.thick[lab])
    if not thick:
        return []
    t = int(max(3, np.median(thick) * 1.5))
    grouped = cv2.dilate(miss, cv2.getStructuringElement(cv2.MORPH_RECT, (t * 2 + 1, t + 1)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w < 2 * t or h < t:
            continue
        out.append((x / k, y / k, (x + w) / k, (y + h) / k))
    return out


# --------------------------------------------------------------------------- trang
def render(result: Path, out: Path, page_image: Path | None = None, probe=None) -> dict:
    register()
    info = json.loads((result / "debug/middle.json").read_text())["pdf_info"]
    img = load_page_image(result, page_image)
    c, reports = None, []
    for page in info:
        pg = Page(page, result, img)
        pg.calibrate()
        pg.align_rows()
        if c is None:
            c = canvas.Canvas(str(out), pagesize=(pg.W, pg.H))
            c.setTitle(result.name)
        else:
            c.setPageSize((pg.W, pg.H))
        # lượt 1: đồ hoạ (bảng, hình, công thức tách dòng, vùng bỏ sót) làm nền
        for b in pg.blocks:
            for blk in iter_blocks(b):
                for line in blk["lines"]:
                    for s in line["spans"]:
                        t = s["type"]
                        if t == "table":
                            draw_table(c, pg, s)
                        elif t in ("image", "chart"):
                            draw_image(c, pg, s, owner=b)
                        elif t == "interline_equation":
                            pg.report["eq_crops"] += 1
                            draw_image(c, pg, s, owner=b) if s.get("image_path") else paste(c, pg, s["bbox"], pad=2)
        if probe is not None:
            for bb in missed_regions(pg, probe):
                pg.report["missed_regions"] += 1
                paste(c, pg, bb, pad=3)
        # lượt 2: chữ và công thức trong dòng, đè lên trên
        for b in pg.blocks:
            for blk in iter_blocks(b):
                size = pg.size_for(blk)
                for line in blk["lines"]:
                    cy = pg.center_for(line)
                    for s in line["spans"]:
                        t = s["type"]
                        if t == "inline_equation":
                            pg.report["inline_eq"] += 1
                            bb = s["bbox"]
                            if cy is not None and pg.crop(bb, 1) is not None:  # cắt đúng chỗ, đặt theo tâm dòng
                                hh = (bb[3] - bb[1]) / 2
                                x, y, w, h = pg.rect((bb[0] - 1, cy - hh - 1, bb[2] + 1, cy + hh + 1))
                                c.drawImage(pg.crop(bb, 1), x, y, w, h, preserveAspectRatio=True, anchor="c", mask="auto")
                            else:
                                paste(c, pg, bb, pad=1)
                        elif is_text(s):
                            draw_text_span(c, pg, blk["type"], s, size, cy)
        reports.append(dict(pg.report, body_pt=round(pg.body, 2), ratio=round(pg.ratio, 3)))
        c.showPage()
    c.save()
    return dict(pages=reports)


def make_probe():
    from mineru_vietocr_engine import dewarp
    return dewarp.TextProbe(ENGINE / "models/dewarp/det.onnx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--page-image", type=Path)
    ap.add_argument("--no-missed", action="store_true", help="không dò vùng bị bỏ sót")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--no-align", action="store_true", help="không căn hàng (đặt mỗi span theo bbox riêng như v2 cũ)")
    a = ap.parse_args()
    ALIGN = not a.no_align
    rep = render(a.result, a.out, a.page_image, None if a.no_missed else make_probe())
    if a.report:
        a.report.write_text(json.dumps(rep, ensure_ascii=False))
    print(json.dumps(rep, ensure_ascii=False))
