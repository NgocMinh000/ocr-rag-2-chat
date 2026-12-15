#!/usr/bin/env python3
"""Dựng trang so sánh chunk với bản gốc: ảnh trang + khung từng unit, văn bản OCR thô và sau chuẩn hóa.

  .venv/bin/python tools/eval/make_viewer.py data/runs/viedoc/ocr/*/ --units data/runs/viedoc/chunks \
      --dest data/runs/viedoc/viewer [--src-dir data/samples/viedoc --gt data/samples/viedoc/mdpvi_gt.json]

Cần Pillow (thu nhỏ ảnh trang). Ghi <dest>/index.html (chép từ viewer_template.html), data.json và img/*.jpg;
mở bằng `python -m http.server -d <dest>`.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from PIL import Image

from ocr_chunking import normalize as n

IMG_W = 1100


def short_name(name: str) -> str:
    m = re.match(r"vi_([a-z]+_\d+)", name)
    return m.group(1) if m else name


def raw_block(it: dict) -> dict:
    t = it.get("type", "text")
    out = {"type": t + (f" (level {it['text_level']})" if it.get("text_level") else "")}
    if t == "table":
        out["grid"] = n.table_grid(it.get("table_body") or "")
        cap = " ".join(it.get("table_caption") or []) + " " + " ".join(it.get("table_footnote") or [])
        out["raw"] = cap.strip()
    elif t in ("image", "chart"):
        parts = (it.get(f"{t}_caption") or []) + [it.get("content") or ""] + (it.get(f"{t}_footnote") or [])
        out["raw"] = "\n".join(p for p in parts if p)
    elif t == "list":
        out["raw"] = "\n".join(it.get("list_items") or [])
    else:
        out["raw"] = it.get("text") or ""
    return out


def build(doc: Path, units_root: Path, dest: Path, src_dir: Path | None = None, gt: dict | None = None) -> dict:
    items = json.loads((doc / "content_list.json").read_text(encoding="utf-8"))
    ud = units_root / doc.name
    units = [json.loads(l) for l in (ud / "units.jsonl").read_text(encoding="utf-8").splitlines() if l]
    report = json.loads((ud / "report.json").read_text(encoding="utf-8"))
    sid = short_name(doc.name)
    img, iw, ih = None, None, None
    src = doc / "corrected.jpg"
    if not src.exists() and src_dir is not None:  # trang phẳng, không xoay: bbox theo ảnh gốc
        src = next(iter(sorted(src_dir.glob(doc.name + ".*"))), src)
    if src.exists():
        im = Image.open(src).convert("RGB")
        im.thumbnail((IMG_W, IMG_W * 2))
        (dest / "img").mkdir(parents=True, exist_ok=True)
        im.save(dest / "img" / f"{sid}.jpg", quality=78, optimize=True)
        img, (iw, ih) = f"img/{sid}.jpg", im.size
    out_units = []
    for u in units:
        md = u["metadata"]
        blocks = []
        for bi in md["blockIndices"]:
            b = raw_block(items[bi])
            b["index"] = bi
            b["bbox"] = items[bi].get("bbox")
            blocks.append(b)
        for ci in md.get("continuationBlocks") or []:
            blocks.append({"index": ci, "type": "khối rỗng: chữ đã được MinerU nối vào khối trước",
                           "raw": "", "bbox": items[ci].get("bbox"), "cont": True})
        ctx = u["embedText"][: -len(u["text"])].strip() if u["embedText"] != u["text"] else ""
        out_units.append({
            "order": u["readingOrder"], "kind": u["kind"], "text": u["text"], "ctx": ctx,
            "tokens": md["tokens"]["text"], "embedTokens": md["tokens"]["embed"],
            "chunk": [u["chunkIndex"], u["chunkCount"]], "section": md["sectionPath"],
            "lowQ": md["lowQuality"], "vn": md["quality"].get("vnSyllableRatio"),
            "unknown": md["quality"].get("unknownChars"), "blocks": blocks,
        })
    return {
        "id": sid, "name": doc.name, "img": img, "w": iw, "h": ih,
        "units": out_units, "skipped": report.get("skippedUnits", []),
        "furniture": [dict(f, bbox=items[i].get("bbox")) for i, f in
                      ((next((k for k, it in enumerate(items) if it.get("type") == f["kind"]
                              and n.clean_text(it.get("text") or "") == f["text"]), None), f)
                       for f in report.get("furnitureExcluded", [])) if i is not None] ,
        "blocks": report.get("blocks"), "tokenCounter": report.get("tokenCounter"),
        "seconds": json.loads((doc / "manifest.json").read_text(encoding="utf-8")).get("duration_seconds"),
        "metrics": _metrics(doc.name, ud, gt),
    }


def _metrics(key: str, ud: Path, gt: dict | None):
    if not gt or key not in gt:
        return None
    import eval_gt as e
    g, p = e.gt_text(gt[key]), e.pred_text(ud / "units.jsonl")
    if not g:
        return None
    return {"cer": round(e.lev(p, g) / len(g), 4), "wordF1": round(e.word_f1(p, g), 4), "gtChars": len(g)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--units", type=Path, default=Path("out"))
    ap.add_argument("--dest", type=Path, default=Path("viewer"))
    ap.add_argument("--src-dir", type=Path, help="ảnh gốc, dùng khi không có corrected.jpg")
    ap.add_argument("--gt", type=Path, help="mdpvi_gt.json để tính CER/F1 từng trang")
    ap.add_argument("--exclude", nargs="*", help="tài liệu bỏ qua (tên ngắn, ví dụ report_30)")
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    skip = set(a.exclude or [])
    gt = None
    if a.gt:
        gt = {Path(x["page_info"]["image_path"]).stem: x for x in json.loads(a.gt.read_text(encoding="utf-8"))}
    docs = [build(d, a.units, a.dest, a.src_dir, gt) for d in sorted(a.inputs)
            if (d / "content_list.json").exists() and short_name(d.name) not in skip]
    (a.dest / "data.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("viewer_template.html"), a.dest / "index.html")
    print(f"{len(docs)} tài liệu, {sum(len(d['units']) for d in docs)} unit -> {a.dest}")


if __name__ == "__main__":
    main()
