#!/usr/bin/env python3
"""So văn bản thân bài sau chuẩn hóa (units.jsonl) với ground truth MDPBench (mdpvi_gt.json).

  .venv/bin/python tools/eval/eval_gt.py --gt data/samples/viedoc/mdpvi_gt.json --units data/runs/viedoc/chunks

CER = khoảng cách Levenshtein ký tự / độ dài GT, trên chuỗi đã qua cùng clean_text, gộp khoảng trắng.
Chỉ tính chữ: GT lấy title, text_block, *_caption, *_footnote; dự đoán bỏ unit bảng (bảng cần TEDS, không đo ở đây).
Thứ tự đọc khác nhau cũng làm tăng CER, nên số này là cận trên của lỗi nhận dạng.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from ocr_chunking import normalize as n

GT_KINDS = {"title", "text_block", "table_caption", "table_footnote", "figure_caption",
            "figure_footnote", "code_txt", "reference"}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", n.clean_text(s)).strip()


def strip_marks(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).replace("đ", "d").replace("Đ", "D")


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_f1(p: str, g: str) -> float:
    """F1 trên túi từ (không phụ thuộc thứ tự đọc); bỏ ký tự LaTeX/dấu câu đứng riêng."""
    tok = lambda s: Counter(w for w in re.findall(r"[^\W_]+", s.lower()))
    cp, cg = tok(p), tok(g)
    hit = sum((cp & cg).values())
    return 2 * hit / (sum(cp.values()) + sum(cg.values())) if cp or cg else 1.0


def gt_text(page: dict) -> str:
    dets = [d for d in page["layout_dets"] if d.get("category_type") in GT_KINDS and d.get("text")]
    dets.sort(key=lambda d: int(d["order"]) if str(d.get("order")).isdigit() else 10**6)
    return norm(" ".join(d["text"] for d in dets))


def pred_text(units_file: Path) -> str:
    us = [json.loads(l) for l in units_file.read_text(encoding="utf-8").splitlines() if l]
    return norm(" ".join(u["text"] for u in us if u["kind"] != "table"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--units", type=Path, action="append", required=True)
    a = ap.parse_args()
    n.load_tokenizer(None)
    gt = {Path(p["page_info"]["image_path"]).stem: p for p in json.loads(a.gt.read_text(encoding="utf-8"))}
    rows = []
    for root in a.units:
        for uf in sorted(root.glob("*/units.jsonl")):
            key = uf.parent.name
            if key not in gt:
                continue
            g, p = gt_text(gt[key]), pred_text(uf)
            if not g:
                continue
            rows.append((key, len(g), lev(p, g) / len(g), lev(strip_marks(p), strip_marks(g)) / len(g), word_f1(p, g)))
    print(f"{'trang':60s} {'ký tự GT':>8s} {'CER':>6s} {'CER bỏ dấu':>10s} {'F1 từ':>6s}")
    for k, L, c, c0, f in rows:
        print(f"{k[:60]:60s} {L:8d} {c*100:5.1f}% {c0*100:9.1f}% {f*100:5.1f}%")
    if rows:
        tot = sum(r[1] for r in rows)
        print(f"{'trung bình theo ký tự':60s} {tot:8d} {sum(r[1]*r[2] for r in rows)/tot*100:5.1f}% "
              f"{sum(r[1]*r[3] for r in rows)/tot*100:9.1f}% {sum(r[1]*r[4] for r in rows)/tot*100:5.1f}%")


if __name__ == "__main__":
    main()
