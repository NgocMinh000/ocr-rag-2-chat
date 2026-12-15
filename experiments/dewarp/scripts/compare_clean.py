"""Ngưỡng det OCR 0.3 có đổi kết quả của file "tốt" (thẳng, rõ) không: so CLEAN-b5 (0.5) với CLEAN-b3 (0.3).

engine/.venv/bin/python -I scripts/compare_clean.py [A] [B]
- Ảnh (trang số calib MDPBench): so content_list.json; điểm Word F1 lấy từ runs/<V>/scores.jsonl.
- PDF: so content_list.json từng trang; trang có lớp text (PDF số) thì chấm Word F1 của kết quả OCR so với lớp
  text đó (chuẩn gần đúng), trang không có lớp text (scan) chỉ báo giống/khác.
"""
import json, re, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
A, B = (sys.argv[1:3] + ["CLEAN-b5", "CLEAN-b3"][len(sys.argv[1:3]):])[:2]
CLEAN = ROOT / "data/clean"


def words(s: str) -> Counter:
    s = unicodedata.normalize("NFC", re.sub(r"<[^>]+>", " ", s or "")).lower()
    return Counter(re.findall(r"\w+", s))


def f1(g: Counter, p: Counter) -> float | None:
    G, P = sum(g.values()), sum(p.values())
    if not G:
        return None
    tp = sum((g & p).values())
    return 2 * tp / (G + P) if G + P else 0.0


def page_texts(cl: list, n: int) -> list[Counter]:
    out = [Counter() for _ in range(n)]
    for b in cl:
        s = " ".join(str(b.get(k) or "") for k in ("text", "table_body", "list_items", "image_caption", "table_caption"))
        i = b.get("page_idx", 0)
        if i < n:
            out[i] += words(s)
    return out


names = [l.strip() for l in (RUNS / "list-clean.txt").read_text().splitlines() if l.strip()]
scores = {v: {r["image"]: r for r in map(json.loads, (RUNS / v / "scores.jsonl").open())}
          if (RUNS / v / "scores.jsonl").exists() else {} for v in (A, B)}
img_rows, pdf_rows = [], []
for name in names:
    stem = name.rsplit(".", 1)[0]
    ca = json.loads((RUNS / A / stem / "content_list.json").read_text())
    cb = json.loads((RUNS / B / stem / "content_list.json").read_text())
    if not name.endswith(".pdf"):
        fa = (scores[A].get(name) or {}).get("word_f1"); fb = (scores[B].get(name) or {}).get("word_f1")
        img_rows.append(dict(name=name, same=ca == cb, f1_a=fa, f1_b=fb))
        continue
    doc = pdfium.PdfDocument(str(CLEAN / name))
    n = len(doc)
    ref = [words(doc[i].get_textpage().get_text_range()) for i in range(n)]
    pa, pb = page_texts(ca, n), page_texts(cb, n)
    for i in range(n):
        has_layer = sum(ref[i].values()) >= 30
        pdf_rows.append(dict(name=name, page=i + 1, same=pa[i] == pb[i], layer=has_layer,
                             f1_a=f1(ref[i], pa[i]) if has_layer else None,
                             f1_b=f1(ref[i], pb[i]) if has_layer else None,
                             added=sum((pb[i] - pa[i]).values()), removed=sum((pa[i] - pb[i]).values()),
                             words_a=sum(pa[i].values())))

print(f"## Ảnh trang số calib ({len(img_rows)}): giống hệt {sum(r['same'] for r in img_rows)}")
for r in img_rows:
    if not r["same"]:
        print(f"  khác: {r['name'][:60]} F1 {100 * (r['f1_a'] or 0):.1f} -> {100 * (r['f1_b'] or 0):.1f}")
fa = [r["f1_a"] for r in img_rows if r["f1_a"] is not None]; fb = [r["f1_b"] for r in img_rows if r["f1_b"] is not None]
if fa and fb:
    print(f"  Word F1 trung bình: {100 * sum(fa) / len(fa):.2f} -> {100 * sum(fb) / len(fb):.2f}")

print(f"\n## PDF ({len(pdf_rows)} trang, OCR toàn bộ)\n")
print("| file | trang | giống hệt | khác | F1 so lớp text (A -> B) | từ thêm / bớt |\n|---|---|---|---|---|---|")
by = defaultdict(list)
for r in pdf_rows:
    by[r["name"]].append(r)
for name, rs in by.items():
    lay = [r for r in rs if r["layer"]]
    fa = sum(r["f1_a"] for r in lay) / len(lay) if lay else None
    fb = sum(r["f1_b"] for r in lay) / len(lay) if lay else None
    fs = f"{100 * fa:.2f} -> {100 * fb:.2f}" if lay else "(không có lớp text)"
    print(f"| {name} | {len(rs)} | {sum(r['same'] for r in rs)} | {sum(not r['same'] for r in rs)} | {fs} | "
          f"+{sum(r['added'] for r in rs)} / -{sum(r['removed'] for r in rs)} |")
same = sum(r["same"] for r in pdf_rows)
lay = [r for r in pdf_rows if r["layer"]]
print(f"\ntổng: {same}/{len(pdf_rows)} trang giống hệt; trang có lớp text {len(lay)}: F1 "
      f"{100 * sum(r['f1_a'] for r in lay) / len(lay):.2f} -> {100 * sum(r['f1_b'] for r in lay) / len(lay):.2f}")
print("trang thay đổi nhiều nhất:")
for r in sorted(pdf_rows, key=lambda r: -(r["added"] + r["removed"]))[:8]:
    if r["same"]:
        break
    d = f"F1 {100 * r['f1_a']:.1f} -> {100 * r['f1_b']:.1f}" if r["layer"] else "scan"
    print(f"  {r['name']} tr.{r['page']}: +{r['added']} / -{r['removed']} từ (trên {r['words_a']}), {d}")
(RUNS / "compare-clean.json").write_text(json.dumps(dict(images=img_rows, pdf_pages=pdf_rows), ensure_ascii=False, indent=1))
