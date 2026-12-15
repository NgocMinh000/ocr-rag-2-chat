"""Compare ocr vs auto results per document (order-insensitive word metrics)."""
import collections, html, json, pathlib, re, sys, unicodedata

RES = pathlib.Path(sys.argv[1])
TAG = re.compile(r"<[^>]+>")
WORD = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def strip_marks(w):
    w = w.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")


def words(md):
    text = html.unescape(TAG.sub(" ", md))
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    return [w.lower() for w in WORD.findall(unicodedata.normalize("NFC", text))]


def has_marks(w):
    return strip_marks(w) != w


def content_stats(d):
    cl = json.loads((d / "content_list.json").read_text(encoding="utf-8"))
    c = collections.Counter(b.get("type") for b in cl)
    return dict(blocks=len(cl), text=c.get("text", 0), table=c.get("table", 0),
                image=c.get("image", 0), equation=c.get("equation", 0),
                pages=len({b.get("page_idx") for b in cl}))


timing = {}
for line in (RES / "timing.tsv").read_text().splitlines():
    p = line.split("\t")
    if len(p) == 4:
        timing[(p[0], p[1])] = (int(p[2]), float(p[3]))

rows = []
for doc in sorted({k[0] for k in timing}):
    r = dict(doc=doc)
    for m in ("ocr", "auto"):
        rc, sec = timing.get((doc, m), (None, None))
        r[f"{m}_rc"], r[f"{m}_sec"] = rc, sec
        d = RES / f"{doc}-{m}"
        if rc == 0 and (d / "document.md").exists():
            md = (d / "document.md").read_text(encoding="utf-8")
            r[f"{m}_md"] = md
            r[f"{m}_stats"] = content_stats(d)
            r[f"{m}_bad"] = md.count("�")
            r[f"{m}_nfc"] = unicodedata.is_normalized("NFC", md)
    log = RES / f"{doc}-auto.log"
    r["auto_route"] = "ocr" if log.exists() and ("Classify PDF as OCR" in log.read_text(errors="ignore")
                                                 or r.get("auto_md") == r.get("ocr_md")) else "txt"
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(RES.parent / "pdfs" / f"{doc}.pdf"))
    layer = "\n".join(pdf[i].get_textpage().get_text_bounded() for i in range(len(pdf)))
    if "ocr_md" in r:
        o, a = collections.Counter(words(r["ocr_md"])), collections.Counter(words(layer))
        inter = sum((o & a).values())
        r["recall"] = inter / max(1, sum(a.values()))
        r["precision"] = inter / max(1, sum(o.values()))
        # diacritic errors: ref words with marks missing exactly, but present when marks are stripped
        miss = a - o
        extra = collections.Counter({strip_marks(w): n for w, n in (o - a).items()})
        dia = sum(min(n, extra.get(strip_marks(w), 0)) for w, n in miss.items() if has_marks(w))
        ref_marked = sum(n for w, n in a.items() if has_marks(w))
        r["diacritic_err"] = dia / max(1, ref_marked)
        r["ref_words"] = sum(a.values())
        mo = [(w, n) for w, n in miss.items() if has_marks(w) and strip_marks(w) in extra]
        if "auto_md" in r:
            b = collections.Counter(words(r["auto_md"]))
            r["auto_recall"] = sum((b & a).values()) / max(1, sum(a.values()))
        r["dia_examples"] = []
        for w, _ in sorted(mo, key=lambda x: -x[1])[:6]:
            alts = [x for x in (o - a) if strip_marks(x) == strip_marks(w)]
            r["dia_examples"].append(f"{w}→{alts[0] if alts else '?'}")
    rows.append(r)

for r in rows:
    r.pop("ocr_md", None); r.pop("auto_md", None)
json.dump(rows, open(RES / "evaluation.json", "w"), ensure_ascii=False, indent=1)
print(f"{'doc':26s} {'ocr s':>6s} {'auto s':>6s} auto→ {'ocrRec':>6s} {'autoRec':>7s} {'prec':>6s} {'dấu sai':>7s} tbl/img/eq(ocr)  bad nfc")
for r in rows:
    s = r.get("ocr_stats", {})
    f = lambda k: f"{r[k]*100:5.1f}%" if k in r else "   -  "
    print(f"{r['doc']:26s} {r['ocr_sec'] or 0:6.0f} {r['auto_sec'] or 0:6.0f} {r['auto_route']:5s} {f('recall')} {f('auto_recall'):>7s} {f('precision')} {f('diacritic_err'):>7s} "
          f"{s.get('table',0):3d}/{s.get('image',0):3d}/{s.get('equation',0):3d}  rc={r['ocr_rc']},{r['auto_rc']} {r.get('ocr_bad')} {r.get('ocr_nfc')}")
    if r.get("dia_examples"):
        print("   ví dụ sai dấu:", ", ".join(r["dia_examples"]))
