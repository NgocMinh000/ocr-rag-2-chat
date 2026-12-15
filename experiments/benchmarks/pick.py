import sys, re, json, pathlib, warnings, pypdfium2 as pdfium, pypdf
warnings.filterwarnings("ignore")
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); dst.mkdir(exist_ok=True)
MATH = re.compile(r"[∑∫√≤≥≠∞αβγδλπσθ∈∀∃→⇒±×÷]")
report = {}
for f in sorted(src.glob("*.pdf")):
    doc = pdfium.PdfDocument(str(f)); n = len(doc); st = []
    for i in range(n):
        p = doc[i]; t = p.get_textpage().get_text_bounded()
        st.append(dict(i=i, chars=len(t.strip()), nums=len(re.findall(r"\d[\d.,]{3,}", t)),
                       imgs=sum(1 for o in p.get_objects() if o.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE),
                       math=len(MATH.findall(t))))
    if n <= 20:
        pages = list(range(n))
    else:
        pick = set(range(min(3, n)))
        for key, k in (("nums", 5), ("imgs", 4), ("math", 4)):
            for s in sorted(st, key=lambda s: -s[key])[:k]:
                if s[key] > 0: pick.add(s["i"])
        for s in [s for s in st if s["chars"] < 50][:4]: pick.add(s["i"])
        i = 0
        while len(pick) < 20: pick.add(int(i * n / 20)); i += 1
        pages = sorted(pick)[:20]
    w = pypdf.PdfWriter(); r = pypdf.PdfReader(str(f))
    for i in pages: w.add_page(r.pages[i])
    with open(dst / f.name, "wb") as fh: w.write(fh)
    sel = [st[i] for i in pages]
    report[f.name] = dict(total_pages=n, picked=[i + 1 for i in pages],
        scan_like=sum(s["chars"] < 50 for s in sel), img_pages=sum(s["imgs"] > 0 for s in sel),
        table_like=sum(s["nums"] >= 15 for s in sel), math_pages=sum(s["math"] >= 3 for s in sel))
    print(f.name, report[f.name])
json.dump(report, open(dst / "selection.json", "w"), ensure_ascii=False, indent=1)
