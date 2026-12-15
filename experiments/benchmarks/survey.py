import sys, re, pathlib, pypdfium2 as pdfium
for f in sorted(pathlib.Path(sys.argv[1]).glob("*.pdf")):
    try:
        doc = pdfium.PdfDocument(str(f))
    except Exception as e:
        print(f.name, "ERR", e); continue
    n = len(doc); chars = 0; imgs = 0; textpages = 0; nums = 0; vi = 0
    sample = range(n) if n <= 60 else [int(i*n/60) for i in range(60)]
    for i in sample:
        p = doc[i]; t = p.get_textpage().get_text_range()
        chars += len(t); textpages += len(t.strip()) > 50
        vi += len(re.findall(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệịỉĩọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", t.lower()))
        nums += len(re.findall(r"\d[\d.,]{3,}", t))
        imgs += sum(1 for o in p.get_objects() if o.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE)
    k = len(sample)
    print(f"{f.name:28s} pages={n:4d} text_pages={textpages}/{k} chars/pg={chars//k:5d} vi_marks/pg={vi//k:4d} imgs/pg={imgs/k:4.1f} numbers/pg={nums//k:4d}")
