"""Kiểm tra PDF dựng lại không mất/thừa chữ: so ký tự (bỏ khoảng trắng, NFC) giữa các span chữ của middle.json
và chữ trích từ PDF. Chữ trong bảng vẽ lại được tính; bảng/công thức/vùng dán ảnh không có chữ nên loại khỏi gốc.

engine/.venv/bin/python -I verify.py RESULT_DIR OUT.pdf
"""
import json, sys, unicodedata
from collections import Counter
from pathlib import Path
import pypdfium2 as pdfium
from bs4 import BeautifulSoup
sys.path.insert(0, str(Path(__file__).parent))
from rebuild_v2 import iter_blocks, is_text, table_suspicious, table_grid  # noqa: E402

def chars(s):
    return Counter(ch for ch in unicodedata.normalize("NFC", s) if not ch.isspace())

result, pdf = Path(sys.argv[1]), sys.argv[2]
info = json.loads((result / "debug/middle.json").read_text())["pdf_info"]
doc = pdfium.PdfDocument(pdf)
tot_ref = tot_got = tot_tp = 0
for i, page in enumerate(info):
    ref = Counter()
    for b in page["para_blocks"] + page["discarded_blocks"]:
        for blk in iter_blocks(b):
            for line in blk["lines"]:
                for s in line["spans"]:
                    if is_text(s):
                        ref += chars(s["content"])
                    elif s["type"] == "table" and table_suspicious(s.get("html", "")) is None:
                        ref += chars(" ".join(t for t, _ in table_grid(s["html"])[0].values()))
    tp_ = doc[i].get_textpage()
    got = chars(tp_.get_text_bounded())
    tp = sum((ref & got).values())
    tot_ref += sum(ref.values()); tot_got += sum(got.values()); tot_tp += tp
print(json.dumps(dict(recall=round(tot_tp / max(tot_ref, 1), 4), precision=round(tot_tp / max(tot_got, 1), 4),
                      ref_chars=tot_ref, pdf_chars=tot_got)))
