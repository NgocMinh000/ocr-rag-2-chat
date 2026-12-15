"""Ghép ảnh corrected.jpg (trái) với trang 1 của PDF dựng lại (phải) thành PNG để soát bằng mắt."""
import sys
import pypdfium2 as pdfium
from PIL import Image
src, pdf, out = sys.argv[1:4]
a = Image.open(src).convert("RGB")
b = pdfium.PdfDocument(pdf)[0].render(scale=2.2).to_pil().convert("RGB")
h = 1400
a = a.resize((round(a.width * h / a.height), h)); b = b.resize((round(b.width * h / b.height), h))
c = Image.new("RGB", (a.width + b.width + 20, h), "white"); c.paste(a, (0, 0)); c.paste(b, (a.width + 20, 0)); c.save(out)
