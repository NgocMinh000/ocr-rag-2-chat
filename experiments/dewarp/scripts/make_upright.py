"""Giai đoạn 2: EXIF + tự xoay thẳng bằng PageOrienter của engine (CPU), ghi PNG vào data/upright/.

Chạy bằng venv của engine (chỉ CPU, không đụng GPU):
  /home/minhdn/ai/ocr-rag-2-chat/.venv/bin/python -I scripts/make_upright.py
Quyết định dựa trên ảnh nhỏ (cạnh ngắn THUMB_SHORT_SIDE) như engine; xoay ảnh đầy đủ.
"""
import json, pathlib, time

from PIL import Image, ImageOps
from mineru_vietocr_engine import orientation as O

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUNDLE = pathlib.Path("/home/minhdn/ai/ocr-rag-2-chat")
src, dst = ROOT / "data/raw", ROOT / "data/upright"
dst.mkdir(parents=True, exist_ok=True)
orienter = O.PageOrienter(O.model_path(BUNDLE), threads=4)
log = []
for line in (ROOT / "testset/manifest.tsv").read_text().splitlines()[1:]:
    name = line.split("\t")[0]
    target = dst / (name.rsplit(".", 1)[0] + ".png")
    t = time.perf_counter()
    with Image.open(src / name) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    thumb = img.copy()
    s = min(O.THUMB_SHORT_SIDE / min(img.size), O.THUMB_MAX_LONG_SIDE / max(img.size))
    thumb = thumb.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    d = O.decide_image(orienter, thumb) if hasattr(O, "decide_image") else orienter.decide_image(thumb)
    if d.rotated:
        img = img.rotate(d.rotated, expand=True)  # rotated = độ quay NGƯỢC chiều kim đồng hồ để dựng thẳng
    if not target.exists():
        img.save(target, compress_level=1)
    log.append(dict(image=name, upright=target.name, rotated=d.rotated, confidence=round(d.confidence, 4),
                    warning=d.warning, size=list(img.size), seconds=round(time.perf_counter() - t, 2)))
    print(name[:60], d.rotated, d.warning or "")
(dst / "orientation.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
