"""PP-LCNet doc_ori on the 120 real MDPBench VI photos as the engine sees them (EXIF applied)."""
import collections, pathlib, sys
import numpy as np
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import probe_orientation as P
P.SHIFT = -1  # calibrated: page turned 90° CCW -> class 270
R = P.R
rows = []
for f in sorted((R / "photos").iterdir()):
    im = Image.open(f).convert("RGB")
    toks = f.stem.split("_")
    hint = 180 if "down" in toks else 90 if ("left" in toks or "right" in toks) else 0
    res = {}
    for s, kw in {"A1": dict(views=P.center_crop), "A4": dict(views=P.tiles), "A6": dict(views=P.tiles, rot_tta=True)}.items():
        p = P.predict(im, **kw); res[s] = (P.ANGLES[int(np.argmax(p))], float(p.max()))
    rows.append((f.name, hint, res, [t for t in toks if t in ("left", "right", "down")]))
print(f"{'ảnh':75s} gợi-ý  A1(góc,conf)   A4            A6")
for name, hint, res, t in rows:
    flag = "" if all((r[0] == 0) == (hint == 0) for r in res.values()) and len({r[0] for r in res.values()}) == 1 else "  <== xem lại"
    if hint or flag or any(r[0] for r in res.values()):
        print(f"{name[:75]:75s} {hint:4d}  {res['A1'][0]:3d},{res['A1'][1]:.2f}   {res['A4'][0]:3d},{res['A4'][1]:.2f}   {res['A6'][0]:3d},{res['A6'][1]:.2f}{flag}")
for s in ("A1", "A4", "A6"):
    agree = sum(1 for _, h, r, _ in rows if (r[s][0] == 0) == (h == 0) and (h != 180 or r[s][0] == 180))
    c = [r[s][1] for _, h, r, _ in rows]
    print(f"{s}: khớp gợi-ý tên file {agree}/{len(rows)}; conf thấp nhất {min(c):.2f}; số ảnh conf<0.9: {sum(x<0.9 for x in c)}")
