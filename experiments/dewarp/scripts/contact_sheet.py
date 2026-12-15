"""Ghép ảnh trước/sau (upright | nắn) thành các trang contact sheet để duyệt bằng mắt.

.venv/bin/python -I scripts/contact_sheet.py OUT_PREFIX DEWARPED_DIR runs/measure-<split>.jsonl [reason ...]
Với ca content_loss (không có ảnh nắn) vẽ biên lưới lề m_max và tô đỏ vùng chữ bị mất trên ảnh gốc.
"""
import json, pathlib, sys

import cv2, numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import dewarp as D

prefix, ddir, mfile = sys.argv[1], ROOT / sys.argv[2], ROOT / sys.argv[3]
reasons = set(sys.argv[4:]) or {"dewarped", "content_loss", "no_gain"}
rows = [json.loads(l) for l in open(mfile)]
rows = [r for r in rows if r["reason"] in reasons and r["group"] in "BP"]
H = 520
dw = None
tiles = []
for r in rows:
    stem = r["image"].rsplit(".", 1)[0]
    src = cv2.imread(str(ROOT / "data/upright" / f"{stem}.png"))
    out_p = ddir / f"{stem}.png"
    if out_p.exists():
        out = cv2.imread(str(out_p))
    else:  # content_loss: hiển thị biên lưới + vùng mất
        dw = dw or D.Dewarper(ROOT / "models")
        reg = dw.probe.regions(src); g = D.extrapolate(dw.grid_model.grid(src), dw.th.m_max)
        h, w = src.shape[:2]; out = src.copy()
        cv2.polylines(out, [np.round(D.boundary(g, w, h)).astype(np.int32)], True, (255, 0, 0), 6)
        dh, dww = reg.det_hw; inside = np.zeros((dh, dww), np.uint8)
        cv2.fillPoly(inside, [np.round(D.boundary(g, dww, dh)).astype(np.int32)], 1)
        outside = np.bincount(reg.labels[inside == 0].ravel(), minlength=len(reg.area))
        lost = np.nonzero((outside > 0.05 * np.maximum(reg.area, 1)) & reg.valid)[0]
        for lab in lost:
            ys, xs = np.nonzero(reg.labels == lab)
            x0, x1, y0, y1 = xs.min() * w / dww, xs.max() * w / dww, ys.min() * h / dh, ys.max() * h / dh
            cv2.rectangle(out, (int(x0) - 15, int(y0) - 15), (int(x1) + 15, int(y1) + 15), (0, 0, 255), 8)
    a = cv2.resize(src, (src.shape[1] * H // src.shape[0], H)); b = cv2.resize(out, (out.shape[1] * H // out.shape[0], H))
    cap = np.full((40, a.shape[1] + b.shape[1] + 10, 3), 255, np.uint8)
    txt = f"{r['group']} {stem[:48]} | {r['reason']} D={r.get('d')} C={r.get('c')} D'={r.get('d_after')} m={r.get('margin')}"
    cv2.putText(cap, txt, (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(np.vstack([cap, np.hstack([a, np.full((H, 10, 3), 255, np.uint8), b])]))
per = 6
for i in range(0, len(tiles), per):
    page = tiles[i:i + per]; wmax = max(t.shape[1] for t in page)
    page = [cv2.copyMakeBorder(t, 0, 10, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in page]
    cv2.imwrite(f"{prefix}-{i // per + 1:02d}.jpg", np.vstack(page), [cv2.IMWRITE_JPEG_QUALITY, 70])
print(len(tiles), "tiles")
