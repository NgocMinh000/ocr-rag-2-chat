"""Giai đoạn 1 – test tương đương Paddle (bắt buộc) + đo biến thể đầu vào lưới.

So output graph UVDoc đầy đủ (PaddleX: BGR/255 -> model -> *255 -> astype uint8) với
uvdoc_grid.onnx + unwarp(size_mode=same, border=black, interp=linear).
Tiêu chí: sai khác trung bình <= 1 mức xám, p99 <= 4.

.venv/bin/python -I tools/check_equivalence.py ẢNH...
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dewarp as D  # noqa: E402

full = D.session(ROOT / "models/uvdoc.onnx", "54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6", 4)
gm = D.GridModel(ROOT / "models/uvdoc_grid.onnx", threads=4)
gm_area = D.GridModel(ROOT / "models/uvdoc_grid.onnx", threads=4, input_long=1424)
worst = []
print(f"{'image':44s} mean   p99  max | grid Δpx@712 (INTER_AREA 1424)")
for f in sys.argv[1:]:
    img = D.decode(Path(f).read_bytes())
    h, w = img.shape[:2]
    ref = full.run(None, {"image": (img.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0][0]
    ref = (ref.transpose(1, 2, 0) * 255).astype(np.uint8)          # đúng DocTrPostProcess (cắt, không làm tròn)
    grid = gm.grid(img)
    ours = D.unwarp(img, grid, size_mode="same", border="black", interp="linear")
    diff = np.abs(ours.astype(np.int16) - ref.astype(np.int16))
    g2 = gm_area.grid(img)
    dpx = np.abs(g2 - grid).max() / 2 * 712                          # lệch lưới quy về lưới 712 px
    worst.append((diff.mean(), np.percentile(diff, 99)))
    print(f"{Path(f).name[:44]:44s} {diff.mean():4.2f} {np.percentile(diff, 99):5.1f} {diff.max():4d} | {dpx:5.2f}")
m, p = max(w[0] for w in worst), max(w[1] for w in worst)
print(f"WORST mean={m:.2f} p99={p:.1f} ->", "PASS" if m <= 1 and p <= 4 else "FAIL")
