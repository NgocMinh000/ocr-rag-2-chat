"""Giai đoạn 4: tạo đầu vào cho tập test (ngưỡng đã khoá).

R2: dewarp_image(mode="on") cho 100 ảnh -> data/R2-test/<stem>.png (chỉ ảnh được nắn), runs/gate-test.jsonl
R1: Paddle nguyên bản (graph đầy đủ, BGR/255 -> *255 -> uint8, cùng H×W, viền đen, không chặn mất chữ)
    cho 80 ảnh chụp -> data/R1-test/<stem>.png
.venv/bin/python -I scripts/make_variants.py
"""
import json, pathlib, sys

import cv2, numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import dewarp as D

rows = [l.split("\t") for l in (ROOT / "testset/manifest.tsv").read_text().splitlines()[1:]]
rows = [(r[0], r[2]) for r in rows if r[1] == "test"]
dw = D.Dewarper(ROOT / "models", threads=4)
full = D.session(ROOT / "models/uvdoc.onnx", "54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6", 4)
r1, r2 = ROOT / "data/R1-test", ROOT / "data/R2-test"
r1.mkdir(parents=True, exist_ok=True); r2.mkdir(parents=True, exist_ok=True)
with open(ROOT / "runs/gate-test.jsonl", "w") as fh:
    for name, group in rows:
        stem = name.rsplit(".", 1)[0]
        data = (ROOT / "data/upright" / f"{stem}.png").read_bytes()
        out, rep = D.dewarp_image(data, dw, mode="on")
        if rep["applied"]:
            (r2 / f"{stem}.png").write_bytes(out)
        fh.write(json.dumps(dict(image=name, group=group, **rep), ensure_ascii=False) + "\n")
        if group in "BP":
            img = D.decode(data)
            y = full.run(None, {"image": (img.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0][0]
            cv2.imwrite(str(r1 / f"{stem}.png"), (y.transpose(1, 2, 0) * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        print(group, stem[:55], rep["reason"], rep.get("d"), rep.get("c"), rep.get("margin"), rep.get("seconds"))
