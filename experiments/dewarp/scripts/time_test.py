"""Tiêu chí 11–12: đo thời gian dewarp_image (4 luồng, CPU) và peak RSS trên 100 ảnh test.

Chạy khi server không xử lý job (CPU rảnh):
.venv/bin/python -I scripts/time_test.py  -> runs/timing-test.jsonl + tóm tắt p50/p95/max theo reason
"""
import csv, json, resource, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dewarp as D  # noqa: E402

imgs = [r["image"] for r in csv.DictReader((ROOT / "testset/manifest.tsv").open(), delimiter="\t") if r["split"] == "test"]
dw = D.Dewarper(ROOT / "models", threads=4)
src = lambda i: ROOT / "data/upright" / (i.rsplit(".", 1)[0] + ".png")
D.dewarp_image(src(imgs[0]).read_bytes(), dw)  # warm-up
rows = []
for i in imgs:
    data = src(i).read_bytes()
    t = time.perf_counter()
    _, rep = D.dewarp_image(data, dw)
    rows.append(dict(image=i, reason=rep["reason"], wall=time.perf_counter() - t,
                     **{k: rep.get(k) for k in ("t_det", "t_grid", "t_remap", "t_det_after")}))
(ROOT / "runs/timing-test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
groups = {"flat (flat/not_curved)": [r["wall"] for r in rows if r["reason"] in ("flat", "not_curved")],
          "dewarped": [r["wall"] for r in rows if r["reason"] == "dewarped"],
          "other (content_loss/no_gain)": [r["wall"] for r in rows if r["reason"] in ("content_loss", "no_gain")]}
for k, v in groups.items():
    if v:
        print(f"{k:30s} n={len(v):3d} p50={np.percentile(v, 50):.2f}s p95={np.percentile(v, 95):.2f}s max={max(v):.2f}s")
dew = [r for r in rows if r["reason"] == "dewarped"]
for k in ("t_det", "t_grid", "t_remap", "t_det_after"):
    print(f"  dewarped {k:12s} p50={np.median([r[k] for r in dew]):.2f}s")
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
