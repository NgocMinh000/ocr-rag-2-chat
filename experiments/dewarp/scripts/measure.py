"""Đo D, C, lost_by_margin, D' cho một split (chạy chế độ force: bỏ qua cổng [1][2][5], vẫn giữ [3]).

.venv/bin/python -I scripts/measure.py calib|test   -> runs/measure-<split>.jsonl, data/force-<split>/*.png
Ảnh force chỉ ghi cho ảnh chụp (B/P) khi không bị content_loss.
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import dewarp as D

split = sys.argv[1]
rows = [dict(zip(h := None or ["image", "split", "group", "category", "bend", "rotated", "screen", "table", "doc", "tags"], l.split("\t")))
        for l in (ROOT / "testset/manifest.tsv").read_text().splitlines()[1:]]
rows = [r for r in rows if r["split"] == split]
dw = D.Dewarper(ROOT / "models", threads=4)
out_dir = ROOT / f"data/force-{split}"; out_dir.mkdir(parents=True, exist_ok=True)
(ROOT / "runs").mkdir(exist_ok=True)
with open(ROOT / f"runs/measure-{split}.jsonl", "w") as fh:
    for r in rows:
        stem = r["image"].rsplit(".", 1)[0]
        data = (ROOT / "data/upright" / f"{stem}.png").read_bytes()
        out, rep = D.dewarp_image(data, dw, mode="force")
        if rep["applied"] and r["group"] in "BP":
            (out_dir / f"{stem}.png").write_bytes(out)
        fh.write(json.dumps(dict(image=r["image"], group=r["group"], **rep), ensure_ascii=False) + "\n")
        print(r["group"], stem[:50], rep["reason"], rep.get("d"), rep.get("c"), rep.get("d_after"), rep.get("lost_by_margin"))
