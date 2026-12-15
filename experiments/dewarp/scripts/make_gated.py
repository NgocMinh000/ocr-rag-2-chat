"""Tạo đầu vào lượt có cổng quyết định cho một split: data/<VARIANT>-<split>/<stem>.png + runs/gate-<VARIANT>-<split>.jsonl
.venv/bin/python -I scripts/make_gated.py R2b test
"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import dewarp as D
variant, split = sys.argv[1], sys.argv[2]
rows = [l.split("\t") for l in (ROOT / "testset/manifest.tsv").read_text().splitlines()[1:]]
rows = [(r[0], r[2]) for r in rows if r[1] == split]
dw = D.Dewarper(ROOT / "models", threads=4)
out_dir = ROOT / f"data/{variant}-{split}"; out_dir.mkdir(parents=True, exist_ok=True)
with open(ROOT / f"runs/gate-{variant}-{split}.jsonl", "w") as fh:
    for name, group in rows:
        stem = name.rsplit(".", 1)[0]
        data = (ROOT / "data/upright" / f"{stem}.png").read_bytes()
        out, rep = D.dewarp_image(data, dw, mode="on")
        if rep["applied"]:
            (out_dir / f"{stem}.png").write_bytes(out)
        fh.write(json.dumps(dict(image=name, group=group, **rep), ensure_ascii=False) + "\n")
        print(group, stem[:55], rep["reason"], rep.get("margin"), rep.get("seconds"), flush=True)
