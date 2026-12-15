"""Giai đoạn 1: tốc độ theo số luồng + so cubic/linear theo D'. .venv/bin/python -I tools/bench.py THREADS INTERP ẢNH..."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import dewarp as D
threads, interp = int(sys.argv[1]), sys.argv[2]
dw = D.Dewarper(ROOT / "models", threads=threads, interp=interp)
D.dewarp_image(Path(sys.argv[3]).read_bytes(), dw)  # warm-up
for f in sys.argv[3:]:
    data = Path(f).read_bytes()
    _, rep = D.dewarp_image(data, dw)
    print(json.dumps(dict(img=Path(f).name[:30], **{k: rep.get(k) for k in ("reason", "d", "d_after", "margin", "seconds", "t_det", "t_grid", "t_remap", "t_det_after")})))
