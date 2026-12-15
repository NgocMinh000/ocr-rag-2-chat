"""Với mỗi khối chữ của đáp án (GT) bị thiếu trong phần text được chấm: tìm khối dự đoán (mọi loại) chứa nó.

/home/minhdn/ai/mineru-vietocr-test/.eval-venv/bin/python -I scripts/miss_blocks.py RUN LIST_FILE
"""
import importlib.util, json, pathlib, re, sys
from collections import Counter

spec = importlib.util.spec_from_file_location("ev", "/home/minhdn/ai/mineru-vietocr-test/scripts/eval_mdpbench.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
run, lst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
tot = Counter()
for name in filter(None, lst.read_text().split()):
    res = run / name.rsplit(".", 1)[0]
    p_text, _, _ = ev.pred_page(res)
    scored = Counter(ev.words(p_text))
    blocks = []
    for b in json.loads((res / "content_list.json").read_text()):
        s = " ".join(str(b.get(k) or "") for k in ("text", "table_body", "list_items", "image_caption", "table_caption"))
        s = re.sub(r"<[^>]+>", " ", s)
        blocks.append((b["type"], Counter(ev.words(ev.norm(s)))))
    dets = [b for b in ev.GT[name]["layout_dets"] if not b.get("ignore") and b.get("order") is not None]
    print("==", name[:70])
    for b in sorted(dets, key=lambda b: b["order"]):
        if b["category_type"] not in ev.TEXT_GT:
            continue
        gw = Counter(ev.words(ev.norm(b.get("text"))))
        n = sum(gw.values())
        if not n:
            continue
        miss = gw - scored
        m = sum(miss.values())
        if m / n < 0.3:
            continue
        best = max(blocks, key=lambda t: sum((miss & t[1]).values()), default=("-", Counter()))
        found = sum((miss & best[1]).values())
        where = best[0] if found >= 0.5 * m else "MẤT (không có trong kết quả)"
        tot[where] += m
        print(f"  GT {b['category_type']:14s} {m:3d}/{n:3d} từ thiếu -> {where:28s} | {ev.norm(b.get('text'))[:70]}")
print("\nTổng từ thiếu theo nơi nằm:", dict(tot))
