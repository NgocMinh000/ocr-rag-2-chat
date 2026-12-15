"""Where do curved/bent photos lose words? Per GT block: word recall, position on page; per missing word: dropped vs misread."""
import collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_mdpbench as E
from rapidfuzz.distance import Levenshtein

def analyse(img):
    res = E.M / "results" / img.rsplit(".", 1)[0]
    page = E.GT[img.removeprefix("rot_")]
    from PIL import Image
    with Image.open(E.M / "images" / img) as im:  # GT polys are in original pixel coordinates (EXIF not applied)
        W, H = im.size
    pred_words = collections.Counter(E.words(E.pred_page(res)[0]))
    blocks = []
    for b in page["layout_dets"]:
        if b.get("ignore") or b["category_type"] not in E.TEXT_GT or not b.get("text"):
            continue
        ws = E.words(E.norm(b["text"]))
        if not ws: continue
        xs, ys = b["poly"][0::2], b["poly"][1::2]
        blocks.append((ws, sum(xs) / len(xs) / W, sum(ys) / len(ys) / H, b["category_type"]))
    # greedy word matching block by block
    avail = pred_words.copy(); tot = hit = 0; band = collections.defaultdict(lambda: [0, 0]); low = []
    for ws, cx, cy, cat in blocks:
        h = 0
        for w in ws:
            if avail[w] > 0: avail[w] -= 1; h += 1
        tot += len(ws); hit += h
        key = "giữa" if 0.3 <= cx <= 0.7 else "mép"
        vb = "trên" if cy < 0.33 else "giữa" if cy < 0.66 else "dưới"
        band[f"{vb}-{key}"][0] += h; band[f"{vb}-{key}"][1] += len(ws)
        if len(ws) >= 5 and h / len(ws) < 0.5: low.append((round(h / len(ws), 2), round(cx, 2), round(cy, 2), cat, " ".join(ws[:8])))
    # missing GT words: near-miss (misread, edit distance <= 2 to a leftover pred word) or dropped
    gt_all = collections.Counter(w for ws, *_ in blocks for w in ws)
    missing = gt_all - pred_words; extra = list((pred_words - gt_all).elements())
    near = sum(n for w, n in missing.items() if len(w) > 2 and any(Levenshtein.distance(w, x) <= max(1, len(w) // 4) for x in extra))
    nmiss = sum(missing.values())
    return dict(recall=hit / max(1, tot), gt_words=tot, missing=nmiss, misread=near, dropped=nmiss - near,
                extra=len(extra), band={k: f"{v[0]}/{v[1]}" for k, v in sorted(band.items())}, low_blocks=low[:6])

for img in sys.argv[1:]:
    r = analyse(img)
    print(f"\n== {img[:70]}\n recall {r['recall']*100:.1f}% ({r['gt_words']} từ GT) | thiếu {r['missing']}: đọc sai ~{r['misread']}, mất hẳn ~{r['dropped']} | từ thừa {r['extra']}")
    print(" theo vùng (khớp/tổng):", r["band"])
    for l in r["low_blocks"]: print("  khối recall thấp:", l)
