"""Chia 160 ảnh tiếng Việt của MDPBench public thành bộ kiểm thử và bộ hiệu chỉnh.

Kiểm thử (test): 50 ảnh cong (B), 30 ảnh chụp không cong (P), 20 trang số (D).
Hiệu chỉnh (calib): phần còn lại (25 B, 15 P, 20 D), chỉ dùng để chọn ngưỡng.

Chọn phân tầng, tất định (seed cố định), luôn giữ các ảnh đã phân tích trước đó.
.venv/bin/python -I scripts/select_testset.py MDPBench_public.json testset/
"""
import collections, json, pathlib, random, sys

SEED = 20261207
KEEP = {  # ảnh đã có số liệu/ảnh minh hoạ trước đây
    "vi_academicpaper_20_bend-out_indoor_shadow_wrinkle_top.jpg",
    "vi_book_49_bend-in_blur_crease_indoor_light_top.jpg",
    "vi_exampaper_1_bend-in_blur_down_outdoor_shadow_light_wrinkle.jpg",
    "vi_financialreport_47_bend-in_outdoor_right.jpg",
    "vi_magazine_34_bend-in_indoor_shadow_light_top.jpg",
    "vi_textbook_31_bend-out_crease_indoor_top.jpg",
    "vi_financialreport_46_blur_crease_indoor_top.jpg",
    "vi_report_30_crease_hold_outdoor_light_top.jpg",
    "vi_textbook_39_outdoor_top.jpg",
    "vi_slide_11_blur_down_indoor_screen.jpg",
}
ROT = {"down", "left", "right"}


def info(page):
    name = page["page_info"]["image_path"]
    stem = name.rsplit(".", 1)[0]
    parts = stem.split("_")
    tags = parts[3:]
    group = "D" if not tags else ("B" if any(t.startswith("bend") for t in tags) else "P")
    return dict(
        image=name, group=group, category=parts[1], doc=f"{parts[0]}_{parts[1]}_{parts[2]}",
        bend=next((t for t in tags if t.startswith("bend")), "-"),
        rotated=int(bool(ROT & set(tags))), screen=int("screen" in tags),
        table=int(any(b.get("category_type") == "table" for b in page.get("layout_dets", []))),
        tags=",".join(tags) or "-")


def stratified(items, n, key, keep, rng):
    """Proportional allocation per stratum (largest remainder), keep-set always included."""
    strata = collections.defaultdict(list)
    for it in items:
        strata[key(it)].append(it)
    quota = {k: n * len(v) / len(items) for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - alloc[k], reverse=True)[: n - sum(alloc.values())]:
        alloc[k] += 1
    chosen = []
    for k, v in sorted(strata.items()):
        must = [it for it in v if it["image"] in keep]
        rest = [it for it in v if it["image"] not in keep]
        rng.shuffle(rest)
        chosen += (must + rest)[: max(alloc[k], len(must))]
    # rebalance if keep-set overflowed a stratum
    extra = len(chosen) - n
    if extra > 0:
        drop = [it for it in chosen if it["image"] not in keep][-extra:]
        chosen = [it for it in chosen if it not in drop]
    return chosen


def main():
    pages = json.load(open(sys.argv[1]))
    out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    vi = [info(p) for p in pages if p["page_info"]["image_path"].startswith("vi_")]
    rng = random.Random(SEED)
    by = collections.defaultdict(list)
    for it in vi:
        by[it["group"]].append(it)
    test = stratified(by["B"], 50, lambda i: (i["bend"], i["table"], i["rotated"]), KEEP, rng)
    test += stratified(by["P"], 30, lambda i: (i["screen"], i["rotated"]), KEEP, rng)
    # D: ưu tiên bản số của các tài liệu đã có ảnh chụp trong bộ test (để có "trần" so sánh)
    docs = collections.Counter(i["doc"] for i in test)
    d_pool = sorted(by["D"], key=lambda i: (-docs[i["doc"]], rng.random()))
    test += d_pool[:20]
    names = {i["image"] for i in test}
    for it in vi:
        it["split"] = "test" if it["image"] in names else "calib"
    cols = ["image", "split", "group", "category", "bend", "rotated", "screen", "table", "doc", "tags"]
    with open(out / "manifest.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for it in sorted(vi, key=lambda i: (i["split"] != "test", i["group"], i["image"])):
            fh.write("\t".join(str(it[c]) for c in cols) + "\n")
    for split in ("test", "calib"):
        rows = [i for i in vi if i["split"] == split]
        c = collections.Counter(i["group"] for i in rows)
        b = [i for i in rows if i["group"] == "B"]
        print(split, dict(c), "| B bend-in/out", collections.Counter(i["bend"] for i in b),
              "table", sum(i["table"] for i in b), "rot", sum(i["rotated"] for i in b),
              "| P screen", sum(i["screen"] for i in rows if i["group"] == "P"),
              "rot", sum(i["rotated"] for i in rows if i["group"] == "P"),
              "| D with photo in split", sum(1 for i in rows if i["group"] == "D" and docs[i["doc"]]))
        print("   B categories", dict(collections.Counter(i["category"] for i in b)))


main()
