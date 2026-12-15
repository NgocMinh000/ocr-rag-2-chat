"""So sánh nắn 1 lượt (E2E) với nắn 2 lượt (E2E2, engine có bước [7]) trên 100 ảnh test, cùng R0 (không nắn).

.venv/bin/python -I scripts/compare_passes.py [E2E] [E2E2]  -> bảng + runs/compare-passes.json
Cần runs/<V>/scores.jsonl (scripts/score.py) và manifest.json của từng ảnh.
"""
import csv, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
A, B = (sys.argv[1:3] + ["E2E", "E2E2"][len(sys.argv[1:3]):])[:2]
man = {r["image"]: r for r in csv.DictReader((ROOT / "testset/manifest.tsv").open(), delimiter="\t") if r["split"] == "test"}
load = lambda p: {r["image"]: r for r in map(json.loads, p.open())}
R0, SA, SB = load(RUNS / "R0/scores.jsonl"), load(RUNS / A / "scores.jsonl"), load(RUNS / B / "scores.jsonl")
get = lambda S, i, k="word_f1": (S.get(i) or {}).get(k)


def page(v, img):
    m = json.loads((RUNS / v / img.rsplit(".", 1)[0] / "manifest.json").read_text())
    p = (m["dewarp"]["pages"] or [{}])[0]
    return m, p


rows = []
for img in man:
    ma, pa = page(A, img)
    mb, pb = page(B, img)
    rows.append(dict(image=img, group=man[img]["group"], table=man[img]["table"] == "1",
                     reason_a=pa.get("reason") or ma["dewarp"]["skipped_reason"],
                     reason_b=pb.get("reason") or mb["dewarp"]["skipped_reason"],
                     passes=pb.get("passes", 0), refine=[r["reason"] for r in pb.get("refine") or []],
                     refine_c=[r.get("c") for r in pb.get("refine") or []],
                     d_after_a=pa.get("d_after"), d_after_b=pb.get("d_after"),
                     r0=get(R0, img), a=get(SA, img), b=get(SB, img),
                     teds0=get(R0, img, "teds"), teds_a=get(SA, img, "teds"), teds_b=get(SB, img, "teds"),
                     dw_a=ma["dewarp"]["seconds"], dw_b=mb["dewarp"]["seconds"],
                     job_a=ma["duration_seconds"], job_b=mb["duration_seconds"]))

print(f"## Quyết định ({B})\n")
print("lượt 1 giống", A, ":", sum(r["reason_a"] == r["reason_b"] for r in rows), "/", len(rows))
for r in rows:
    if r["reason_a"] != r["reason_b"]:
        print("  KHÁC", r["image"][:60], r["reason_a"], "->", r["reason_b"])
dw = [r for r in rows if r["reason_b"] == "dewarped"]
print(f"ảnh được nắn: {len(dw)}; nắn 2 lượt: {sum(r['passes'] == 2 for r in dw)}; "
      f"lượt 2 dừng ở: {dict(Counter(r['refine'][0] for r in dw if r['refine'] and r['passes'] == 1))}")

print(f"\n## Word F1 (điểm)\n\n| nhóm | n | R0 | {A} (1 lượt) | {B} (2 lượt) | Δ | tăng >2 | giảm >2 |\n|---|---|---|---|---|---|---|---|")
table = {}
for g, sel in (("B", lambda r: r["group"] == "B"), ("P", lambda r: r["group"] == "P"),
               ("D", lambda r: r["group"] == "D"), ("tất cả", lambda r: True),
               ("nắn 2 lượt", lambda r: r["passes"] == 2)):
    rs = [r for r in rows if sel(r) and None not in (r["r0"], r["a"], r["b"])]
    if not rs:
        continue
    r0, a, b = (100 * np.mean([r[k] for r in rs]) for k in ("r0", "a", "b"))
    up = sum(r["b"] - r["a"] > 0.02 for r in rs)
    down = sum(r["b"] - r["a"] < -0.02 for r in rs)
    table[g] = dict(n=len(rs), r0=r0, a=a, b=b, up=up, down=down)
    print(f"| {g} | {len(rs)} | {r0:.1f} | {a:.1f} | {b:.1f} | {b - a:+.1f} | {up} | {down} |")

print("\n## Ảnh thay đổi > 1 điểm (2 lượt so với 1 lượt)\n")
ch = sorted((r for r in rows if None not in (r["a"], r["b"]) and abs(r["b"] - r["a"]) > 0.01),
            key=lambda r: r["b"] - r["a"])
for r in ch:
    print(f"  {100 * (r['b'] - r['a']):+5.1f}  {r['image'][:62]:62s} passes={r['passes']} refine={r['refine']} "
          f"C2={r['refine_c']} F1 {100 * r['a']:.1f}->{100 * r['b']:.1f}")
unchanged = [r for r in rows if r["passes"] != 2 and None not in (r["a"], r["b"])]
noise = [abs(r["b"] - r["a"]) for r in unchanged]
print(f"\nảnh KHÔNG nắn lượt 2 ({len(unchanged)}): |Δ| trung bình {100 * np.mean(noise):.2f}, lớn nhất {100 * max(noise):.1f} "
      f"(dao động chạy lại, cùng input)")

tab = [r for r in rows if r["group"] == "B" and r["table"] and None not in (r["teds0"], r["teds_a"], r["teds_b"])]
print(f"TEDS B/table ({len(tab)}): R0 {100 * np.mean([r['teds0'] for r in tab]):.1f} -> {A} "
      f"{100 * np.mean([r['teds_a'] for r in tab]):.1f} -> {B} {100 * np.mean([r['teds_b'] for r in tab]):.1f}")

print("\n## Thời gian (giây)\n")
timing = {}
for name, sel in (("nắn 2 lượt", lambda r: r["passes"] == 2), ("nắn 1 lượt (lượt 2 dừng)", lambda r: r["passes"] == 1),
                  ("không nắn", lambda r: r["passes"] == 0)):
    rs = [r for r in rows if sel(r)]
    if not rs:
        continue
    da, db = np.array([r["dw_a"] for r in rs]), np.array([r["dw_b"] for r in rs])
    ja, jb = np.array([r["job_a"] for r in rs]), np.array([r["job_b"] for r in rs])
    timing[name] = dict(n=len(rs), dewarp_a_p50=float(np.median(da)), dewarp_b_p50=float(np.median(db)),
                        dewarp_b_p95=float(np.percentile(db, 95)), job_a=float(ja.sum()), job_b=float(jb.sum()))
    print(f"{name:26s} n={len(rs):3d} bước nắn p50 {np.median(da):.2f} -> {np.median(db):.2f}s (p95 {np.percentile(db, 95):.2f}s); "
          f"tổng job {ja.sum():.0f} -> {jb.sum():.0f}s")
ja, jb = sum(r["job_a"] for r in rows), sum(r["job_b"] for r in rows)
print(f"tổng 100 ảnh: job {ja:.0f} -> {jb:.0f}s ({100 * (jb / ja - 1):+.1f} %); "
      f"bước nắn {sum(r['dw_a'] for r in rows):.0f} -> {sum(r['dw_b'] for r in rows):.0f}s")
(RUNS / "compare-passes.json").write_text(json.dumps(dict(table=table, timing=timing, rows=rows), ensure_ascii=False, indent=1))
