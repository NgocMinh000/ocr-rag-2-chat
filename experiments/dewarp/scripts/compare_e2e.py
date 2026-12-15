"""So sánh lượt đầu-cuối của engine đã tích hợp (E2E) với lab: R0 (không nắn) và R2b (module độc lập).

.venv/bin/python -I scripts/compare_e2e.py [E2E]  -> bảng + runs/compare-e2e.json
Cần runs/E2E/scores.jsonl (scripts/score.py E2E) và manifest.json của từng ảnh trong runs/E2E/<stem>/.
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
V = sys.argv[1] if len(sys.argv) > 1 else "E2E"
man = {r["image"]: r for r in csv.DictReader((ROOT / "testset/manifest.tsv").open(), delimiter="\t") if r["split"] == "test"}
load = lambda p: {r["image"]: r for r in map(json.loads, p.open())}
R0, R2b, E = load(RUNS / "R0/scores.jsonl"), load(RUNS / "R2b/scores.jsonl"), load(RUNS / V / "scores.jsonl")
gate = load(RUNS / "gate-R2b-test.jsonl")
f1 = lambda S, i: (S.get(i) or {}).get("word_f1")

rows = []
for img in man:
    m = json.loads((RUNS / V / img.rsplit(".", 1)[0] / "manifest.json").read_text())
    dw, ori = m["dewarp"], m["orientation"]
    page = (dw["pages"] or [{}])[0]
    rows.append(dict(image=img, group=man[img]["group"], reason=page.get("reason") or dw["skipped_reason"],
                     lab_reason=gate[img]["reason"], d=page.get("d"), lab_d=gate[img].get("d"),
                     c=page.get("c"), lab_c=gate[img].get("c"),
                     rotated=[p["rotated"] for p in ori["pages"] if p["rotated"]],
                     corrected=(m.get("corrected") or {}).get("artifact"), dewarp_s=dw["seconds"],
                     page_s=page.get("seconds"), total_s=m["duration_seconds"],
                     r0=f1(R0, img), r2b=f1(R2b, img), e2e=f1(E, img),
                     teds0=(R0.get(img) or {}).get("teds"), teds=(E.get(img) or {}).get("teds")))

print(f"## {V}: quyết định so với lab R2b\n")
same = sum(r["reason"] == r["lab_reason"] for r in rows)
print(f"reason giống lab: {same}/{len(rows)}")
for r in rows:
    if r["reason"] != r["lab_reason"]:
        print(f"  KHÁC {r['image'][:60]:60s} engine={r['reason']} (D={r['d']}, C={r['c']}) lab={r['lab_reason']} (D={r['lab_d']}, C={r['lab_c']})")
print("phân bố:", dict(Counter((r["group"], r["reason"]) for r in rows)))
print("ảnh được xoay:", [(r["image"][:40], r["rotated"], r["reason"]) for r in rows if r["rotated"]])

print(f"\n## Word F1 (điểm)\n\n| nhóm | n | R0 | R2b (lab) | {V} | Δ so R0 | Δ so R2b | giảm >2 so R0 |\n|---|---|---|---|---|---|---|---|")
table = {}
for g in ("B", "P", "D"):
    rs = [r for r in rows if r["group"] == g and None not in (r["r0"], r["r2b"], r["e2e"])]
    a, b, c = (100 * np.mean([r[k] for r in rs]) for k in ("r0", "r2b", "e2e"))
    drops = [r for r in rs if r["e2e"] - r["r0"] < -0.02]
    table[g] = dict(n=len(rs), r0=a, r2b=b, e2e=c, drops=len(drops))
    print(f"| {g} | {len(rs)} | {a:.1f} | {b:.1f} | {c:.1f} | {c - a:+.1f} | {c - b:+.1f} | {len(drops)} |")
    for r in drops:
        print(f"    giảm: {r['image'][:60]} {100 * (r['e2e'] - r['r0']):+.1f} ({r['reason']})")
dev = sorted(rows, key=lambda r: -abs((r["e2e"] or 0) - (r["r2b"] or 0)))[:5]
print("lệch nhiều nhất so với R2b:", "; ".join(f"{r['image'][3:45]} {100 * ((r['e2e'] or 0) - (r['r2b'] or 0)):+.1f} ({r['reason']})" for r in dev))
tab = [r for r in rows if man[r["image"]]["group"] == "B" and man[r["image"]]["table"] == "1" and None not in (r["teds0"], r["teds"])]
print(f"TEDS B/table ({len(tab)}): R0 {100 * np.mean([r['teds0'] for r in tab]):.1f} -> {V} {100 * np.mean([r['teds'] for r in tab]):.1f}")

print("\n## Thời gian bước nắn trong engine (giây, gồm giải mã ảnh và mã hóa JPEG/PDF)\n")
by = defaultdict(list)
for r in rows:
    by["dewarped" if r["reason"] == "dewarped" else "flat/not_curved" if r["reason"] in ("flat", "not_curved") else r["reason"]].append(r["dewarp_s"])
timing = {}
for k, v in by.items():
    timing[k] = dict(n=len(v), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(max(v)))
    print(f"{k:18s} n={len(v):3d} p50={timing[k]['p50']:.2f}s p95={timing[k]['p95']:.2f}s max={timing[k]['max']:.2f}s")
corr_ok = all((r["corrected"] is not None) == (r["reason"] == "dewarped" or bool(r["rotated"])) for r in rows)
print(f"\ncorrected.jpg có đúng khi xoay/nắn: {corr_ok}; tổng thời gian job: {sum(r['total_s'] for r in rows):.0f}s, "
      f"trong đó nắn {sum(r['dewarp_s'] for r in rows):.0f}s")
(RUNS / "compare-e2e.json").write_text(json.dumps(dict(table=table, timing=timing, rows=rows), ensure_ascii=False, indent=1))
