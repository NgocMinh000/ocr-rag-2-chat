"""Giai đoạn 4 – so sánh theo cặp các lượt chạy test với R0 và kiểm tiêu chí nghiệm thu.

.venv/bin/python -I scripts/compare_runs.py [R1 R2 R2b]  -> in bảng markdown + runs/compare-test.json
Gate của từng lượt: R2 -> runs/gate-test.jsonl, R2b -> runs/gate-R2b-test.jsonl (R1 = force, không có gate).
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
GATES = {"R2": RUNS / "gate-test.jsonl", "R2b": RUNS / "gate-R2b-test.jsonl"}
DROP = 0.02          # "bị giảm" = ΔF1 < -2 điểm


def load_scores(v):
    p = RUNS / v / "scores.jsonl"
    return {r["image"]: r for r in map(json.loads, p.open())} if p.exists() else {}


def load_gate(v):
    p = GATES.get(v)
    return {r["image"]: r for r in map(json.loads, p.open())} if p and p.exists() else {}


man = {r["image"]: r for r in csv.DictReader((ROOT / "testset/manifest.tsv").open(), delimiter="\t")
       if r["split"] == "test"}
R0 = load_scores("R0")


def f1(s, img):
    r = s.get(img)
    return None if r is None or r.get("word_f1") is None else r["word_f1"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return (100 * sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


def subgroups(img):
    m = man[img]
    yield "all"
    yield m["group"]
    if m["group"] == "B":
        yield f"B/{m['bend']}"
        if m["table"] == "1":
            yield "B/table"
    yield f"{m['group']}/{m['category']}"


out = {}
variants = sys.argv[1:] or ["R1", "R2", "R2b"]
print(f"R0: {len(R0)} ảnh có điểm\n")
for v in variants:
    S, G = load_scores(v), load_gate(v)
    if not S:
        print(f"## {v}: chưa có scores.jsonl\n"); continue
    rows = []
    for img in S:
        a, b = f1(R0, img), f1(S, img)
        if a is None or b is None or img not in man:
            continue
        g = G.get(img, {})
        rows.append(dict(image=img, group=man[img]["group"], r0=a, run=b, d=b - a,
                         reason=g.get("reason", "force" if v == "R1" else "?"),
                         applied=g.get("applied", S[img]["run_status"] != "skipped"),
                         teds0=R0[img].get("teds"), teds=S[img].get("teds"), seconds=g.get("seconds")))
    agg = defaultdict(list)
    for r in rows:
        for k in subgroups(r["image"]):
            agg[k].append(r)
    print(f"## {v} so với R0 (Word F1, điểm)\n")
    print("| nhóm | n | R0 | " + v + " | Δ | nắn | giảm >2 |\n|---|---|---|---|---|---|---|")
    table = {}
    for k in sorted(agg, key=lambda k: (k != "all", "/" in k, k)):
        rs = agg[k]
        m0, m1 = mean([r["r0"] for r in rs])[0], mean([r["run"] for r in rs])[0]
        n_app = sum(r["applied"] for r in rs)
        n_drop = sum(r["d"] < -DROP for r in rs)
        table[k] = dict(n=len(rs), r0=m0, run=m1, delta=m1 - m0, applied=n_app, drops=n_drop)
        if k.count("/") and k.split("/")[1] not in ("bend-in", "bend-out", "table") and len(rs) < 3:
            continue
        print(f"| {k} | {len(rs)} | {m0:.1f} | {m1:.1f} | {m1 - m0:+.1f} | {n_app} | {n_drop} |")
    tab = [r for r in agg.get("B/table", []) if r["teds0"] is not None and r["teds"] is not None]
    t0, t1 = mean([r["teds0"] for r in tab])[0], mean([r["teds"] for r in tab])[0]
    print(f"\nTEDS B/table ({len(tab)} ảnh có bảng GT): R0 {t0:.1f} → {v} {t1:.1f} ({t1 - t0:+.1f})")
    reasons = Counter((r["group"], r["reason"]) for r in rows)
    if G:
        print("reason:", ", ".join(f"{g}:{k}={n}" for (g, k), n in sorted(reasons.items())))
    drops = sorted((r for r in rows if r["d"] < -DROP), key=lambda r: r["d"])
    print(f"\nẢnh giảm > 2 điểm ({len(drops)}):")
    for r in drops:
        print(f"  {r['d'] * 100:+6.1f}  {r['group']} {r['reason']:12s} {r['image']}")
    gains = sorted(rows, key=lambda r: -r["d"])[:5]
    print("Tăng nhiều nhất:", "; ".join(f"{r['image'][3:40]} {r['d'] * 100:+.1f}" for r in gains))
    print()
    out[v] = dict(table=table, teds=dict(n=len(tab), r0=t0, run=t1), reasons={f"{g}:{k}": n for (g, k), n in reasons.items()},
                  drops=[dict(image=r["image"], delta=r["d"], reason=r["reason"]) for r in drops], rows=rows)

# "trần" số: F1 của trang số gốc so với ảnh chụp của cùng tài liệu
digital = {man[i]["doc"]: f1(R0, i) for i in man if man[i]["group"] == "D"}
print("## Khoảng cách tới trần trang số (cùng tài liệu, chỉ ảnh B có bản số)\n")
for v in ["R0"] + [v for v in variants if v in out]:
    S = R0 if v == "R0" else load_scores(v)
    gaps = [digital[man[i]["doc"]] - f1(S, i) for i in man
            if man[i]["group"] == "B" and digital.get(man[i]["doc"]) is not None and f1(S, i) is not None]
    if gaps:
        print(f"{v}: n={len(gaps)}, khoảng cách trung bình {100 * np.mean(gaps):.1f} điểm")
        out.setdefault("ceiling", {})[v] = dict(n=len(gaps), gap=100 * float(np.mean(gaps)))
(RUNS / "compare-test.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
