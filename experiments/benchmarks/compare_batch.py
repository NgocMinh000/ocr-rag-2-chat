"""Summarise batch-size benchmark: speed, VRAM, and whether text output changed vs batch 16."""
import csv, difflib, pathlib, sys

OUT = pathlib.Path(sys.argv[1])
rows = [r for r in csv.DictReader(open(OUT / "timing.tsv"), delimiter="\t") if r["batch"] != "ALLDONE"]
vram = {r["batch"]: r["peak_vram_mib"] for r in csv.DictReader(open(OUT / "vram.tsv"), delimiter="\t")}


def md(r):
    p = OUT / f"data-bs{r['batch']}" / "jobs" / r["job_id"] / "attempt-1" / "result" / "document.md"
    return p.read_text(encoding="utf-8") if p.exists() else None


base = {r["doc"]: r for r in rows if r["batch"] == "16"}
docs = list(dict.fromkeys(r["doc"] for r in rows))
sizes = list(dict.fromkeys(r["batch"] for r in rows))
print(f"{'batch':>6s} " + " ".join(f"{d[:22]:>24s}" for d in docs) + f" {'tổng':>8s} {'VRAM đỉnh':>10s}")
for bs in sizes:
    cells, total = [], 0.0
    for d in docs:
        r = next((x for x in rows if x["batch"] == bs and x["doc"] == d), None)
        if not r:
            cells.append(f"{'-':>24s}"); continue
        sec = float(r["seconds"]); total += sec
        speed = float(base[d]["seconds"]) / sec if d in base else 1
        same = ""
        if bs != "16" and d in base:
            a, b = md(base[d]), md(r)
            if a is None or b is None:
                same = " ?"
            elif a == b:
                same = " ="
            else:
                same = f" ≠{difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()*100:.1f}%"
        cells.append(f"{sec:6.1f}s x{speed:4.2f}{same:>8s}{r['status'][:4]:>5s}")
    print(f"{bs:>6s} " + " ".join(f"{c:>24s}" for c in cells) + f" {total:7.1f}s {vram.get(bs, '?'):>8s}MiB")
print("\n'=' : document.md giống hệt batch 16; '≠x%' : độ giống so với batch 16")
