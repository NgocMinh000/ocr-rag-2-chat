"""Chấm điểm các lượt chạy server bằng hàm của mineru-vietocr-test/scripts/eval_mdpbench.py.

/home/minhdn/ai/mineru-vietocr-test/.eval-venv/bin/python -I scripts/score.py R0c R1c ...
-> runs/<VARIANT>/scores.jsonl. Ảnh "skipped" lấy điểm của BASE (mặc định R0 cùng hậu tố: R0c/R0).
"""
import importlib.util, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", "/home/minhdn/ai/mineru-vietocr-test/scripts/eval_mdpbench.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)


def score(img, res):
    g_text, g_tab, _ = ev.gt_page(img)
    if not (res / "content_list.json").exists():
        return dict(status="missing")
    p_text, p_tab, _ = ev.pred_page(res)
    gw, pw = ev.words(g_text), ev.words(p_text)
    return dict(status="ok", gt_words=len(gw),
                word_f1=ev.f1(gw, pw) if gw else None,
                base_f1=ev.f1([ev.strip_marks(w) for w in gw], [ev.strip_marks(w) for w in pw]) if gw else None,
                text_ned=ev.Levenshtein.normalized_distance(g_text, p_text) if gw else None,
                teds=ev.match_tables(g_tab, p_tab, ev.teds), n_tab=len(g_tab))


for variant in sys.argv[1:]:
    base = "R0c" if variant.endswith("c") else "R0"
    rows = []
    for line in (ROOT / "runs" / variant / "timing.tsv").read_text().splitlines()[1:]:
        img, status, secs, _ = line.split("\t")
        src = variant if status != "skipped" else base
        r = score(img, ROOT / "runs" / src / img.rsplit(".", 1)[0])
        rows.append(dict(image=img, run_status=status, seconds=float(secs), from_run=src, **r))
    with open(ROOT / "runs" / variant / "scores.jsonl", "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    ok = [r for r in rows if r.get("word_f1") is not None]
    print(variant, len(rows), "rows; mean word_f1", round(sum(r["word_f1"] for r in ok) / max(1, len(ok)), 4))
