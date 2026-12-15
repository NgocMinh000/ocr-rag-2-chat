"""Evaluate engine output against MDPBench ground truth (Vietnamese subset).

Metrics per page (simplified OmniDocBench-style, header/footer/page numbers ignored):
  text_ned   order-aware normalized edit distance of all text (lower is better)
  word_f1    order-free word F1 (case-insensitive)
  base_f1    same, after stripping diacritics (letters right, accents ignored)
  dia_err    share of GT words with diacritics recognised with wrong/missing marks
  teds       mean TEDS over GT tables (greedy best match; missing table = 0)
  teds_s     structure-only TEDS
  eq_ned     normalized edit distance of display formulas (LaTeX, whitespace removed)
Run with the eval venv: .eval-venv/bin/python -I scripts/eval_mdpbench.py
"""
import collections, html, json, pathlib, re, sys, unicodedata

from apted import APTED, Config
from apted.helpers import Tree
from lxml import etree
from rapidfuzz.distance import Levenshtein

M = pathlib.Path("/home/minhdn/ai/mineru-vietocr-test/mdpbench")
GT = {p["page_info"]["image_path"]: p for p in json.load(open(M / "raw/MDPBench_public.json"))}
TEXT_GT = {"title", "text_block", "figure_caption", "table_caption", "table_footnote",
           "figure_footnote", "equation_caption", "code_txt", "reference", "text_mask"}
WORD = re.compile(r"[0-9A-Za-zÀ-ỹĐđ]+")


def norm(s):
    s = html.unescape(unicodedata.normalize("NFC", s or ""))
    s = re.sub(r"\$+([^$]*)\$+", r"\1", s)          # inline math markers
    s = re.sub(r"[#*_`>|]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_marks(w):
    w = w.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")


def words(s):
    return [w.lower() for w in WORD.findall(s)]


def f1(a, b):
    a, b = collections.Counter(a), collections.Counter(b)
    inter = sum((a & b).values())
    if not a and not b:
        return 1.0
    p, r = inter / max(1, sum(b.values())), inter / max(1, sum(a.values()))
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def dia_err(gt_words, pr_words):
    g, p = collections.Counter(gt_words), collections.Counter(pr_words)
    miss, extra = g - p, collections.Counter()
    for w, n in (p - g).items():
        extra[strip_marks(w)] += n
    marked = sum(n for w, n in g.items() if strip_marks(w) != w)
    bad, examples = 0, []
    for w, n in miss.most_common():
        if strip_marks(w) != w and extra.get(strip_marks(w)):
            k = min(n, extra[strip_marks(w)]); bad += k; extra[strip_marks(w)] -= k
            alt = next((x for x in (p - g) if strip_marks(x) == strip_marks(w)), "?")
            examples.append(f"{w}→{alt}")
    return bad / max(1, marked), examples


# ---------------- TEDS (Zhong et al. 2020, PubTabNet) ----------------
class TNode(Tree):
    def __init__(self, tag, colspan=None, rowspan=None, content=None, *children):
        self.tag, self.colspan, self.rowspan, self.content = tag, colspan, rowspan, content
        self.children = list(children)

    def bracket(self):
        return "{" + self.tag + "".join(c.bracket() for c in self.children) + "}"


class TConfig(Config):
    def __init__(self, structure_only):
        self.structure_only = structure_only

    def rename(self, a, b):
        if a.tag != b.tag or a.colspan != b.colspan or a.rowspan != b.rowspan:
            return 1.0
        if a.tag == "td" and not self.structure_only:
            if a.content or b.content:
                return Levenshtein.normalized_distance(a.content, b.content)
        return 0.0

    def children(self, n):
        return n.children


def table_tree(html_str):
    html_str = re.sub(r"<th(\s|>)", r"<td\1", html_str or "").replace("</th>", "</td>")
    root = etree.HTML(f"<html><body>{html_str}</body></html>")
    tab = root.find(".//table") if root is not None else None
    if tab is None:
        return None, 0

    def build(el):
        if el.tag == "td":
            txt = norm("".join(el.itertext()))
            return TNode("td", int(el.get("colspan", 1)), int(el.get("rowspan", 1)), txt)
        return TNode(el.tag, None, None, None, *[build(c) for c in el if c.tag in ("tr", "td")])

    rows = tab.findall(".//tr")
    t = TNode("table", None, None, None, *[build(r) for r in rows])
    return t, sum(1 for _ in tab.iter("td")) + len(rows) + 1


def teds(gt_html, pr_html, structure_only=False):
    g, ng = table_tree(gt_html)
    p, np_ = table_tree(pr_html)
    if g is None or p is None:
        return 0.0
    dist = APTED(g, p, TConfig(structure_only)).compute_edit_distance()
    return 1.0 - dist / max(ng, np_)


# ---------------- page extraction ----------------
def gt_page(img):
    dets = [b for b in GT[img.removeprefix("rot_")]["layout_dets"] if not b.get("ignore")]
    ordered = sorted([b for b in dets if b.get("order") is not None], key=lambda b: b["order"])
    text = " ".join(norm(b.get("text")) for b in ordered if b["category_type"] in TEXT_GT)
    tables = [b.get("html") for b in ordered if b["category_type"] == "table" and b.get("html")]
    eqs = [b.get("latex") or b.get("text") for b in ordered if b["category_type"] == "equation_isolated"]
    return text, tables, eqs


def pred_page(res):
    cl = json.loads((res / "content_list.json").read_text(encoding="utf-8"))
    parts, tables, eqs = [], [], []
    for b in cl:
        t = b.get("type")
        if t in ("header", "footer", "page_number", "aside_text", "page_footnote", "discarded"):
            continue
        if t == "table":
            parts += b.get("table_caption") or []
            tables.append(b.get("table_body") or "")
            parts += b.get("table_footnote") or []
        elif t == "image":
            parts += (b.get("image_caption") or []) + (b.get("image_footnote") or [])
        elif t == "equation":
            eqs.append(b.get("text") or "")
        elif t == "list":
            parts += b.get("list_items") or []
        else:
            parts.append(b.get("text") or "")
    return " ".join(norm(x) for x in parts), tables, eqs


def match_tables(gt, pr, fn):
    """Greedy best-score matching; unmatched GT tables score 0."""
    if not gt:
        return None
    pairs = sorted(((fn(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pr)), reverse=True)
    used_g, used_p, scores = set(), set(), {}
    for s, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i); used_p.add(j); scores[i] = s
    return sum(scores.get(i, 0.0) for i in range(len(gt))) / len(gt)


def eq_norm(s):
    s = re.sub(r"^\s*\$+|\$+\s*$", "", s or "")
    s = re.sub(r"\\(left|right|displaystyle|,|;|!|quad|qquad)", "", s)
    return re.sub(r"\s+", "", s)


def main():
    timing = {}
    for tf in ("timing.tsv", "timing_rot.tsv"):
        if not (M / "results" / tf).exists():
            continue
        for line in (M / "results" / tf).read_text().splitlines()[1:]:
            p = line.split("\t")
            if len(p) == 4:
                timing[p[0]] = (p[1], float(p[2]))
    sel = [l.split("\t") for l in (M / "selection.tsv").read_text().splitlines()]
    rows = []
    for doc, orig, photo in sel:
        variants = [("digital", orig), ("photo", photo)]
        if f"rot_{photo}" in timing:
            variants.append(("photo+xoay", f"rot_{photo}"))
        for kind, img in variants:
            res = M / "results" / img.rsplit(".", 1)[0]
            r = dict(doc=doc, kind=kind, image=img, status=timing.get(img, ("missing",))[0],
                     seconds=timing.get(img, (None, None))[1])
            g_text, g_tab, g_eq = gt_page(img)
            if not (res / "content_list.json").exists():
                rows.append(r); continue
            p_text, p_tab, p_eq = pred_page(res)
            gw, pw = words(g_text), words(p_text)
            r.update(
                gt_chars=len(g_text), gt_words=len(gw),
                text_ned=Levenshtein.normalized_distance(g_text, p_text),
                word_f1=f1(gw, pw), base_f1=f1([strip_marks(w) for w in gw], [strip_marks(w) for w in pw]),
                n_tab=f"{len(p_tab)}/{len(g_tab)}", n_eq=f"{len(p_eq)}/{len(g_eq)}",
                teds=match_tables(g_tab, p_tab, teds),
                teds_s=match_tables(g_tab, p_tab, lambda a, b: teds(a, b, True)),
                eq_ned=(sum(min(Levenshtein.normalized_distance(eq_norm(g), eq_norm(p)) for p in p_eq) if p_eq else 1.0
                            for g in g_eq) / len(g_eq)) if g_eq else None,
            )
            r["dia_err"], r["dia_examples"] = dia_err(gw, pw)
            if not gw:  # page has no running text in GT (table-only): text metrics meaningless
                for k in ("text_ned", "word_f1", "base_f1", "dia_err"):
                    r[k] = None
            rows.append(r)
    json.dump(rows, open(M / "results/evaluation.json", "w"), ensure_ascii=False, indent=1)

    pct = lambda v: "   -  " if v is None else f"{v*100:5.1f}%"
    print(f"{'tài liệu':22s} {'loại':10s} {'giây':>5s} {'NED↓':>6s} {'wordF1':>6s} {'F1 bỏ dấu':>9s} {'sai dấu':>7s} {'bảng':>5s} {'TEDS':>6s} {'TEDS-S':>6s} {'CT':>4s} {'CT NED↓':>7s}")
    for r in rows:
        if "gt_words" not in r:
            print(f"{r['doc']:22s} {r['kind']:7s} {r['status']}"); continue
        print(f"{r['doc'][3:]:22s} {r['kind']:10s} {r['seconds'] or 0:5.1f} {pct(r['text_ned'])} {pct(r['word_f1'])} {pct(r['base_f1']):>9s} "
              f"{pct(r['dia_err']):>7s} {r['n_tab']:>5s} {pct(r['teds'])} {pct(r['teds_s'])} {r['n_eq']:>4s} {pct(r['eq_ned']):>7s}")
    print()
    rot_docs = {r["doc"] for r in rows if r["kind"] == "photo+xoay"}
    groups = [("digital", lambda r: r["kind"] == "digital"),
              ("photo", lambda r: r["kind"] == "photo"),
              ("photo*", lambda r: r["kind"] == "photo+xoay" or (r["kind"] == "photo" and r["doc"] not in rot_docs))]
    for kind, pick in groups:
        sub = [r for r in rows if pick(r) and "gt_words" in r]
        avg = lambda k: (lambda v: sum(v) / len(v) if v else None)([r[k] for r in sub if r.get(k) is not None])
        print(f"TRUNG BÌNH {kind:8s} ({len(sub)} trang): NED {pct(avg('text_ned'))}  wordF1 {pct(avg('word_f1'))}  "
              f"F1 bỏ dấu {pct(avg('base_f1'))}  sai dấu {pct(avg('dia_err'))}  TEDS {pct(avg('teds'))}  TEDS-S {pct(avg('teds_s'))}  "
              f"CT NED {pct(avg('eq_ned'))}  thời gian {sum(r['seconds'] or 0 for r in sub):.0f}s")
    print("photo* = ảnh chụp, nhưng 3 ảnh bị xoay đã được xoay thẳng trước khi đưa vào engine")
    print()
    for r in rows:
        if r.get("dia_examples"):
            print(f"{r['doc'][3:]:22s} {r['kind']:7s} ví dụ sai dấu: {', '.join(r['dia_examples'][:6])}")


if __name__ == "__main__":
    main()
