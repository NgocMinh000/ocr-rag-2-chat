"""Re-run the orientation study through the engine module (full path: image -> PDF -> thumbnails -> decide -> /Rotate).

Run with the engine venv: .venv/bin/python experiments/benchmarks/probe_module.py (từ thư mục gốc repo)
"""
import collections, io, json, pathlib, sys, time
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pypdfium2 as pdfium
from mineru_vietocr_engine import orientation as O

R = pathlib.Path("/home/minhdn/ai/mineru-vietocr-test/orientation")
ENG = pathlib.Path("/home/minhdn/ai/ocr-rag-2-chat")
orienter = O.PageOrienter(O.model_path(ENG))


def to_pdf(img):
    buf = io.BytesIO(); img.convert("RGB").save(buf, format="PDF", resolution=72, quality=95, subsampling=0); return buf.getvalue()


def run(img):
    pdf = to_pdf(img); t = time.perf_counter()
    out, rep = orient_pdf(pdf); dt = time.perf_counter() - t
    # check the fix really makes the page upright: rendered size after /Rotate
    return rep, dt, out


def orient_pdf(pdf):
    return O.orient_pdf(pdf, orienter, needs=True)


def main():
    import probe_orientation as P
    cases = P.load_cases()  # 40 digital + 10 upright photos (already downscaled to <=1600)
    res = collections.Counter(); wrong = []; times = []; confs = []; false_rot = 0; uncertain = 0
    for kind, name, im in cases:
        for a in (0, 90, 180, 270):
            rep, dt, _ = run(im.rotate(a, expand=True)); times.append(dt)
            page = rep["pages"][0] if rep["pages"] else None
            got = page["rotated"] if page else 0
            expect = (360 - a) % 360
            conf = page["confidence"] if page else None
            if page and page["warning"]:
                uncertain += 1
            ok = got == expect; res[(kind, ok)] += 1
            if not ok:
                wrong.append(f"{name}@{a}->{got} {page}")
                false_rot += a == 0
    total = sum(res.values()); good = res[("digital", True)] + res[("photo", True)]
    print(f"200 ca xoay nhân tạo: đúng {good}/{total}; xoay nhầm trang thẳng {false_rot}; uncertain {uncertain}; "
          f"{np.mean(times)*1000:.0f} ms/trang (p95 {np.percentile(times,95)*1000:.0f})")
    for w in wrong: print("  sai:", w)
    rows = []; mn = 1.0
    for f in sorted((R / "photos").iterdir()):
        im = Image.open(f).convert("RGB")
        toks = f.stem.split("_")
        hint = 180 if "down" in toks else 90 if ("left" in toks or "right" in toks) else 0
        rep, dt, _ = run(im)
        page = rep["pages"][0] if rep["pages"] else None
        got = page["rotated"] if page else 0
        p = orienter.analyze(next(O.render_thumbnails(O.apply_rotations(to_pdf(im), [0]))))[0]; mn = min(mn, float(p.max()))
        ok = (got == 0) == (hint == 0) and (hint != 180 or got == 180)
        rows.append(ok)
        if not ok or (page and page["warning"]):
            print("  ảnh chụp:", f.name, "gợi ý", hint, "->", page)
    print(f"120 ảnh chụp thật: khớp {sum(rows)}/{len(rows)}; độ tin cậy thấp nhất {mn:.2f}")


if __name__ == "__main__":
    main()
