"""Probe PP-LCNet_x1_0_doc_ori inference strategies on Vietnamese pages with known rotations.

Cases: 40 MDPBench VI digital originals + 10 upright phone photos, each rotated 0/90/180/270.
Run: .eval-venv/bin/python -I scripts/probe_orientation.py
"""
import collections, json, pathlib, sys, time

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

R = pathlib.Path("/home/minhdn/ai/mineru-vietocr-test/orientation")
M = R.parent / "mdpbench"
ANGLES = [0, 90, 180, 270]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(str(R / "model/inference.onnx"), so, providers=["CPUExecutionProvider"])


def to_tensor(img, bgr):
    a = (np.asarray(img.convert("RGB"), np.float32) / 255.0 - MEAN) / STD
    if bgr:  # channel order applied to the normalized RGB pixels with RGB stats swapped too
        a = (np.asarray(img.convert("RGB"), np.float32)[..., ::-1] / 255.0 - MEAN[::-1]) / STD[::-1]
    return a.transpose(2, 0, 1)


def run(tensors):
    return sess.run(None, {"x": np.stack(tensors).astype(np.float32)})[0]


def center_crop(img, short=256, size=224):
    w, h = img.size; s = short / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = img.size; x, y = (w - size) // 2, (h - size) // 2
    return [img.crop((x, y, x + size, y + size))]


def full_page(img, size=224):
    im = img.copy(); im.thumbnail((size, size), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), "white"); canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return [canvas]


def tiles(img, short=448, size=224, keep=8):
    """Grid of 224 crops at higher resolution; keep the most 'inky' tiles (text-like content)."""
    w, h = img.size; s = short / min(w, h)
    im = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    gray = np.asarray(im.convert("L"), np.float32)
    W, H = im.size
    xs = np.linspace(0, W - size, max(1, int(np.ceil(W / size)) + 1)).astype(int)
    ys = np.linspace(0, H - size, max(1, int(np.ceil(H / size)) + 1)).astype(int)
    cand = []
    for y in ys:
        for x in xs:
            g = gray[y:y + size, x:x + size]
            ink = float((g < 128).mean())  # dark-pixel ratio
            cand.append((ink * (ink < 0.5), x, y))
    cand.sort(reverse=True)
    return [im.crop((x, y, x + size, y + size)) for _, x, y in cand[:keep]] + center_crop(img)


def predict(img, views, bgr=False, rot_tta=False):
    """Return probability over model classes [0,90,180,270] for the image as given."""
    ks = [0, 1, 2, 3] if rot_tta else [0]
    total = np.zeros(4)
    for k in ks:
        im = img.rotate(90 * k, expand=True)  # extra CCW rotation by 90k
        p = run([to_tensor(v, bgr) for v in views(im)])
        logp = np.log(np.clip(p, 1e-6, 1)).mean(axis=0)  # geometric mean over views
        # rotating CCW by 90k shifts the model's answer by k classes (sign fixed empirically below)
        total += np.roll(logp, -SHIFT * k)
    e = np.exp(total / len(ks)); return e / e.sum()


def load_cases():
    cases = []
    for f in sorted((R / "imgs").iterdir()):
        cases.append(("digital", f.name, ImageOps.exif_transpose(Image.open(f)).convert("RGB")))
    sel = [l.split("\t") for l in (M / "selection.tsv").read_text().splitlines()]
    for doc, orig, photo in sel:
        p = M / "images" / (f"rot_{photo}" if (M / "images" / f"rot_{photo}").exists() else photo)
        cases.append(("photo", p.name, ImageOps.exif_transpose(Image.open(p)).convert("RGB")))
    for i, (k, n, im) in enumerate(cases):  # downscale once for speed (model sees <=448 short side anyway)
        im.thumbnail((1600, 1600)); cases[i] = (k, n, im)
    return cases


SHIFT = 1
if __name__ == "__main__":
    cases = load_cases()
    # 1) calibrate label convention on digital pages: rotate CCW by 90 -> which class?
    probe = collections.Counter()
    for kind, name, im in cases[:40]:
        probe[int(np.argmax(run([to_tensor(v, False) for v in center_crop(im.rotate(90, expand=True))])[0]))] += 1
    ccw90_class = probe.most_common(1)[0][0]
    SHIFT = 1 if ccw90_class == 1 else -1  # class index the model gives a page turned 90° CCW
    print("label convention: page rotated 90° CCW ->", ANGLES[ccw90_class], "(counts", dict(probe), ")")
    expected = {a: (a // 90 * SHIFT) % 4 for a in ANGLES}  # CCW rotation a -> expected class index

    strategies = {
        "A1 center-crop RGB (official)": dict(views=center_crop, bgr=False),
        "A2 center-crop BGR (Kreuzberg)": dict(views=center_crop, bgr=True),
        "A3 full page letterbox": dict(views=full_page, bgr=False),
        "A4 multi-tile (8 ink tiles+center)": dict(views=tiles, bgr=False),
        "A5 center-crop + rot-TTA": dict(views=center_crop, bgr=False, rot_tta=True),
        "A6 multi-tile + rot-TTA": dict(views=tiles, bgr=False, rot_tta=True),
    }
    rows = {}
    for sname, kw in strategies.items():
        res = collections.defaultdict(list); confs = []; t0 = time.perf_counter(); n = 0
        for kind, name, im in cases:
            for a in ANGLES:
                p = predict(im.rotate(a, expand=True), **kw); n += 1
                ok = int(np.argmax(p)) == expected[a]
                res[(kind, a)].append(ok); confs.append((float(p.max()), ok, kind, a, name))
        dt = (time.perf_counter() - t0) / n * 1000
        acc = lambda k=None, a=None: np.mean([v for (kk, aa), vs in res.items() for v in vs if (k is None or kk == k) and (a is None or aa == a)])
        wrong = [c for c in confs if not c[1]]
        false_rot = sum(1 for c in confs if c[3] == 0 and not c[1])
        # safety: at what confidence threshold do all errors disappear, and how many correct rotations survive?
        thr = max([c[0] for c in wrong], default=0.0)
        kept = sum(1 for c in confs if c[1] and c[3] != 0 and c[0] > thr) / max(1, sum(1 for c in confs if c[3] != 0))
        rows[sname] = dict(acc=acc(), digital=acc("digital"), photo=acc("photo"),
                           a0=acc(None, 0), a90=acc(None, 90), a180=acc(None, 180), a270=acc(None, 270),
                           false_rot=false_rot, ms=dt, safe_thr=thr, recall_at_safe_thr=kept,
                           errors=[f"{c[4]}@{c[3]}({c[0]:.2f})" for c in wrong][:12])
        r = rows[sname]
        print(f"{sname:38s} all {r['acc']*100:5.1f}%  digital {r['digital']*100:5.1f}%  photo {r['photo']*100:5.1f}%  "
              f"0°/90/180/270 {r['a0']*100:4.0f}/{r['a90']*100:4.0f}/{r['a180']*100:4.0f}/{r['a270']*100:4.0f}  "
              f"xoay-nhầm-trang-thẳng {false_rot}  {dt:6.1f} ms/ảnh  ngưỡng-an-toàn {thr:.2f} (giữ {kept*100:.0f}% ca xoay đúng)")
    json.dump(rows, open(R / "probe_results.json", "w"), ensure_ascii=False, indent=1)
    for s, r in rows.items():
        if r["errors"]:
            print(s, "lỗi:", ", ".join(r["errors"]))
