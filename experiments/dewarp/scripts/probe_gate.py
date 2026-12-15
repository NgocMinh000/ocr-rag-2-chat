"""Nghiên cứu cổng quyết định (CPU). Với mỗi ảnh đã xoay thẳng:

1. UVDoc-grid -> lưới thô 45x31; curv = p95 lệch so với homography (‰).
2. PP-OCRv5 mobile det trên ảnh gốc -> các vùng chữ (component của prob map > 0.3).
   drop = tỉ lệ diện tích chữ nằm trong vùng có điểm "fast" (trung bình prob trong minAreaRect)
   < 0.5, tức là các dòng mà bộ DB của MinerU sẽ loại (cơ chế 1).
3. loss(m) = tỉ lệ diện tích chữ nằm NGOÀI đa giác biên của lưới đã ngoại suy m ô mỗi phía
   -> lượng chữ bị cắt mất nếu nắn.
4. Nắn với margin nhỏ nhất có loss <= 0.2%, det lại ảnh đã nắn -> drop sau khi nắn.

.venv/bin/python -I scripts/probe_gate.py OUT_DIR ẢNH...
"""
import os, sys, time
import cv2, numpy as np, onnx, onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = "p2o.pd_op.add.41.0"
m = onnx.load(f"{ROOT}/models/uvdoc.onnx")
m.graph.output.append(onnx.helper.make_tensor_value_info(GRID, onnx.TensorProto.FLOAT, None))
opts = ort.SessionOptions(); opts.intra_op_num_threads = 4
uv = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
det = ort.InferenceSession(f"{ROOT}/models/ppocrv5_det/inference.onnx", opts, providers=["CPUExecutionProvider"])
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def text_regions(img, long=1280):
    """-> list of (mask_pixels_xy_in_img_coords (N,2), fast_score, rect_h/median)"""
    h, w = img.shape[:2]; s = long / max(h, w)
    nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
    x = ((cv2.resize(img, (nw, nh)).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    prob = det.run(None, {det.get_inputs()[0].name: x})[0][0, 0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats((prob > 0.3).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 20:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect).astype(np.int32)
        mk = np.zeros_like(prob, np.uint8); cv2.fillPoly(mk, [box], 1)
        score = float(prob[mk > 0].mean()) if mk.any() else 0.0
        out.append((pts * [w / nw, h / nh], score, len(pts) * (w / nw) * (h / nh)))
    return out


def drop_rate(regions):
    tot = sum(a for _, _, a in regions) or 1
    return sum(a for _, s, a in regions if s < 0.5) / tot


def extrapolate(G, k):
    """G: (2,gh,gw) -> grow k rows/cols each side by linear extrapolation."""
    for _ in range(k):
        G = np.concatenate([2 * G[:, :1] - G[:, 1:2], G, 2 * G[:, -1:] - G[:, -2:-1]], 1)
        G = np.concatenate([2 * G[:, :, :1] - G[:, :, 1:2], G, 2 * G[:, :, -1:] - G[:, :, -2:-1]], 2)
    return G


def boundary(G, w, h):
    px = np.stack([(G[0] + 1) / 2 * (w - 1), (G[1] + 1) / 2 * (h - 1)], -1)
    return np.concatenate([px[0], px[1:, -1], px[-1, ::-1][1:], px[::-1, 0][1:]]).astype(np.float32)


def loss(regions, poly, w, h):
    mk = np.zeros((h, w), np.uint8); cv2.fillPoly(mk, [poly.round().astype(np.int32)], 1)
    tot = lost = 0
    for pts, _, a in regions:
        p = pts.astype(int); p[:, 0] = p[:, 0].clip(0, w - 1); p[:, 1] = p[:, 1].clip(0, h - 1)
        inside = mk[p[:, 1], p[:, 0]].mean(); tot += a; lost += a * (1 - inside)
    return lost / (tot or 1)


def unwarp(img, G, out_w, out_h):
    """align_corners-correct upsampling of grid, then remap."""
    gh, gw = G.shape[1:]
    gx = cv2.resize(G[0], (out_w, out_h), interpolation=cv2.INTER_LINEAR)  # half-pixel; fine for probe
    gy = cv2.resize(G[1], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    mx = ((gx + 1) / 2 * (w - 1)).astype(np.float32); my = ((gy + 1) / 2 * (h - 1)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def curvature(G):
    gh, gw = G.shape[1:]
    ys, xs = np.mgrid[0:gh, 0:gw]
    dst = np.stack([xs / (gw - 1), ys / (gh - 1)], -1).reshape(-1, 2).astype(np.float32)
    src = np.stack([(G[0] + 1) / 2, (G[1] + 1) / 2], -1).reshape(-1, 2).astype(np.float32)
    H, _ = cv2.findHomography(dst, src, 0)
    return float(np.percentile(np.abs(cv2.perspectiveTransform(dst[None], H)[0] - src).max(1), 95) * 1e3)


def page_size(G, w, h):
    px = np.stack([(G[0] + 1) / 2 * (w - 1), (G[1] + 1) / 2 * (h - 1)], -1)
    rw = np.median(np.linalg.norm(np.diff(px, axis=1), axis=-1).sum(1))
    rh = np.median(np.linalg.norm(np.diff(px, axis=0), axis=-1).sum(0))
    return int(rw), int(rh)


out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
print(f"{'image':46s} curv‰  drop0  loss@0 loss@m  m  drop1  secs")
for f in sys.argv[2:]:
    t = time.time()
    img = cv2.imread(f); h, w = img.shape[:2]
    G = uv.run(None, {"image": (img.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[1][0]
    reg = text_regions(img)
    c, d0, l0 = curvature(G), drop_rate(reg), loss(reg, boundary(G, w, h), w, h)
    k, lk = 0, l0
    while lk > 0.002 and k < 4:
        k += 1; lk = loss(reg, boundary(extrapolate(G, k), w, h), w, h)
    Gk = extrapolate(G, k)
    pw, ph = page_size(Gk, w, h)
    s = min(1.0, 4096 / max(pw, ph)); out = unwarp(img, Gk, int(pw * s), int(ph * s))
    d1 = drop_rate(text_regions(out))
    name = os.path.basename(f)
    cv2.imwrite(f"{out_dir}/{name.rsplit('.',1)[0]}.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{name[:46]:46s} {c:5.1f}  {d0:5.3f}  {l0:6.4f} {lk:6.4f} {k:2d}  {d1:5.3f}  {time.time()-t:4.1f}")
