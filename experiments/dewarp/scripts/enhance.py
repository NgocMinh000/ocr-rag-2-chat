"""Thử khử bóng / cắt + phóng to trên ảnh đã nắn (corrected.jpg của engine) cho nhóm ảnh còn khó đọc.

.venv/bin/python -I scripts/enhance.py SRC_RUN LIST_FILE OUT_ROOT
  SRC_RUN: runs/<V> chứa <stem>/corrected.jpg; LIST_FILE: tên ảnh gốc mỗi dòng.
  -> OUT_ROOT/<biến thể>/<stem>.png và OUT_ROOT/enhance.jsonl (kích thước, hộp cắt, thời gian).

Biến thể:
  ctrl         giữ nguyên (đo dao động khi gửi lại cùng ảnh)
  shadow       khử bóng: chia từng kênh cho nền ước lượng (đóng hình thái + median ở 1/4 kích thước)
  crop         cắt theo hộp bao vùng chữ (det) + lề, phóng to cạnh dài lên RENDER_LONG (MinerU dựng trang ≤ 3500 px)
  shadow_crop  shadow rồi crop
"""
import json, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dewarp as D  # noqa: E402

RENDER_LONG = 3500


def shadow(img: np.ndarray, k: int = 31) -> np.ndarray:
    """Chuẩn hoá chiếu sáng: nền = closing (xoá chữ) + median, ước lượng ở 1/4 kích thước rồi phóng lại."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k // 2 | 1, k // 2 | 1))
    bg = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel), k)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out = img.astype(np.float32) / np.maximum(bg, 1.0) * 235.0  # nền về ~235 (giấy trắng, không cháy)
    return np.clip(out, 0, 255).astype(np.uint8)


def text_box(probe: D.TextProbe, img: np.ndarray, pad: float = 0.04):
    """Hộp bao các vùng chữ hợp lệ (toạ độ ảnh) + lề pad x cạnh dài; None khi không thấy chữ."""
    reg = probe.regions(img)
    ys, xs = np.nonzero(np.isin(reg.labels, np.nonzero(reg.valid)[0]))
    if len(xs) == 0:
        return None
    dh, dw = reg.det_hw
    h, w = img.shape[:2]
    p = pad * max(h, w)
    x0, x1 = max(0, int(xs.min() * w / dw - p)), min(w, int((xs.max() + 1) * w / dw + p))
    y0, y1 = max(0, int(ys.min() * h / dh - p)), min(h, int((ys.max() + 1) * h / dh + p))
    return x0, y0, x1, y1


def crop_up(img: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    c = img[y0:y1, x0:x1]
    s = RENDER_LONG / max(c.shape[:2])
    if s <= 1:
        return c
    return cv2.resize(c, (round(c.shape[1] * s), round(c.shape[0] * s)), interpolation=cv2.INTER_CUBIC)


def main():
    src, lst, out_root = ROOT / sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    probe = D.TextProbe(ROOT / "models/ppocrv5_det/inference.onnx")
    log = []
    for name in filter(None, map(str.strip, lst.read_text().splitlines())):
        stem = name.rsplit(".", 1)[0]
        img = cv2.imread(str(src / stem / "corrected.jpg"))
        t = time.perf_counter(); sh = shadow(img); t_sh = time.perf_counter() - t
        t = time.perf_counter(); box = text_box(probe, img); t_box = time.perf_counter() - t
        variants = dict(ctrl=img, shadow=sh)
        if box:
            variants.update(crop=crop_up(img, box), shadow_crop=crop_up(sh, box))
        for v, im in variants.items():
            (out_root / v).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_root / v / f"{stem}.png"), im)
        d = {v: round(D.drop_rate(probe.regions(im)), 4) for v, im in variants.items()}
        e = dict(image=name, in_size=[img.shape[1], img.shape[0]], box=box,
                 crop_size=list(variants["crop"].shape[1::-1]) if box else None,
                 d=d, t_shadow=round(t_sh, 3), t_box=round(t_box, 3))
        print(json.dumps(e), flush=True)
        log.append(e)
    (out_root / "enhance.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))


if __name__ == "__main__":
    main()
