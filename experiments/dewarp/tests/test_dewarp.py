import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dewarp as D  # noqa: E402

MODELS = ROOT / "models"
IMAGES = Path("/home/minhdn/ai/mineru-vietocr-test/mdpbench/images")
TH = D.Thresholds()


def uniform_grid(gh=45, gw=31):
    ys, xs = np.mgrid[0:gh, 0:gw]
    return np.stack([xs / (gw - 1) * 2 - 1, ys / (gh - 1) * 2 - 1]).astype(np.float64)


def homography_grid(gh=45, gw=31):
    H = np.array([[0.8, 0.1, 0.05], [-0.05, 0.9, 0.08], [0.1, -0.05, 1.0]])
    ys, xs = np.mgrid[0:gh, 0:gw]
    p = np.stack([xs / (gw - 1), ys / (gh - 1), np.ones_like(xs, float)], -1) @ H.T
    p = p[..., :2] / p[..., 2:]
    return np.stack([p[..., 0] * 2 - 1, p[..., 1] * 2 - 1])


def bent_grid(amp=0.05, gh=45, gw=31):
    g = uniform_grid(gh, gw)
    g[1] += amp * np.sin(np.pi * (g[0] + 1) / 2) * 2  # dòng ngang uốn thành cung
    return g


# ---------- gate_need / choose_margin / gate_gain ----------
def test_gate_need_boundaries():
    assert D.gate_need(TH.d_need - 1e-6, None, TH, "on") == "flat"
    assert D.gate_need(TH.d_need, None, TH, "on") is None           # đúng ngưỡng -> đi tiếp
    assert D.gate_need(0.3, TH.c_min - 1e-6, TH, "on") == "not_curved"
    assert D.gate_need(0.3, TH.c_min, TH, "on") is None
    assert D.gate_need(0.0, 0.0, TH, "force") is None                # force bỏ qua [1][2]


def test_choose_margin_requires_zero_lost_regions():
    assert D.choose_margin([0]) == 0
    assert D.choose_margin([3, 1, 0]) == 2
    assert D.choose_margin([2, 1, 1, 1, 1]) is None                  # một vùng (vd. số trang) vẫn mất


def test_gate_gain():
    assert D.gate_gain(0.04, 0.04 + TH.gain_tol, TH, "on") is None   # đúng ngưỡng an toàn
    assert D.gate_gain(0.04, 0.04 + TH.gain_tol + 1e-6, TH, "on") == "no_gain"
    assert D.gate_gain(0.4, 0.05, TH, "on") is None
    assert D.gate_gain(0.0, 0.9, TH, "force") is None


# ---------- hình học lưới ----------
def test_curvature_flat_homography_and_bent():
    assert D.curvature(uniform_grid()) < 0.5
    assert D.curvature(homography_grid()) < 0.5                      # phối cảnh không bị tính là cong
    assert D.curvature(bent_grid(0.05)) > TH.c_min


def test_extrapolate_linear_grid_is_exact():
    g = uniform_grid()
    assert np.array_equal(D.extrapolate(g, 0), g)
    e = D.extrapolate(g, 2)
    assert e.shape == (2, 49, 35)
    step = 2 / 30
    assert np.allclose(e[0, 0, :3], [-1 - 2 * step, -1 - step, -1])
    assert np.allclose(e[:, 2:-2, 2:-2], g)


def test_upsample_exact_matches_align_corners():
    g = uniform_grid(5, 4)
    gx, gy = D.upsample_grid_exact(g, 7, 9)
    assert np.allclose(gx[0], np.linspace(-1, 1, 7)) and np.allclose(gy[:, 0], np.linspace(-1, 1, 9))
    gx2, gy2 = D.upsample_grid(g, 7, 9)
    assert np.abs(gx2 - gx).max() < 1e-2 and np.abs(gy2 - gy).max() < 1e-2


def test_unwarp_identity_grid_returns_image():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (120, 90, 3), dtype=np.uint8), (5, 5), 0)
    for interp in ("linear", "cubic"):
        out = D.unwarp(img, uniform_grid(), size_mode="same", border="black", interp=interp)
        assert out.shape == img.shape and np.abs(out.astype(int) - img).max() <= 1


def test_page_size_follows_grid_aspect():
    g = uniform_grid() * np.array([0.5, 1.0])[:, None, None]         # trang chiếm nửa chiều ngang
    w, h = D.page_size(g, 2000, 2000)
    assert abs(w - 1000) <= 2 and abs(h - 2000) <= 2
    w, h = D.page_size(uniform_grid(), 8000, 6000)
    assert max(w, h) == D.MAX_SIDE


def regions_with(boxes, hw=(200, 160)):
    """Tạo Regions từ các hình chữ nhật (x0, y0, x1, y1) trên bản đồ det."""
    prob = np.zeros(hw, np.float32)
    for x0, y0, x1, y1 in boxes:
        prob[y0:y1, x0:x1] = 0.9
    return D.regions_from_prob(prob, hw, TH)


def test_regions_score_and_drop_rate():
    r = regions_with([(10, 10, 150, 20), (10, 40, 60, 50)])
    assert r.count == 2 and np.all(r.score[r.valid] > 0.8) and D.drop_rate(r) == 0
    # một "dòng cong": hai đoạn chéo nối nhau -> minAreaRect phình to, điểm fast thấp
    prob = np.zeros((200, 160), np.float32)
    cv2.polylines(prob, [np.array([[5, 150], [80, 60], [155, 150]], np.int32)], False, 0.9, 6)
    curved = D.regions_from_prob(prob, (200, 160), TH)
    assert curved.count == 1 and D.drop_rate(curved) == 1.0


def test_lost_regions_detects_one_letter_cut_from_long_line():
    # dòng dài 140 px x 10 px; chỉ 6 px cuối (≈ nửa chữ cái, ~4 % diện tích dòng) nằm ngoài biên
    g = uniform_grid()
    gx = (np.array([10, 159 - 6]) / 159) * 2 - 1           # biên phải lưới cắt ở x = 153
    g = np.stack([(g[0] + 1) / 2 * (gx[1] - gx[0]) + gx[0], g[1]])
    r = regions_with([(20, 50, 160, 60)])
    assert D.lost_regions(r, g) == 1


def test_lost_regions_detects_small_edge_region():
    # lưới phủ vùng giữa [-0.8, 0.8]; "số trang" nhỏ ở mép dưới nằm ngoài
    g = uniform_grid() * 0.8
    r = regions_with([(40, 80, 120, 90), (75, 183, 85, 189)])
    assert D.lost_regions(r, g) == 1
    assert D.lost_regions(r, D.extrapolate(g, 4)) == 0
    assert D.choose_margin([D.lost_regions(r, D.extrapolate(g, m)) for m in range(5)]) is not None


def test_edge_regions_counts_text_touching_frame():
    r = regions_with([(0, 50, 60, 60), (40, 100, 120, 110), (150, 190, 160, 200)], hw=(200, 160))
    assert D.edge_regions(r) == 2          # chạm mép trái + góc phải dưới; dòng giữa không tính
    assert D.edge_regions(regions_with([(40, 100, 120, 110)])) == 0


# ---------- dewarp_image: hợp đồng ----------
class Boom:
    def run(self, img, mode):
        raise RuntimeError("onnx broke")


class Flat:
    def run(self, img, mode):
        return None, dict(reason="flat", d=0.0)


def png_bytes(size=(64, 48)):
    buf = io.BytesIO(); Image.new("RGB", size, "white").save(buf, "PNG"); return buf.getvalue()


def test_dewarp_image_returns_same_object_and_never_raises():
    data = png_bytes()
    same, rep = D.dewarp_image(data, Flat())
    assert same is data and rep["reason"] == "flat" and rep["applied"] is False
    same, rep = D.dewarp_image(data, None, mode="off")
    assert same is data and rep["reason"] == "disabled"
    same, rep = D.dewarp_image(data, Boom())
    assert same is data and rep["reason"].startswith("error")
    same, rep = D.dewarp_image(b"%PDF-1.7 not an image", Flat())
    assert same == b"%PDF-1.7 not an image" and rep["reason"] == "not_image"
    same, rep = D.dewarp_image(data, Flat(), mode="sideways")
    assert same is data and rep["reason"].startswith("error")


# ---------- model thật ----------
needs_models = pytest.mark.skipif(not (MODELS / "uvdoc_grid.onnx").is_file(), reason="models not fetched")


@pytest.mark.model
@needs_models
def test_sha_is_checked():
    with pytest.raises(RuntimeError):
        D.GridModel(MODELS / "uvdoc_grid.onnx", sha256="0" * 64)


@pytest.mark.model
@needs_models
@pytest.mark.skipif(not IMAGES.is_dir(), reason="sample images missing")
def test_real_images_flat_kept_and_curved_dewarped():
    dw = D.Dewarper(MODELS)
    flat = (IMAGES / "vi_textbook_39.jpg").read_bytes()
    out, rep = D.dewarp_image(flat, dw)
    assert out is flat and rep["reason"] == "flat" and "c" not in rep   # không chạy UVDoc
    bent = (IMAGES / "rot_vi_exampaper_1_bend-in_blur_down_outdoor_shadow_light_wrinkle.jpg").read_bytes()
    out, rep = D.dewarp_image(bent, dw)
    assert rep["reason"] == "dewarped" and rep["applied"] and out[:8] == b"\x89PNG\r\n\x1a\n"
    assert rep["d_after"] <= rep["d"] + TH.gain_tol and rep["lost_by_margin"][-1] == 0
