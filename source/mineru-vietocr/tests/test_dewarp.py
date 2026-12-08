"""Dewarp module (PLAN_DEWARP.md section 6.1): gates, grid geometry, content-loss check and the real models."""
import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from mineru_vietocr_engine import dewarp as D
from mineru_vietocr_engine import runtime

BUNDLE = Path(os.getenv("OCR_ENGINE_BUNDLE") or Path(__file__).resolve().parents[3] / "engine")
FIXTURE = Path(__file__).resolve().parents[1] / "examples/mineru_vi_test.png"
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
    g[1] += amp * np.sin(np.pi * (g[0] + 1) / 2) * 2  # horizontal lines bent into an arc
    return g


# ---------- locked thresholds and decision gates ----------
def test_thresholds_are_the_evaluated_ones():
    assert (TH.d_need, TH.c_min, TH.m_max, TH.safety_margin, TH.gain_tol, TH.lost_char_frac) == (0.02, 15.0, 4, 4, 0.15, 0.25)
    assert (TH.max_passes, TH.refine_safety_margin) == (2, 1)
    assert D.base_report(enabled=True)["thresholds"] == dict(d_need=0.02, c_min=15.0, m_max=4, safety_margin=4,
                                                            gain_tol=0.15, lost_char_frac=0.25,
                                                            max_passes=2, refine_safety_margin=1)


def test_gate_need_boundaries():
    assert D.gate_need(TH.d_need - 1e-6, None, TH, "on") == "flat"
    assert D.gate_need(TH.d_need, None, TH, "on") is None
    assert D.gate_need(0.3, TH.c_min - 1e-6, TH, "on") == "not_curved"
    assert D.gate_need(0.3, TH.c_min, TH, "on") is None
    assert D.gate_need(0.0, 0.0, TH, "force") is None


def test_choose_margin_requires_zero_lost_regions():
    assert D.choose_margin([0]) == 0
    assert D.choose_margin([3, 1, 0]) == 2
    assert D.choose_margin([2, 1, 1, 1, 1]) is None


def test_gate_gain():
    assert D.gate_gain(0.04, 0.04 + TH.gain_tol, TH, "on") is None
    assert D.gate_gain(0.04, 0.04 + TH.gain_tol + 1e-6, TH, "on") == "no_gain"
    assert D.gate_gain(0.4, 0.05, TH, "on") is None


def test_skip_reason_only_images_are_dewarped():
    assert D.skip_reason(".jpg", enabled=True) is None and D.skip_reason(".png", enabled=True) is None
    assert D.skip_reason(".jpg", enabled=False) == "disabled"
    assert D.skip_reason(".pdf", enabled=True) == "not_image"
    assert D.skip_reason(".docx", enabled=True) == "office"
    assert D.skip_reason(".txt", enabled=True) == "text_passthrough"


# ---------- grid geometry ----------
def test_curvature_flat_homography_and_bent():
    assert D.curvature(uniform_grid()) < 0.5
    assert D.curvature(homography_grid()) < 0.5  # perspective alone is not curvature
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
    g = uniform_grid() * np.array([0.5, 1.0])[:, None, None]
    w, h = D.page_size(g, 2000, 2000)
    assert abs(w - 1000) <= 2 and abs(h - 2000) <= 2
    w, h = D.page_size(uniform_grid(), 8000, 6000)
    assert max(w, h) == D.MAX_SIDE


# ---------- text regions and content loss ----------
def regions_with(boxes, hw=(200, 160)):
    prob = np.zeros(hw, np.float32)
    for x0, y0, x1, y1 in boxes:
        prob[y0:y1, x0:x1] = 0.9
    return D.regions_from_prob(prob, hw, TH)


def test_regions_score_and_drop_rate():
    r = regions_with([(10, 10, 150, 20), (10, 40, 60, 50)])
    assert r.count == 2 and np.all(r.score[r.valid] > 0.8) and D.drop_rate(r) == 0
    prob = np.zeros((200, 160), np.float32)
    cv2.polylines(prob, [np.array([[5, 150], [80, 60], [155, 150]], np.int32)], False, 0.9, 6)
    curved = D.regions_from_prob(prob, (200, 160), TH)
    assert curved.count == 1 and D.drop_rate(curved) == 1.0


def test_lost_regions_detects_one_letter_cut_from_long_line():
    g = uniform_grid()
    gx = (np.array([10, 159 - 6]) / 159) * 2 - 1
    g = np.stack([(g[0] + 1) / 2 * (gx[1] - gx[0]) + gx[0], g[1]])
    r = regions_with([(20, 50, 160, 60)])
    assert D.lost_regions(r, g) == 1


def test_lost_regions_detects_small_edge_region():
    g = uniform_grid() * 0.8
    r = regions_with([(40, 80, 120, 90), (75, 183, 85, 189)])
    assert D.lost_regions(r, g) == 1
    assert D.lost_regions(r, D.extrapolate(g, 4)) == 0


def test_edge_regions_counts_text_touching_frame():
    r = regions_with([(0, 50, 60, 60), (40, 100, 120, 110), (150, 190, 160, 200)], hw=(200, 160))
    assert D.edge_regions(r) == 2


# ---------- engine glue ----------
class FakeDewarper:
    def __init__(self, out=None, reason="flat"):
        self.out, self.reason, self.seen = out, reason, None

    def run(self, img, mode, safety_margin=None):
        if safety_margin is not None:  # refinement pass [7]: the fake page is flat after one pass
            return None, dict(reason="not_curved", d=0.01, c=5.0)
        self.seen = img
        rep = dict(reason=self.reason, d=0.3, c=20.0)
        if self.out is not None:
            rep.update(d_after=0.01, margin=4, out_size=[self.out.shape[1], self.out.shape[0]])
        return self.out, rep


class ScriptedDewarper:
    """Answers each run() from a script of reasons; 'dewarped' crops 2 px. Records (shape, mode, margin)."""

    def __init__(self, *reasons, th=TH):
        self.reasons, self.calls, self.th = list(reasons), [], th

    def run(self, img, mode, safety_margin=None):
        self.calls.append((img.shape[:2], mode, safety_margin))
        reason = self.reasons.pop(0)
        rep = dict(reason=reason, d=0.3, c=20.0, margin=safety_margin)
        if reason != "dewarped":
            return None, rep
        out = np.ascontiguousarray(img[2:-2, 2:-2])
        return out, dict(rep, d_after=0.05 * len(self.calls), out_size=[out.shape[1], out.shape[0]])


def test_second_pass_refines_with_the_small_margin_and_all_gates():
    img = np.zeros((40, 50, 3), np.uint8)
    dw = ScriptedDewarper("dewarped", "dewarped")
    out, rep, refines = D.run_passes(dw, img, "force")
    assert out.shape[:2] == (32, 42)                     # both passes applied
    assert dw.calls == [((40, 50), "force", None), ((36, 46), "on", TH.refine_safety_margin)]
    assert rep["reason"] == "dewarped" and [r["reason"] for r in refines] == ["dewarped"]


@pytest.mark.parametrize("gate", ["flat", "not_curved", "content_loss", "no_gain"])
def test_second_pass_stopped_by_a_gate_keeps_the_first_pass(gate):
    img = np.zeros((40, 50, 3), np.uint8)
    out, rep, refines = D.run_passes(ScriptedDewarper("dewarped", gate), img)
    assert out.shape[:2] == (36, 46) and [r["reason"] for r in refines] == [gate]


def test_no_second_pass_when_the_first_does_not_apply_or_passes_is_one():
    img = np.zeros((40, 50, 3), np.uint8)
    dw = ScriptedDewarper("not_curved")
    assert D.run_passes(dw, img)[0] is None and len(dw.calls) == 1
    dw = ScriptedDewarper("dewarped", th=D.Thresholds(max_passes=1))
    out, _, refines = D.run_passes(dw, img)
    assert out.shape[:2] == (36, 46) and refines == [] and len(dw.calls) == 1


def test_dewarp_pil_reports_each_pass():
    rgb = Image.new("RGB", (50, 40))
    out, page = D.dewarp_pil(rgb, ScriptedDewarper("dewarped", "dewarped"))
    assert out.size == (42, 32) and page["passes"] == 2 and page["out_size"] == [42, 32]
    assert page["d_after"] == 0.1 and page["refine"][0]["reason"] == "dewarped"   # final image's D'
    out, page = D.dewarp_pil(rgb, ScriptedDewarper("dewarped", "not_curved"))
    assert out.size == (46, 36) and page["passes"] == 1 and page["d_after"] == 0.05
    assert page["refine"] == [dict(reason="not_curved", d=0.3, c=20.0, d_after=None, margin=1)]
    out, page = D.dewarp_pil(rgb, ScriptedDewarper("flat"))
    assert out is None and page["passes"] == 0 and page["refine"] == []


def test_dewarp_pil_converts_rgb_bgr_both_ways():
    rgb = Image.new("RGB", (30, 20), (255, 0, 0))
    out_bgr = np.zeros((10, 12, 3), np.uint8)
    out_bgr[..., 0] = 255  # blue in BGR
    fake = FakeDewarper(out_bgr, "dewarped")
    out, page = D.dewarp_pil(rgb, fake)
    assert fake.seen.shape == (20, 30, 3) and tuple(fake.seen[0, 0]) == (0, 0, 255)  # red arrives as BGR
    assert out.size == (12, 10) and out.getpixel((0, 0)) == (0, 0, 255)
    assert page["applied"] is True and page["reason"] == "dewarped" and page["in_size"] == [30, 20]
    out, page = D.dewarp_pil(rgb, FakeDewarper())
    assert out is None and page["applied"] is False and page["reason"] == "flat"


def test_encode_page_matches_mineru_read_fn_and_embeds_the_jpeg(tmp_path):
    from mineru.utils.pdf_image_tools import DEFAULT_PDF_IMAGE_DPI, images_bytes_to_pdf_bytes

    assert runtime.PDF_IMAGE_DPI == DEFAULT_PDF_IMAGE_DPI
    data = FIXTURE.read_bytes()
    pdf, jpeg = runtime.encode_page(runtime.load_page_image(FIXTURE))
    assert pdf == images_bytes_to_pdf_bytes(data)
    assert jpeg in pdf and jpeg[:2] == b"\xff\xd8"


def test_load_page_image_applies_exif_orientation(tmp_path):
    image = Image.new("RGB", (40, 20), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW when displayed
    path = tmp_path / "exif.jpg"
    image.save(path, exif=exif)
    assert runtime.load_page_image(path).size == (20, 40)


def test_bend_fixture_is_curved_and_padded():
    page = Image.new("RGB", (200, 300), "white")
    bent = D.bend(page)
    assert bent.size[0] > 200 and bent.size[1] > 300


# ---------- real models (engine/models-extra/dewarp) ----------
needs_models = pytest.mark.skipif(not (D.model_dir(BUNDLE) / D.GRID_MODEL_NAME).is_file(),
                                  reason="dewarp models not installed (bin/fetch-dewarp-models.sh)")


@pytest.mark.model
@needs_models
def test_sha_is_checked():
    with pytest.raises(RuntimeError):
        D.GridModel(D.model_dir(BUNDLE) / D.GRID_MODEL_NAME, sha256="0" * 64)


@pytest.mark.model
@needs_models
def test_real_models_flat_fixture_kept_and_bent_fixture_flattened():
    dw = D.load(BUNDLE)
    page = runtime.load_page_image(FIXTURE)
    out, rep = D.dewarp_pil(page, dw)
    assert out is None and rep["reason"] == "flat" and rep["c"] is None  # UVDoc not even run
    out, rep = D.dewarp_pil(D.bend(page), dw)
    assert out is not None and rep["reason"] == "dewarped" and rep["d_after"] < rep["d"]
