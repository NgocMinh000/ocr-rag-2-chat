import io
import os
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw
from pypdf import PdfReader, PdfWriter

from mineru_vietocr_engine import orientation as O

BUNDLE = Path(os.getenv("OCR_ENGINE_BUNDLE") or Path(__file__).resolve().parents[3] / "engine")
FIXTURE = Path(__file__).resolve().parents[1] / "examples/mineru_vi_test.png"


def pdf_of(*sizes, rotate=None):
    writer = PdfWriter()
    for index, (width, height) in enumerate(sizes):
        page = writer.add_blank_page(width, height)
        if rotate and rotate[index]:
            page.rotate(rotate[index])
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def rotations(pdf_bytes):
    return [page.rotation for page in PdfReader(io.BytesIO(pdf_bytes)).pages]


# ---------- decide ----------
def test_decide_thresholds_are_inclusive():
    eps = 1e-6
    # conf exactly 0.6, margin exactly 0.3 -> rotate
    assert O.decide([0.3, 0.05, 0.6, 0.05]).rotated == 180
    assert O.decide([0.3, 0.05, 0.6, 0.05]).warning is None
    # conf just below 0.6 -> uncertain, never rotated
    low = O.decide([0.2, 0.1, 0.6 - eps, 0.1 + eps])
    assert (low.rotated, low.warning) == (0, "uncertain")
    # margin just below 0.3 -> uncertain
    close = O.decide([0.3 + eps, 0.05, 0.6, 0.05 - eps])
    assert (close.rotated, close.warning) == (0, "uncertain")
    # margin just above 0.3 with conf above 0.6
    assert O.decide([0.29, 0.0, 0.61, 0.1]).rotated == 180


def test_decide_upright_uniform_and_custom_thresholds():
    upright = O.decide([0.9, 0.03, 0.03, 0.04])
    assert (upright.rotated, upright.warning) == (0, None)
    uniform = O.decide([0.25, 0.25, 0.25, 0.25])
    assert uniform.rotated == 0  # argmax ties resolve to 0 degrees
    weak = O.decide([0.25, 0.26, 0.25, 0.24])
    assert (weak.rotated, weak.warning) == (0, "uncertain")
    assert O.decide([0.1, 0.5, 0.2, 0.2], min_conf=0.4, min_margin=0.3).rotated == 90
    assert O.decide([0.02, 0.03, 0.04, 0.91]).rotated == 270


def test_decide_no_text_never_rotates():
    blank = O.decide([0.02, 0.03, 0.91, 0.04], has_text=False)
    assert (blank.rotated, blank.warning) == (0, "no_text")
    with pytest.raises(ValueError):
        O.decide([0.5, 0.5, float("nan"), 0])


def test_combine_is_normalised_geometric_mean():
    p = O.combine([[0.9, 0.05, 0.03, 0.02], [0.5, 0.2, 0.2, 0.1]])
    assert abs(p.sum() - 1) < 1e-9 and int(np.argmax(p)) == 0


# ---------- select_tiles ----------
def test_select_tiles_blank_page_has_only_centre():
    tiles = O.select_tiles(Image.new("RGB", (1240, 1754), "white"))
    assert len(tiles) == 1 and tiles[0].size == (224, 224)


def text_page(size, dark_top=False):
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    w, h = size
    if dark_top:
        draw.rectangle([0, 0, w, h // 2], fill="black")
    for y in range(h // 2 + 20 if dark_top else 20, h - 20, 18):
        for x in range(20, w - 60, 90):
            draw.rectangle([x, y, x + 60, y + 6], fill="black")
    return img


def ink(tile):
    return float((np.asarray(tile.convert("L")) < 128).mean())


def test_select_tiles_drops_dark_photo_tiles_when_text_exists():
    # Tall page: top half black photo, enough text tiles below -> all 8 chosen tiles are text.
    tiles = O.select_tiles(text_page((1240, 3508), dark_top=True))
    assert len(tiles) == 9
    assert all(0 < ink(tile) < 0.5 for tile in tiles[:-1])


def test_select_tiles_dark_tiles_only_fill_remaining_slots():
    # Few text tiles: dark tiles may fill the 8 slots, but always rank after every text tile
    # (keeps underexposed photos, where every tile is dark, working as measured).
    inks = [ink(tile) for tile in O.select_tiles(text_page((1240, 1754), dark_top=True))[:-1]]
    assert len(inks) == 8 and 0 < inks[0] < 0.5
    first_dark = next((i for i, v in enumerate(inks) if v >= 0.5), len(inks))
    assert all(v >= 0.5 for v in inks[first_dark:])


@pytest.mark.parametrize("size", [(1240, 1754), (1754, 1240), (600, 3000)])
def test_select_tiles_sizes_portrait_and_landscape(size):
    tiles = O.select_tiles(text_page(size))
    assert 2 <= len(tiles) <= 9
    assert all(tile.size == (224, 224) for tile in tiles)


# ---------- apply_rotations / render_thumbnails ----------
def test_apply_rotations_accumulates_existing_rotate():
    pdf = pdf_of((300, 400), rotate=[90])
    assert rotations(O.apply_rotations(pdf, [O.Decision(180, .9, (0, 0, .9, 0))])) == [270]
    assert rotations(O.apply_rotations(pdf, [90])) == [0]  # 90 + (360-90) = 360 -> 0


def test_apply_rotations_only_touches_flagged_pages_and_returns_same_object():
    pdf = pdf_of((300, 400), (300, 400), (300, 400))
    assert O.apply_rotations(pdf, [0, 0, 0]) is pdf
    assert rotations(O.apply_rotations(pdf, [0, 90, 180])) == [0, 270, 180]
    with pytest.raises(ValueError):
        O.apply_rotations(pdf, [45, 0, 0])


def test_render_thumbnails_follow_rotate():
    pdf = pdf_of((300, 600), rotate=[90])
    (thumb,) = list(O.render_thumbnails(pdf, short=448))
    assert thumb.size[1] == 448 and thumb.size[0] > thumb.size[1]  # landscape after /Rotate 90


class FakeOrienter:
    min_conf, min_margin = 0.6, 0.3

    def __init__(self, decisions=None, error=None):
        self.decisions, self.error, self.calls = list(decisions or []), error, 0

    def decide_image(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        return self.decisions.pop(0)


def test_orient_pdf_report_lists_only_rotated_or_flagged_pages():
    pdf = pdf_of((300, 400), (300, 400), (300, 400))
    fake = FakeOrienter([O.Decision(0, .92, (.92, .03, .03, .02)), O.Decision(180, .9, (.02, .04, .9, .04)),
                         O.Decision(0, .45, (.3, .1, .15, .45), "uncertain")])
    result, report = O.orient_pdf(pdf, fake)
    assert rotations(result) == [0, 180, 0]
    assert report["skipped_reason"] is None and report["checked_pages"] == 3
    assert [(p["page"], p["rotated"], p["warning"]) for p in report["pages"]] == [(2, 180, None), (3, 0, "uncertain")]
    assert report["pages"][0]["probs"] == {"0": .02, "90": .04, "180": .9, "270": .04}


def test_orient_pdf_skip_and_error_return_input_unchanged():
    pdf = pdf_of((300, 400))
    fake = FakeOrienter()
    same, report = O.orient_pdf(pdf, fake, needs=False, skipped_reason="text_layer")
    assert same is pdf and fake.calls == 0 and report["skipped_reason"] == "text_layer"
    same, report = O.orient_pdf(pdf, FakeOrienter(error=RuntimeError("onnx broke")))
    assert same is pdf and report["skipped_reason"].startswith("error") and report["pages"] == []
    same, report = O.orient_pdf(pdf, None)
    assert same is pdf and report["skipped_reason"].startswith("error")


def test_skip_reason_table():
    assert O.skip_reason(".png", "auto", None, enabled=False) == "disabled"
    assert O.skip_reason(".docx", "auto", None, enabled=True) == "office"
    assert O.skip_reason(".txt", "auto", None, enabled=True) == "text_passthrough"
    assert O.skip_reason(".jpg", "auto", None, enabled=True) is None
    assert O.skip_reason(".pdf", "ocr", None, enabled=True) is None


# ---------- real model ----------
@pytest.mark.model
def test_page_orienter_real_model_four_directions():
    path = O.model_path(BUNDLE)
    if not path.is_file():
        pytest.skip(f"orientation model not installed: {path}")
    orienter = O.PageOrienter(path)
    image = Image.open(FIXTURE).convert("RGB")
    # PIL.rotate turns counter-clockwise; the fix turns back by the same amount the other way.
    for turned, expected in ((0, 0), (90, 270), (180, 180), (270, 90)):
        assert orienter.decide_image(image.rotate(turned, expand=True)).rotated == expected
    with pytest.raises(RuntimeError):
        O.PageOrienter(path, sha256="0" * 64)
