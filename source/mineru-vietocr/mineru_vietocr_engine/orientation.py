"""Whole-page orientation (0/90/180/270) before MinerU OCR, with PP-LCNet_x1_0_doc_ori on CPU.

Angle convention: the model answers ``d`` when the page as displayed is turned ``d`` degrees clockwise
(a page turned 90 degrees counter-clockwise reads as 270). It is fixed by turning the page ``d``
degrees counter-clockwise: ``PIL.Image.rotate(d, expand=True)`` for pixels, and adding
``(360 - d) % 360`` to the PDF ``/Rotate`` key (which turns clockwise) for PDF pages.

Importing this module never imports Torch or MinerU; numpy, Pillow, pypdfium2, pypdf and onnxruntime
are imported lazily so settings/tests stay light.
"""
from __future__ import annotations

import hashlib
import io
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

MODEL_NAME = "PP-LCNet_x1_0_doc_ori"
MODEL_SHA256 = "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92"
MODEL_URL = ("https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/"
             "7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx")
MODEL_RELATIVE_PATH = "models-extra/doc_ori/inference.onnx"
STRATEGY = "tiles8+center"
ANGLES = (0, 90, 180, 270)
DEFAULT_MIN_CONF = 0.6
DEFAULT_MIN_MARGIN = 0.3
THUMB_SHORT_SIDE = 448
THUMB_MAX_LONG_SIDE = 4096  # bounds work on extreme strips (receipts, banners)
TILE = 224
KEEP_TILES = 8
INK_THRESHOLD = 128  # grey value below which a pixel counts as "ink"
MAX_INK_RATIO = 0.5  # tiles darker than this are photos/dark backgrounds, not text
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
OFFICE_SUFFIXES = {".docx", ".pptx", ".xlsx"}


@dataclass(frozen=True)
class Decision:
    rotated: int  # degrees the page is turned counter-clockwise to make it upright (0 = untouched)
    confidence: float
    probs: tuple[float, float, float, float]
    warning: str | None = None  # None, "uncertain" or "no_text"


def model_path(bundle: Path) -> Path:
    return Path(bundle) / MODEL_RELATIVE_PATH


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_tiles(img, short: int = THUMB_SHORT_SIDE, size: int = TILE, keep: int = KEEP_TILES) -> list:
    """Up to ``keep`` most ink-rich ``size`` tiles of the page scaled to ``short`` px, plus the official centre crop.

    The centre crop (short side 256, central 224) is always last. Tiles are ranked by ink ratio, where a
    ratio >= 0.5 (photo, dark background) scores 0, so it is used only to fill up the ``keep`` slots; this
    keeps underexposed photos (every tile dark) working as measured. Tiles without any ink are dropped, so a
    blank page yields only the centre crop.
    """
    import numpy as np
    from PIL import Image

    img = img.convert("RGB")
    w, h = img.size
    scale = short / min(w, h)
    im = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BILINEAR)
    gray = np.asarray(im.convert("L"), np.float32)
    width, height = im.size
    xs = np.linspace(0, width - size, max(1, int(np.ceil(width / size)) + 1)).astype(int)
    ys = np.linspace(0, height - size, max(1, int(np.ceil(height / size)) + 1)).astype(int)
    candidates = []
    for y in ys:
        for x in xs:
            ink = float((gray[y:y + size, x:x + size] < INK_THRESHOLD).mean())
            if ink > 0:
                candidates.append((ink if ink < MAX_INK_RATIO else 0.0, int(x), int(y)))
    candidates.sort(reverse=True)
    tiles = [im.crop((x, y, x + size, y + size)) for _, x, y in candidates[:keep]]
    centre_scale = 256 / min(w, h)
    c = img.resize((max(size, round(w * centre_scale)), max(size, round(h * centre_scale))), Image.BILINEAR)
    cx, cy = (c.width - size) // 2, (c.height - size) // 2
    return tiles + [c.crop((cx, cy, cx + size, cy + size))]


def combine(probs):
    """Geometric mean of per-view probabilities, renormalised (the ONNX graph already ends in Softmax)."""
    import numpy as np

    logp = np.log(np.clip(np.asarray(probs, np.float64), 1e-6, 1.0)).mean(axis=0)
    e = np.exp(logp - logp.max())
    return e / e.sum()


def decide(probs, min_conf: float = DEFAULT_MIN_CONF, min_margin: float = DEFAULT_MIN_MARGIN, *, has_text: bool = True) -> Decision:
    values = tuple(float(p) for p in probs)
    if len(values) != 4 or not all(math.isfinite(p) for p in values):
        raise ValueError("orientation probabilities must be 4 finite numbers")
    index = max(range(4), key=lambda i: values[i])
    confidence = values[index]
    if not has_text:
        return Decision(0, confidence, values, "no_text")
    if index == 0:
        return Decision(0, confidence, values)
    if confidence >= min_conf and values[index] - values[0] >= min_margin:
        return Decision(ANGLES[index], confidence, values)
    return Decision(0, confidence, values, "uncertain")


class PageOrienter:
    def __init__(self, model_path: Path, sha256: str = MODEL_SHA256, min_conf: float = DEFAULT_MIN_CONF,
                 min_margin: float = DEFAULT_MIN_MARGIN, threads: int = 4):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Orientation model is missing: {model_path} (run engine/bin/fetch-orientation-model.sh "
                                    "or disable with OCR_ENGINE_AUTO_ROTATE=off / --auto-rotate off)")
        actual = _sha256(model_path)
        if actual != sha256:
            raise RuntimeError(f"Orientation model checksum mismatch: {actual}")
        if not 0 < min_conf <= 1 or not 0 <= min_margin <= 1:
            raise ValueError("orientation thresholds must be min_conf in (0,1] and min_margin in [0,1]")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.sha256, self.min_conf, self.min_margin = sha256, min_conf, min_margin

    def _run(self, tiles):
        import numpy as np

        mean, std = np.array(_MEAN, np.float32), np.array(_STD, np.float32)
        batch = np.stack([((np.asarray(t.convert("RGB"), np.float32) / 255.0 - mean) / std).transpose(2, 0, 1) for t in tiles])
        return self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]

    def analyze(self, img):
        """Return (probabilities over 0/90/180/270, whether any ink tile was found)."""
        tiles = select_tiles(img)
        return combine(self._run(tiles)), len(tiles) > 1

    def predict_images(self, images: Iterable) -> list:
        return [self.analyze(img)[0] for img in images]

    def decide_image(self, img) -> Decision:
        probs, has_text = self.analyze(img)
        return decide(probs, self.min_conf, self.min_margin, has_text=has_text)


def render_thumbnails(pdf_bytes: bytes, short: int = THUMB_SHORT_SIDE) -> Iterator:
    """Yield each page as an RGB PIL image with short side ``short`` (existing /Rotate applied, as displayed)."""
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(pdf_bytes)
    try:
        for index in range(len(document)):
            page = document[index]
            try:
                width, height = page.get_size()  # already swapped for /Rotate 90/270
                if not (width > 0 and height > 0):
                    raise ValueError(f"page {index + 1} has an invalid size")
                scale = min(short / min(width, height), THUMB_MAX_LONG_SIDE / max(width, height))
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil().convert("RGB")
                finally:
                    bitmap.close()
            finally:
                page.close()
            yield image
    finally:
        document.close()


def apply_rotations(pdf_bytes: bytes, decisions: list[Decision | int]) -> bytes:
    """Add ``(360 - d) % 360`` to /Rotate of every page that needs turning; return the input object if none does."""
    angles = [d.rotated if isinstance(d, Decision) else int(d) for d in decisions]
    if any(a not in ANGLES for a in angles):
        raise ValueError("rotation must be 0, 90, 180 or 270")
    if not any(angles):
        return pdf_bytes
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_bytes)))
    if len(writer.pages) != len(angles):
        raise ValueError("one decision per page is required")
    for page, angle in zip(writer.pages, angles):
        if angle:  # keep /Rotate in 0..270 (pypdf's rotate() would leave 360)
            page.rotation = (page.rotation + 360 - angle) % 360
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def base_report(*, enabled: bool, min_conf: float = DEFAULT_MIN_CONF, min_margin: float = DEFAULT_MIN_MARGIN,
                skipped_reason: str | None = None) -> dict:
    return dict(enabled=enabled, model=MODEL_NAME, model_sha256=MODEL_SHA256, strategy=STRATEGY,
                min_confidence=min_conf, min_margin=min_margin, skipped_reason=skipped_reason,
                checked_pages=0, seconds=0.0, pages=[])


def orient_pdf(pdf_bytes: bytes, orienter: PageOrienter | None, *, needs: bool = True,
               skipped_reason: str | None = None, enabled: bool = True) -> tuple[bytes, dict]:
    """Detect and fix page orientation. Never raises: on any error the input is returned unchanged."""
    min_conf = orienter.min_conf if orienter else DEFAULT_MIN_CONF
    min_margin = orienter.min_margin if orienter else DEFAULT_MIN_MARGIN
    report = base_report(enabled=enabled, min_conf=min_conf, min_margin=min_margin, skipped_reason=skipped_reason)
    if not needs:
        return pdf_bytes, report
    started = time.perf_counter()
    try:
        if orienter is None:
            raise RuntimeError("orientation model unavailable")
        decisions = []
        for number, image in enumerate(render_thumbnails(pdf_bytes), 1):
            decision = orienter.decide_image(image)
            decisions.append(decision)
            if decision.rotated or decision.warning:
                report["pages"].append(dict(page=number, rotated=decision.rotated, confidence=round(decision.confidence, 4),
                                            probs={str(a): round(p, 4) for a, p in zip(ANGLES, decision.probs)},
                                            warning=decision.warning))
        result = apply_rotations(pdf_bytes, decisions)
        report["checked_pages"] = len(decisions)
    except Exception as exc:  # orientation must never fail the document
        report.update(skipped_reason=f"error: {type(exc).__name__}: {exc}"[:300], pages=[], checked_pages=0)
        result = pdf_bytes
    report["seconds"] = round(time.perf_counter() - started, 3)
    return result, report


def skip_reason(suffix: str, parse_method: str, pdf_bytes: bytes | None, *, enabled: bool) -> str | None:
    """Section 3.2 of the plan: None when the document must be checked, otherwise why it is skipped."""
    from .cli import IMAGE_SUFFIXES

    if not enabled:
        return "disabled"
    if suffix in OFFICE_SUFFIXES:
        return "office"
    if suffix == ".txt":
        return "text_passthrough"
    if suffix in IMAGE_SUFFIXES or parse_method == "ocr":
        return None
    from mineru.utils.pdf_classify import classify

    return None if classify(pdf_bytes) == "ocr" else "text_layer"
