from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from PIL import Image

from mineru.model.ocr.vietocr_recognizer import (
    VietOCRRecognizer,
    _confidence_until_eos,
    _to_pil_rgb,
)
from mineru.utils.ocr_language import validate_public_ocr_lang


class FakePredictor:
    def __init__(self, outputs: Sequence[tuple[str, float | None]]) -> None:
        self.outputs = iter(outputs)
        self.batch_sizes: list[int] = []

    def predict_batch(
        self, images: Sequence[Image.Image], return_prob: bool = False
    ) -> tuple[list[str], list[float | None]]:
        assert return_prob is True
        assert all(isinstance(image, Image.Image) and image.mode == "RGB" for image in images)
        self.batch_sizes.append(len(images))
        batch = [next(self.outputs) for _ in images]
        return [item[0] for item in batch], [item[1] for item in batch]

    def predict(
        self, image: Image.Image, return_prob: bool = False
    ) -> tuple[str, float | None]:
        assert return_prob is True
        assert isinstance(image, Image.Image) and image.mode == "RGB"
        return next(self.outputs)


def test_recognizer_preserves_order_batches_and_normalizes_scores() -> None:
    predictor = FakePredictor([("Tiếng Việt", 0.9), ("ĐẾN", 1.2), ("x", float("nan"))])
    recognizer = VietOCRRecognizer(predictor=predictor, batch_size=2)
    images = [np.zeros((16, 32, 3), dtype=np.uint8) for _ in range(3)]

    results, elapsed = recognizer(images)

    assert predictor.batch_sizes == [2, 1]
    assert results == [("Tiếng Việt", 0.9), ("ĐẾN", 1.0), ("x", 0.0)]
    assert elapsed >= 0


def test_image_conversion_handles_bgr_grayscale_and_invalid_shape() -> None:
    bgr = np.array([[[1, 2, 3]]], dtype=np.uint8)
    assert _to_pil_rgb(bgr).getpixel((0, 0)) == (3, 2, 1)
    assert _to_pil_rgb(np.zeros((2, 2), dtype=np.uint8)).mode == "RGB"
    with pytest.raises(ValueError, match="2 or 3 dimensions"):
        _to_pil_rgb(np.zeros((2,), dtype=np.uint8))


def test_vietnamese_is_a_public_ocr_language() -> None:
    assert validate_public_ocr_lang("vi") == "vi"


def test_beamsearch_uses_single_image_predictor_contract() -> None:
    predictor = FakePredictor([("Việt", None)])
    recognizer = VietOCRRecognizer(
        predictor=predictor,
        batch_size=4,
        beamsearch=True,
    )

    results, _ = recognizer([np.zeros((8, 16, 3), dtype=np.uint8)])

    assert results == [("Việt", 0.0)]


def test_confidence_ignores_tokens_after_each_rows_eos() -> None:
    # SOS=1, EOS=2; row 0 ends early and keeps emitting low-probability garbage,
    # as VietOCR does while the longest row in the bucket is still decoding.
    tokens = np.array([
        [1, 10, 11, 2, 40, 41, 42],
        [1, 20, 21, 22, 23, 24, 2],
    ])
    probs = np.array([
        [1.0, 0.9, 0.8, 0.99, 0.05, 0.05, 0.05],
        [1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.99],
    ])

    scores = _confidence_until_eos(tokens, probs)

    assert scores == pytest.approx([0.85, 0.9])


def test_confidence_without_eos_uses_all_characters_and_empty_rows_score_zero() -> None:
    tokens = np.array([[1, 10, 11, 12], [1, 2, 0, 0], [1, 3, 0, 2]])
    probs = np.array([[1.0, 0.6, 0.7, 0.8], [1.0, 0.9, 0.1, 0.1], [1.0, 0.5, 0.5, 0.9]])

    scores = _confidence_until_eos(tokens, probs)

    assert scores == pytest.approx([0.7, 0.0, 0.0])


def test_predictor_without_model_keeps_predict_batch_path() -> None:
    predictor = FakePredictor([("a", 0.7)])
    recognizer = VietOCRRecognizer(predictor=predictor, batch_size=8)

    assert recognizer._can_decode_directly() is False
    assert recognizer([np.zeros((8, 16, 3), dtype=np.uint8)])[0] == [("a", 0.7)]
