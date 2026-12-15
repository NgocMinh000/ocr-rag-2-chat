"""VietOCR adapter for MinerU's Paddle-compatible recognizer contract."""

from __future__ import annotations

import math
import os
import tempfile
import time
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image


SUPPORTED_CONFIGS = frozenset({"vgg_transformer", "vgg_seq2seq"})
CONFIG_DIR = Path(__file__).with_name("resources")
CONFIG_FILES = {
    "vgg_transformer": CONFIG_DIR / "vietocr_vgg_transformer.yml",
    "vgg_seq2seq": CONFIG_DIR / "vietocr_vgg_seq2seq.yml",
}


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _env_positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


def _to_pil_rgb(image: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if not isinstance(image, np.ndarray):
        raise TypeError(
            "VietOCR crop must be numpy.ndarray or PIL.Image, "
            f"got {type(image)!r}"
        )
    if image.ndim == 2:
        return Image.fromarray(image).convert("RGB")
    if image.ndim != 3:
        raise ValueError(f"VietOCR crop must have 2 or 3 dimensions, got shape {image.shape}")
    if image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.shape[2] == 1:
        rgb = np.repeat(image, 3, axis=2)
    else:
        raise ValueError(f"Unsupported VietOCR crop channel count: {image.shape[2]}")
    return Image.fromarray(np.ascontiguousarray(rgb))


def _confidence_until_eos(
    tokens: np.ndarray, token_probs: np.ndarray, *, eos_token: int = 2
) -> np.ndarray:
    """Mean top-1 probability of character tokens before each row's first EOS.

    ``tokens``/``token_probs`` are ``(batch, steps)`` with the SOS column first.
    VietOCR 0.3.13 ``translate`` keeps decoding every row until the *longest*
    row in the batch emits EOS, then averages probabilities over all of them,
    including garbage emitted after a row's own EOS.  That lowers the score of
    short lines batched with long ones (e.g. 0.93 alone vs 0.33 in a batch),
    and MinerU drops lines scoring below 0.5.  Restricting the mean to tokens
    before EOS reproduces the score the line gets when decoded on its own.
    Rows without a character token score 0.0.
    """
    steps = tokens.shape[1]
    is_eos = tokens == eos_token
    first_eos = np.where(is_eos.any(axis=1), is_eos.argmax(axis=1), steps)
    before_eos = np.arange(steps)[None, :] < first_eos[:, None]
    mask = before_eos & (tokens > 3)  # 0 pad, 1 sos, 2 eos, 3 mask
    counts = mask.sum(axis=1)
    totals = np.where(mask, token_probs, 0.0).sum(axis=1)
    return np.divide(totals, counts, out=np.zeros(len(tokens), dtype=float), where=counts > 0)


class VietOCRRecognizer:
    """Expose VietOCR as ``TextRecognizer(imgs) -> (results, elapsed)``.

    The adapter deliberately receives already-rotated line crops from MinerU.
    Detection remains on the existing Paddle/PyTorch model.
    """

    def __init__(
        self,
        *,
        config_name: str = "vgg_transformer",
        weights: str | None = None,
        device: str = "cpu",
        batch_size: int = 64,
        beamsearch: bool = False,
        predictor=None,
        config_loader: Callable[[str], dict] | None = None,
        predictor_factory: Callable[[dict], object] | None = None,
    ) -> None:
        if config_name not in SUPPORTED_CONFIGS:
            allowed = ", ".join(sorted(SUPPORTED_CONFIGS))
            raise ValueError(f"Unsupported VietOCR config {config_name!r}; choose {allowed}")
        if batch_size <= 0:
            raise ValueError("VietOCR batch_size must be positive")

        self.config_name = config_name
        self.device = "cuda:0" if device == "cuda" else device
        self.batch_size = batch_size
        self.beamsearch = beamsearch

        if predictor is not None:
            self.predictor = predictor
            self.weights = weights
            return

        try:
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor
        except ImportError as exc:
            raise RuntimeError(
                "VietOCR is not installed. Install MinerU with the 'vietocr' extra "
                "or run: python -m pip install vietocr==0.3.13"
            ) from exc

        load_config = config_loader or (
            lambda name: Cfg.load_config_from_file(str(CONFIG_FILES[name]))
        )
        make_predictor = predictor_factory or Predictor
        config = load_config(config_name)
        config["device"] = self.device
        config["predictor"]["beamsearch"] = beamsearch
        if weights:
            config["weights"] = weights
        # The complete VietOCR checkpoint is loaded immediately afterwards.
        # Avoid torchvision downloading an unused 548 MB ImageNet checkpoint.
        config.setdefault("cnn", {})["pretrained"] = False
        self.weights = config["weights"]
        self.predictor = make_predictor(config)
        if str(self.weights).startswith(("http://", "https://")):
            filename = Path(urlparse(str(self.weights)).path).name
            self.resolved_weights_path = Path(tempfile.gettempdir()) / filename
        else:
            self.resolved_weights_path = Path(str(self.weights)).expanduser()
        if hasattr(self.predictor, "model"):
            self.predictor.model.eval()

    @classmethod
    def from_env(cls, *, default_device: str) -> "VietOCRRecognizer":
        return cls(
            config_name=os.getenv("MINERU_VIETOCR_CONFIG", "vgg_transformer").strip(),
            weights=os.getenv("MINERU_VIETOCR_WEIGHTS") or None,
            device=os.getenv("MINERU_VIETOCR_DEVICE", default_device).strip(),
            batch_size=_env_positive_int("MINERU_VIETOCR_BATCH_SIZE", 64),
            beamsearch=_env_bool("MINERU_VIETOCR_BEAMSEARCH", False),
        )

    def __call__(
        self,
        img_list: Sequence[np.ndarray | Image.Image],
        *,
        tqdm_enable: bool = False,
        tqdm_desc: str = "OCR-rec Predict",
        tqdm_progress_bar=None,
    ) -> tuple[list[tuple[str, float]], float]:
        del tqdm_enable, tqdm_desc  # Progress is owned by MinerU's outer pipeline.
        started = time.perf_counter()
        if not img_list:
            return [], 0.0

        crops = [_to_pil_rgb(image) for image in img_list]
        results: list[tuple[str, float]] = []
        for offset in range(0, len(crops), self.batch_size):
            batch = crops[offset : offset + self.batch_size]
            if self.beamsearch:
                pairs = [
                    self.predictor.predict(image, return_prob=True) for image in batch
                ]
                texts = [pair[0] for pair in pairs]
                probabilities = [pair[1] for pair in pairs]
            elif self._can_decode_directly():
                texts, probabilities = self._predict_batch_eos_aware(batch)
            else:
                texts, probabilities = self.predictor.predict_batch(
                    batch, return_prob=True
                )
            if len(texts) != len(batch) or len(probabilities) != len(batch):
                raise RuntimeError(
                    "VietOCR returned a different number of predictions than input crops"
                )
            for text, probability in zip(texts, probabilities):
                score = float(probability) if probability is not None else 0.0
                if not math.isfinite(score):
                    score = 0.0
                score = min(1.0, max(0.0, score))
                results.append((unicodedata.normalize("NFC", str(text)), score))
            if tqdm_progress_bar is not None:
                tqdm_progress_bar.update(len(batch))

        return results, time.perf_counter() - started

    def _can_decode_directly(self) -> bool:
        return all(hasattr(self.predictor, name) for name in ("model", "vocab", "config"))

    def _predict_batch_eos_aware(
        self, batch: Sequence[Image.Image], *, max_seq_length: int = 128
    ) -> tuple[list[str], list[float]]:
        """Same bucketing and greedy decoding as ``Predictor.predict_batch``.

        Texts are unchanged; only the confidence uses ``_confidence_until_eos``.
        """
        import torch
        from torch.nn.functional import softmax
        from vietocr.tool.translate import process_input

        model, vocab, config = self.predictor.model, self.predictor.vocab, self.predictor.config
        dataset = config["dataset"]
        device = config["device"]
        sos, eos = vocab.go, vocab.eos

        buckets: dict[int, list[int]] = {}
        tensors = []
        for index, image in enumerate(batch):
            tensor = process_input(
                image, dataset["image_height"], dataset["image_min_width"], dataset["image_max_width"]
            )
            tensors.append(tensor)
            buckets.setdefault(tensor.shape[-1], []).append(index)

        texts: list[str] = [""] * len(batch)
        probabilities: list[float] = [0.0] * len(batch)
        model.eval()
        with torch.no_grad():
            for indices in buckets.values():
                images = torch.cat([tensors[i] for i in indices], 0).to(device)
                memory = model.transformer.forward_encoder(model.cnn(images))
                sentence = [[sos] * len(indices)]
                token_probs = [[1.0] * len(indices)]
                steps = 0
                while steps <= max_seq_length and not np.any(
                    np.asarray(sentence).T == eos, axis=1
                ).all():
                    target = torch.LongTensor(sentence).to(device)
                    output, memory = model.transformer.forward_decoder(target, memory)
                    # Mirror translate(): top-5 over the full softmax, keep the best.
                    values, tokens = torch.topk(softmax(output, dim=-1), 5)
                    values, tokens = values[:, -1, :], tokens[:, -1, :]
                    token_probs.append(values[:, 0].cpu().tolist())
                    sentence.append(tokens[:, 0].cpu().tolist())
                    steps += 1
                tokens_arr = np.asarray(sentence).T
                scores = _confidence_until_eos(tokens_arr, np.asarray(token_probs, dtype=float).T, eos_token=eos)
                decoded = vocab.batch_decode(tokens_arr.tolist())
                for position, index in enumerate(indices):
                    texts[index] = decoded[position]
                    probabilities[index] = float(scores[position])
        return texts, probabilities
