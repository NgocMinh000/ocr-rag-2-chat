#!/usr/bin/env python3
"""Benchmark pretrained or fine-tuned VietOCR on a frozen line-crop TSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import time
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

from mineru.model.ocr.vietocr_recognizer import VietOCRRecognizer  # noqa: E402


def edit_distance(reference: Sequence[object], hypothesis: Sequence[object]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row_index, reference_item in enumerate(reference, start=1):
        current = [row_index]
        for column_index, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column_index] + 1,
                    previous[column_index - 1] + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def remove_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def digits(text: str) -> str:
    return "".join(char for char in text if char.isdigit())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_summary(rows: list[dict[str, object]], prediction_field: str) -> dict[str, object]:
    char_edits = 0
    reference_characters = 0
    word_edits = 0
    reference_words = 0
    exact = 0
    digit_lines = 0
    digit_exact = 0
    diacritic_lines = 0
    diacritic_char_edits = 0
    diacritic_reference_characters = 0

    for row in rows:
        ground_truth = nfc(str(row["ground_truth"]))
        prediction = nfc(str(row[prediction_field]))
        current_char_edits = edit_distance(ground_truth, prediction)
        char_edits += current_char_edits
        reference_characters += len(ground_truth)
        word_edits += edit_distance(ground_truth.split(), prediction.split())
        reference_words += len(ground_truth.split())
        exact += prediction == ground_truth
        reference_digits = digits(ground_truth)
        if reference_digits:
            digit_lines += 1
            digit_exact += digits(prediction) == reference_digits
        if remove_diacritics(ground_truth) != ground_truth:
            diacritic_lines += 1
            diacritic_char_edits += current_char_edits
            diacritic_reference_characters += len(ground_truth)

    count = len(rows)
    return {
        "samples": count,
        "cer": char_edits / reference_characters if reference_characters else 0.0,
        "wer": word_edits / reference_words if reference_words else 0.0,
        "exact_line_accuracy": exact / count if count else 0.0,
        "character_edits": char_edits,
        "ground_truth_characters": reference_characters,
        "digit_line_exact_accuracy": digit_exact / digit_lines if digit_lines else None,
        "digit_lines": digit_lines,
        "diacritic_cer": (
            diacritic_char_edits / diacritic_reference_characters
            if diacritic_reference_characters
            else None
        ),
        "diacritic_lines": diacritic_lines,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="TSV containing crop_path, ground_truth and optional baseline fields",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/runs/vietocr-benchmark"
    )
    parser.add_argument(
        "--config-name",
        choices=("vgg_transformer", "vgg_seq2seq"),
        default="vgg_transformer",
    )
    parser.add_argument("--weights", help="Fine-tuned local checkpoint or compatible URL")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--crop-field", default="crop_path")
    parser.add_argument("--ground-truth-field", default="ground_truth")
    parser.add_argument("--baseline-field", default="baseline_prediction")
    parser.add_argument("--sample-id-field", default="sample_id")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = args.manifest.resolve()
    with manifest.open(encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle, delimiter="\t"))

    selected = []
    for row in source_rows:
        if row.get("include", "1") != "1":
            continue
        crop = Path(row[args.crop_field])
        if not crop.is_absolute():
            crop = ROOT / crop
        if not crop.is_file():
            raise FileNotFoundError(f"Missing crop: {crop}")
        selected.append((row, crop))
        if args.limit is not None and len(selected) >= args.limit:
            break

    recognizer = VietOCRRecognizer(
        config_name=args.config_name,
        weights=args.weights,
        device=args.device,
        batch_size=args.batch_size,
    )
    predictions: list[dict[str, object]] = []
    started = time.perf_counter()
    for offset in range(0, len(selected), args.batch_size):
        batch_rows = selected[offset : offset + args.batch_size]
        images = []
        for _, crop in batch_rows:
            with Image.open(crop) as image:
                images.append(image.convert("RGB"))
        batch_results, _ = recognizer(images)
        for (source, crop), (prediction, score) in zip(batch_rows, batch_results):
            ground_truth = nfc(source[args.ground_truth_field])
            predictions.append(
                {
                    "sample_id": source.get(args.sample_id_field, ""),
                    "crop_path": str(crop.relative_to(ROOT)),
                    "ground_truth": ground_truth,
                    "baseline_prediction": nfc(source.get(args.baseline_field, "")),
                    "vietocr_prediction": prediction,
                    "vietocr_score": score,
                    "vietocr_char_edits": edit_distance(ground_truth, prediction),
                }
            )
    elapsed = time.perf_counter() - started

    vietocr_metrics = metric_summary(predictions, "vietocr_prediction")
    baseline_available = bool(predictions) and any(
        row["baseline_prediction"] for row in predictions
    )
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "manifest": str(manifest.relative_to(ROOT)),
        "manifest_sha256": sha256_file(manifest),
        "model": {
            "package": "vietocr",
            "package_version": importlib.metadata.version("vietocr"),
            "config_name": args.config_name,
            "weights": args.weights or "upstream_pretrained",
            "weights_path": str(recognizer.resolved_weights_path),
            "weights_sha256": sha256_file(recognizer.resolved_weights_path),
            "device": args.device,
            "batch_size": args.batch_size,
        },
        "runtime": {
            "inference_seconds": elapsed,
            "lines_per_second": len(predictions) / elapsed if elapsed else None,
        },
        "vietocr": vietocr_metrics,
        "baseline": (
            metric_summary(predictions, "baseline_prediction")
            if baseline_available
            else None
        ),
    }
    if report["baseline"]:
        report["comparison"] = {
            "cer_reduction": report["baseline"]["cer"] - vietocr_metrics["cer"],
            "relative_cer_reduction": (
                (report["baseline"]["cer"] - vietocr_metrics["cer"])
                / report["baseline"]["cer"]
                if report["baseline"]["cer"]
                else None
            ),
            "exact_line_accuracy_gain": (
                vietocr_metrics["exact_line_accuracy"]
                - report["baseline"]["exact_line_accuracy"]
            ),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "finetuned" if args.weights else "pretrained"
    prediction_path = args.output_dir / f"{args.config_name}_{suffix}_predictions.tsv"
    report_path = args.output_dir / f"{args.config_name}_{suffix}_metrics.json"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(predictions[0]) if predictions else ["sample_id"]
        writer = csv.DictWriter(
            handle, fieldnames=fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(predictions)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"predictions: {prediction_path}")
    print(f"metrics: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
