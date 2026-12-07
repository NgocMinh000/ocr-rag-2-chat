"""Run the existing MinerU pipeline as a relocatable, local OCR engine."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Any


VIETOCR_SHA256 = "380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59"
REQUIRED_MODEL_PATHS = (
    "models/Layout/PP-DocLayoutV2/model.safetensors",
    "models/MFR/unimernet_hf_small_2503/model.safetensors",
    "models/OCR/paddleocr_torch/Multilingual_PP-OCRv3_det_infer.pth",
    "models/TabRec/SlanetPlus/slanet-plus.onnx",
    "models/TabRec/UnetStructure/unet.onnx",
    "models/TabCls/paddle_table_cls/PP-LCNet_x1_0_table_cls.onnx",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".jp2", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
SUPPORTED_SUFFIXES = IMAGE_SUFFIXES | {".pdf", ".docx", ".pptx", ".xlsx", ".txt"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    bundle = Path(args.bundle_root).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else bundle / "models/mineru-pipeline"
    weights = Path(args.weights).expanduser().resolve() if args.weights else bundle / "models/vietocr/vgg_transformer.pth"
    return bundle, model_dir, weights


def verify_assets(model_dir: Path, weights: Path, expected_hash: str) -> None:
    if len(expected_hash) != 64 or any(c not in "0123456789abcdef" for c in expected_hash):
        raise ValueError("VietOCR SHA-256 must be 64 lowercase hex characters")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"MinerU model directory is missing: {model_dir}")
    for relative in REQUIRED_MODEL_PATHS:
        path = model_dir / relative
        if not path.is_file():
            raise FileNotFoundError(f"MinerU model is missing: {path}")
    if not weights.is_file():
        raise FileNotFoundError(f"VietOCR checkpoint is missing: {weights}")
    actual_hash = sha256_file(weights)
    if actual_hash != expected_hash:
        raise RuntimeError(f"VietOCR checkpoint checksum mismatch: {actual_hash}")


def _check_device(device: str) -> str:
    import torch

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device != "cpu" and not (device == "cuda" or re.fullmatch(r"cuda:\d+", device)):
        raise ValueError("device must be auto, cpu, cuda or cuda:N")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check NVIDIA driver and PyTorch CUDA wheel")
    if device.startswith("cuda"):
        try:
            index = int(device.split(":", 1)[1]) if ":" in device else 0
        except ValueError as exc:
            raise ValueError("device must be cuda or cuda:N") from exc
        if index < 0 or index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable")
    return device


def configure_runtime(model_dir: Path, weights: Path, *, device: str, batch_size: int, window_size: int, config_path: Path) -> str:
    if batch_size < 1 or window_size < 1:
        raise ValueError("batch-size and window-size must be positive")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "models-dir": {"pipeline": str(model_dir), "vlm": ""},
        "model-source": "huggingface",
        "config_version": "1.3.2",
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    # MinerU captures the config path at import time. Set all variables first.
    os.environ.update({
        "MINERU_TOOLS_CONFIG_JSON": str(config_path),
        "MINERU_MODEL_SOURCE": "local",
        "MINERU_VIETOCR_WEIGHTS": str(weights),
        "MINERU_VIETOCR_CONFIG": "vgg_transformer",
        "MINERU_VIETOCR_DEVICE": device,
        "MINERU_VIETOCR_BATCH_SIZE": str(batch_size),
        "MINERU_VIETOCR_BEAMSEARCH": "false",
        "MINERU_PROCESSING_WINDOW_SIZE": str(window_size),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    return device


def _validate_input(path: Path, max_bytes: int, max_pages: int, max_pixels: int) -> str:
    if not path.is_file() or path.is_symlink():
        raise ValueError("input must be a regular local file, not a symlink")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"unsupported input extension: {suffix}")
    if path.stat().st_size == 0 or path.stat().st_size > max_bytes:
        raise ValueError(f"input must have 1..{max_bytes} bytes")
    if suffix == ".pdf":
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(str(path))
        try:
            pages = len(document)
        finally:
            document.close()
        if not 1 <= pages <= max_pages:
            raise ValueError(f"PDF page count must be 1..{max_pages}: {pages}")
    elif suffix in IMAGE_SUFFIXES:
        from PIL import Image

        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("multi-frame images are not supported")
            if image.width * image.height > max_pixels:
                raise ValueError(f"image exceeds {max_pixels} pixels")
            image.load()
    elif suffix == ".txt":
        path.read_text(encoding="utf-8-sig")
    elif suffix in {".docx", ".pptx", ".xlsx"}:
        expected = {".docx": "word/document.xml", ".pptx": "ppt/presentation.xml", ".xlsx": "xl/workbook.xml"}[suffix]
        try:
            with zipfile.ZipFile(path) as archive:
                members = archive.infolist()
                if len(members) > 10000 or expected not in archive.namelist():
                    raise ValueError("invalid or oversized Office archive")
                if sum(member.file_size for member in members) > 1024 * 1024 * 1024:
                    raise ValueError("Office archive expands beyond 1 GiB")
                if any(member.flag_bits & 0x1 for member in members):
                    raise ValueError("encrypted Office archive is unsupported")
                if any(member.file_size > max(member.compress_size, 1) * 1000 for member in members):
                    raise ValueError("Office archive has excessive compression ratio")
        except zipfile.BadZipFile as exc:
            raise ValueError("invalid Office archive") from exc
    return suffix


def _copy_artifact(source: Path, destination: Path, root: Path) -> dict[str, Any]:
    if source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"unsafe MinerU artifact path: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() in {".md", ".json"}:
        value = source.read_text(encoding="utf-8")
        value = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
        if "\ufffd" in value or "\u25a1" in value:
            raise RuntimeError(f"OCR output contains replacement glyphs: {source}")
        destination.write_text(value, encoding="utf-8", newline="\n")
    else:
        shutil.copyfile(source, destination)
    return {"sha256": sha256_file(destination), "size": destination.stat().st_size}


def _extract_artifacts(raw: Path, final: Path) -> dict[str, dict[str, Any]]:
    names = {
        "document.md": "document.md",
        "document_content_list.json": "content_list.json",
        "document_content_list_v2.json": "content_list_v2.json",
        "document_middle.json": "debug/middle.json",
        "document_model.json": "debug/model.json",
    }
    artifacts: dict[str, dict[str, Any]] = {}
    for source_name, target_name in names.items():
        matches = list(raw.rglob(source_name))
        if source_name in {"document.md", "document_content_list.json"} and len(matches) != 1:
            raise RuntimeError(f"MinerU must produce exactly one {source_name}")
        if len(matches) > 1:
            raise RuntimeError(f"MinerU produced duplicate {source_name}")
        if matches:
            artifacts[target_name] = _copy_artifact(matches[0], final / target_name, raw)
    for images_dir in raw.rglob("images"):
        if not images_dir.is_dir() or images_dir.is_symlink():
            continue
        for image in images_dir.rglob("*"):
            if not image.is_file():
                continue
            relative = image.relative_to(images_dir)
            name = (Path("images") / relative).as_posix()
            if name in artifacts:
                raise RuntimeError(f"duplicate image artifact: {name}")
            artifacts[name] = _copy_artifact(image, final / name, raw)
    return artifacts


def _orienter(bundle: Path, required: bool):
    """PageOrienter for auto-rotate; thresholds follow OCR_ENGINE_AUTO_ROTATE_MIN_CONF/_MIN_MARGIN like the server."""
    from . import orientation

    try:
        return orientation.PageOrienter(orientation.model_path(bundle),
                                        min_conf=float(os.environ.get("OCR_ENGINE_AUTO_ROTATE_MIN_CONF", orientation.DEFAULT_MIN_CONF)),
                                        min_margin=float(os.environ.get("OCR_ENGINE_AUTO_ROTATE_MIN_MARGIN", orientation.DEFAULT_MIN_MARGIN)))
    except (OSError, RuntimeError, ValueError):
        if required:
            raise
        return None


def _dewarper(bundle: Path, required: bool):
    """Dewarper (CPU, onnxruntime) from models-extra/dewarp; threads follow OCR_ENGINE_DEWARP_THREADS like the server."""
    try:
        from . import dewarp

        return dewarp.load(bundle, threads=int(os.environ.get("OCR_ENGINE_DEWARP_THREADS", "4")))
    except (OSError, RuntimeError, ValueError, ImportError):
        if required:
            raise
        return None


def _run(args: argparse.Namespace) -> int:
    bundle, model_dir, weights = _paths(args)
    verify_assets(model_dir, weights, args.weights_sha256)
    device = _check_device(args.device)
    source = Path(args.input).expanduser().absolute()
    suffix = _validate_input(source, args.max_bytes, args.max_pages, args.max_pixels)
    source_name = source.name
    auto_rotate = args.auto_rotate == "on"
    # Text and Office inputs never go through OCR: no model needed for them.
    needs_model = auto_rotate and suffix not in {".txt", ".docx", ".pptx", ".xlsx"}
    orienter = _orienter(bundle, required=True) if needs_model else None
    dewarp_on = args.dewarp == "on"
    dewarper = _dewarper(bundle, required=True) if dewarp_on and suffix in IMAGE_SUFFIXES else None
    destination = Path(args.output).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.resolve() == source.parent.resolve() and destination.name == source.name:
        raise ValueError("output must differ from input")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".mineru-vietocr-", dir=destination.parent) as scratch:
        work = Path(scratch)
        snapshot = work / f"input{suffix}"
        shutil.copyfile(source, snapshot)
        _validate_input(snapshot, args.max_bytes, args.max_pages, args.max_pixels)
        final = work / "final"
        final.mkdir()
        config_path = work / "mineru.json"
        configure_runtime(model_dir, weights, device=device, batch_size=args.batch_size, window_size=args.window_size, config_path=config_path)
        if suffix == ".txt":
            content = unicodedata.normalize("NFC", snapshot.read_text(encoding="utf-8-sig"))
            content = content.replace("\r\n", "\n").replace("\r", "\n")
            (final / "document.md").write_text(content, encoding="utf-8", newline="\n")
            (final / "content_list.json").write_text(json.dumps([{"type": "text", "text": content, "bbox": None, "page_idx": 0}], ensure_ascii=False, indent=2), encoding="utf-8")
            artifacts = {name: {"sha256": sha256_file(final / name), "size": (final / name).stat().st_size} for name in ("document.md", "content_list.json")}
            processor = "text_passthrough"
            effective_method = None
            from . import orientation

            orientation_report = orientation.base_report(
                enabled=auto_rotate, skipped_reason=orientation.skip_reason(suffix, "auto", None, enabled=auto_rotate))
            from . import dewarp

            dewarp_report = dewarp.base_report(enabled=dewarp_on, skipped_reason=dewarp.skip_reason(suffix, enabled=dewarp_on))
            corrected = None
        else:
            from mineru.cli.common import do_parse, read_fn
            from .runtime import prepare_input

            effective_method = "ocr" if suffix in IMAGE_SUFFIXES else args.parse_method
            raw = work / "raw"
            prepared = prepare_input(snapshot, suffix, effective_method, read_fn=read_fn, orienter=orienter,
                                     auto_rotate=auto_rotate, dewarper=dewarper, dewarp=dewarp_on)
            pdf_bytes, orientation_report = prepared.pdf_bytes, prepared.orientation
            dewarp_report, corrected = prepared.dewarp, prepared.corrected
            do_parse(
                output_dir=str(raw),
                pdf_file_names=["document"],
                pdf_bytes_list=[pdf_bytes],
                p_lang_list=["vi"],
                backend="pipeline",
                parse_method=effective_method,
                formula_enable=True,
                table_enable=True,
                f_draw_layout_bbox=False,
                f_draw_span_bbox=False,
                f_dump_md=True,
                f_dump_middle_json=args.debug,
                f_dump_model_output=args.debug,
                f_dump_orig_pdf=False,
                f_dump_content_list=True,
            )
            artifacts = _extract_artifacts(raw, final)
            if corrected:
                (final / corrected["artifact"]).write_bytes(prepared.corrected_bytes)
                artifacts[corrected["artifact"]] = {"sha256": sha256_file(final / corrected["artifact"]),
                                                    "size": len(prepared.corrected_bytes)}
            processor = "office_native" if suffix in {".docx", ".pptx", ".xlsx"} else "mineru_pipeline"
            if processor == "office_native":
                effective_method = None
        manifest = {
            "schema_version": 1,
            "input": {"name": source_name, "sha256": sha256_file(snapshot), "size": snapshot.stat().st_size},
            "engine": {"backend": "pipeline", "language": "vi", "mineru_version": _version("mineru"), "vietocr_version": _version("vietocr"), "torch_version": _version("torch"), "checkpoint_sha256": args.weights_sha256, "device": device},
            "processor": processor,
            "parse_method": effective_method,
            "orientation": orientation_report,
            "dewarp": dewarp_report,
            "corrected": corrected,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "artifacts": artifacts,
        }
        (final / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(final, destination)
    print(json.dumps({"status": "completed", "output": str(destination), "manifest": str(destination / "manifest.json")}, ensure_ascii=False))
    return 0


def _dewarp_dir(bundle: Path) -> Path:
    return Path(bundle) / "models-extra/dewarp"


def _doctor(args: argparse.Namespace) -> int:
    bundle, model_dir, weights = _paths(args)
    verify_assets(model_dir, weights, args.weights_sha256)
    device = _check_device(args.device)
    import torch

    gpu_index = int(device.split(":", 1)[1]) if ":" in device else 0
    from . import orientation
    from .settings import parse_switch

    rotate_default = parse_switch(os.environ.get("OCR_ENGINE_AUTO_ROTATE", "on"), "OCR_ENGINE_AUTO_ROTATE")
    orienter = _orienter(bundle, required=rotate_default)
    if orienter is not None:
        from PIL import Image

        orienter.decide_image(Image.new("RGB", (448, 448), "white"))  # one real onnxruntime pass
    orientation_details = {"auto_rotate": rotate_default, "orientation_model": str(orientation.model_path(bundle)),
                           "orientation_model_sha256": orienter.sha256 if orienter else None}
    dewarp_default = parse_switch(os.environ.get("OCR_ENGINE_DEWARP", "on"), "OCR_ENGINE_DEWARP")
    dewarper = _dewarper(bundle, required=dewarp_default)
    if dewarper is not None:
        from PIL import Image

        from . import dewarp

        dewarp.dewarp_pil(Image.new("RGB", (480, 640), "white"), dewarper)  # one real onnxruntime pass
    orientation_details.update(dewarp=dewarp_default, dewarp_models=str(_dewarp_dir(bundle)),
                               dewarp_models_verified=dewarper is not None)
    details = {"status": "ready", "bundle_root": str(bundle), "models": str(model_dir), "checkpoint": str(weights), "device": device, "gpu": torch.cuda.get_device_name(gpu_index) if device.startswith("cuda") else None, "python": sys.version.split()[0], "torch": torch.__version__, "mineru": _version("mineru"), "vietocr": _version("vietocr"), **orientation_details}
    print(json.dumps(details, ensure_ascii=False))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Portable MinerU-VietOCR document engine (no Docker/API/queue)")
    parser.add_argument("--bundle-root", default=os.environ.get("MINERU_VIETOCR_BUNDLE", "."))
    parser.add_argument("--model-dir")
    parser.add_argument("--weights")
    parser.add_argument("--weights-sha256", default=VIETOCR_SHA256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--window-size", type=int, default=16)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check model/checkpoint/GPU before running")
    run = commands.add_parser("run", help="Process one local document")
    run.add_argument("--input", required=True)
    run.add_argument("--output", required=True, help="New output directory; must not exist")
    run.add_argument("--parse-method", choices=("auto", "ocr"), default="auto")
    run.add_argument("--debug", action="store_true")
    run.add_argument("--auto-rotate", choices=("on", "off"), default="on",
                     help="Detect and fix pages turned 90/180/270 degrees before OCR (default on)")
    run.add_argument("--dewarp", choices=("on", "off"), default="on",
                     help="Flatten curved page photos after auto-rotate, before OCR (images only; default on)")
    run.add_argument("--max-bytes", type=int, default=250 * 1024 * 1024)
    run.add_argument("--max-pages", type=int, default=200)
    run.add_argument("--max-pixels", type=int, default=80_000_000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _doctor(args) if args.command == "doctor" else _run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
