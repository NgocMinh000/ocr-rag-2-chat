"""Resident document runner: one configured MinerU model cache for a GPU process."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unicodedata
import uuid
from pathlib import Path

from . import cli, orientation
from .settings import Settings

SERVE_VERSION = "1.0.0"


def prepare_input(snapshot: Path, suffix: str, parse_method: str, *, read_fn, orienter, auto_rotate: bool):
    """MinerU input bytes for one document (shared by the server worker and the CLI).

    Images become a one-page PDF (EXIF applied) via MinerU's read_fn. Pages that go through OCR are then
    checked for 90/180/270 degree turns and fixed losslessly through /Rotate (plan: PLAN_AUTO_ROTATE.md).
    With auto_rotate off the bytes are exactly what read_fn returned.
    """
    pdf_bytes = read_fn(snapshot, file_suffix="tiff" if suffix == ".tif" else suffix.lstrip("."))
    try:
        reason = orientation.skip_reason(suffix, parse_method, pdf_bytes, enabled=auto_rotate)
    except Exception as exc:  # e.g. classify() failing on an odd PDF: MinerU decides on its own as before
        reason = f"error: {type(exc).__name__}: {exc}"[:300]
    return orientation.orient_pdf(pdf_bytes, orienter, needs=reason is None, skipped_reason=reason, enabled=auto_rotate)


class DocumentEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model_instance_id = uuid.uuid4().hex
        self.model_dir = settings.bundle / "models/mineru-pipeline"
        self.weights = settings.bundle / "models/vietocr/vgg_transformer.pth"
        cli.verify_assets(self.model_dir, self.weights, cli.VIETOCR_SHA256)
        self.device = cli._check_device(settings.device)
        cli.configure_runtime(self.model_dir, self.weights, device=self.device,
                              batch_size=settings.batch_size, window_size=settings.window_size,
                              config_path=settings.data / "runtime/mineru.json")
        os.environ["MINERU_DEVICE_MODE"] = self.device
        os.environ["MINERU_ENABLE_PIPELINE_INFERENCE_LOCKS"] = "true"
        from mineru.cli.common import do_parse, read_fn
        self.do_parse, self.read_fn = do_parse, read_fn
        # Loaded even when the server default is off, so jobs can still ask for auto_rotate=true.
        self.orienter = None
        try:
            self.orienter = orientation.PageOrienter(orientation.model_path(settings.bundle),
                                                     min_conf=settings.auto_rotate_min_conf,
                                                     min_margin=settings.auto_rotate_min_margin)
        except Exception:
            if settings.auto_rotate:
                raise

    def details(self):
        import torch
        return dict(engine_version=SERVE_VERSION, architecture="resident-document-worker",
                    inference_runtime="pytorch", model="mineru-vietocr", backend="pipeline", language="vi",
                    mineru=cli._version("mineru"), vietocr=cli._version("vietocr"), torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(self.device), device=self.device,
                    gpu_memory_bytes=torch.cuda.memory_allocated(self.device),
                    worker_pid=os.getpid(), model_instance_id=self.model_instance_id,
                    checkpoint_sha256=cli.VIETOCR_SHA256,
                    window_size=self.settings.window_size, batch_size=self.settings.batch_size,
                    auto_rotate=self.settings.auto_rotate,
                    orientation_model_sha256=self.orienter.sha256 if self.orienter else None)

    def warmup(self):
        fixture = self.settings.bundle / "examples/mineru_vi_test.png"
        expected = self.settings.bundle / "examples/expected/mineru_vi_test.md"
        with tempfile.TemporaryDirectory(prefix="warmup-", dir=self.settings.data) as temp:
            destination = Path(temp) / "result"
            self.process(fixture, destination, parse_method="ocr", inspection=False)
            text = (destination / "document.md").read_text(encoding="utf-8")
            lines = [line.strip() for line in expected.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(lines) != 5 or any(line not in text for line in lines):
                raise RuntimeError("Vietnamese startup acceptance failed: expected exact 5/5 lines")
        if self.orienter is not None:
            self.check_orientation(fixture)

    def check_orientation(self, fixture: Path):
        """Startup acceptance for auto-rotate: the fixture upright, upside down and turned 90 degrees clockwise."""
        import io
        from PIL import Image

        upright = Image.open(fixture).convert("RGB")
        pages = [upright, upright.rotate(180, expand=True), upright.rotate(-90, expand=True)]
        buffer = io.BytesIO()
        pages[0].save(buffer, format="PDF", save_all=True, append_images=pages[1:], resolution=200)
        fixed, report = orientation.orient_pdf(buffer.getvalue(), self.orienter)
        found = [(page["page"], page["rotated"]) for page in report["pages"]]
        if report["skipped_reason"] or found != [(2, 180), (3, 90)]:
            raise RuntimeError(f"Orientation startup acceptance failed: expected pages 2->180, 3->90, got {found} "
                               f"({report['skipped_reason']})")
        sizes = [image.size for image in orientation.render_thumbnails(fixed, short=64)]
        if any(width <= height for width, height in sizes):
            raise RuntimeError("Orientation startup acceptance failed: corrected pages are not upright")

    def process(self, source: Path, destination: Path, *, parse_method="auto", inspection=False, storing=lambda: None,
                auto_rotate=None):
        settings = self.settings
        auto_rotate = settings.auto_rotate if auto_rotate is None else bool(auto_rotate)
        started = time.perf_counter()
        suffix = cli._validate_input(source, settings.max_bytes, settings.max_pages, settings.max_pixels)
        if parse_method not in {"auto", "ocr"}:
            raise ValueError("parse_method must be auto or ocr")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="partial-", dir=destination.parent) as scratch:
            work = Path(scratch)
            snapshot = work / f"input{suffix}"
            shutil.copyfile(source, snapshot)
            final = work / "final"
            final.mkdir()
            recorder = None
            original_recognizer = None
            if inspection:
                from web_demo.engine_runner import CropRecorder
                from mineru.model.ocr.vietocr_recognizer import VietOCRRecognizer, _to_pil_rgb
                recorder = CropRecorder(final / "inspection")
                original_recognizer = recorder.install(VietOCRRecognizer, _to_pil_rgb)
            try:
                if suffix == ".txt":
                    text = unicodedata.normalize("NFC", snapshot.read_text(encoding="utf-8-sig")).replace("\r\n", "\n").replace("\r", "\n")
                    if "\ufffd" in text or "\u25a1" in text:
                        raise ValueError("Input contains replacement or missing-character glyphs")
                    (final / "document.md").write_text(text, encoding="utf-8")
                    (final / "content_list.json").write_text(json.dumps([dict(type="text", text=text, page_idx=0, bbox=None)], ensure_ascii=False), encoding="utf-8")
                    processor, effective_method = "text_passthrough", None
                    orientation_report = orientation.base_report(
                        enabled=auto_rotate, skipped_reason=orientation.skip_reason(suffix, "auto", None, enabled=auto_rotate))
                    artifacts = {name: dict(sha256=cli.sha256_file(final / name), size=(final / name).stat().st_size) for name in ("document.md", "content_list.json")}
                    storing()
                else:
                    raw = work / "raw"
                    effective_method = "ocr" if suffix in cli.IMAGE_SUFFIXES else parse_method
                    pdf_bytes, orientation_report = prepare_input(snapshot, suffix, effective_method, read_fn=self.read_fn,
                                                                  orienter=self.orienter, auto_rotate=auto_rotate)
                    self.do_parse(output_dir=str(raw), pdf_file_names=["document"],
                                  pdf_bytes_list=[pdf_bytes],
                                  p_lang_list=["vi"], backend="pipeline", parse_method=effective_method,
                                  formula_enable=True, table_enable=True, f_draw_layout_bbox=inspection,
                                  f_draw_span_bbox=inspection, f_dump_md=True, f_dump_middle_json=False,
                                  f_dump_model_output=False, f_dump_orig_pdf=False, f_dump_content_list=True)
                    storing()
                    artifacts = cli._extract_artifacts(raw, final)
                    processor = "office_native" if suffix in {".docx", ".pptx", ".xlsx"} else "mineru_pipeline"
                    if processor == "office_native":
                        effective_method = None
                    if recorder:
                        for mode in ("layout", "span"):
                            matches = list(raw.rglob(f"document_{mode}.pdf"))
                            if len(matches) == 1:
                                cli._copy_artifact(matches[0], final / "inspection" / f"{mode}.pdf", raw)
                                recorder.visualizations.append(mode)
                if recorder:
                    recorder.flush()
                    for file in (final / "inspection").iterdir():
                        if file.is_file() and not file.is_symlink():
                            name = file.relative_to(final).as_posix()
                            artifacts[name] = dict(sha256=cli.sha256_file(file), size=file.stat().st_size)
                manifest = dict(schema_version=1, input=dict(name=source.name, sha256=cli.sha256_file(snapshot), size=snapshot.stat().st_size),
                                engine={**self.details(), "table_enable": True, "formula_enable": True},
                                processor=processor, parse_method=effective_method, orientation=orientation_report,
                                duration_seconds=round(time.perf_counter() - started, 3), artifacts=artifacts)
                marker = final / "manifest.json"
                marker.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                # Ensure the completion marker and files are durable before SQLite completion.
                for file in final.rglob("*"):
                    if file.is_file():
                        with file.open("rb") as stream:
                            os.fsync(stream.fileno())
                for directory in [*sorted((p for p in final.rglob("*") if p.is_dir()), reverse=True), final]:
                    fd = os.open(directory, os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                os.replace(final, destination)
                fd = os.open(destination.parent, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return manifest
            finally:
                if original_recognizer is not None:
                    VietOCRRecognizer.__call__ = original_recognizer
