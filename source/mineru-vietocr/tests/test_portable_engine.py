"""Fast guardrails for the Docker-free document engine."""

from __future__ import annotations

import hashlib
import json
import zipfile
from argparse import Namespace

import pytest

from mineru_vietocr_engine import cli


def test_checkpoint_hash_gate(tmp_path):
    model = tmp_path / "models"
    for name in cli.REQUIRED_MODEL_PATHS:
        path = model / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"checkpoint")
    correct = hashlib.sha256(b"checkpoint").hexdigest()
    cli.verify_assets(model, weights, correct)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        cli.verify_assets(model, weights, "0" * 64)


def test_txt_passthrough_is_nfc_and_does_not_import_mineru(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text("Vie\u0323\u0302t Nam\r\n", encoding="utf-8")
    output = tmp_path / "result"
    monkeypatch.setattr(cli, "verify_assets", lambda *_: None)
    monkeypatch.setattr(cli, "_check_device", lambda *_: "cpu")
    args = Namespace(
        bundle_root=str(tmp_path), model_dir=None, weights=None,
        weights_sha256=cli.VIETOCR_SHA256, device="cpu", batch_size=16,
        window_size=16, input=str(source), output=str(output),
        max_bytes=1000, max_pages=1, max_pixels=1000,
        parse_method="auto", debug=False, auto_rotate="on", dewarp="on",
    )
    assert cli._run(args) == 0
    assert (output / "document.md").read_text(encoding="utf-8") == "Việt Nam\n"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["processor"] == "text_passthrough"
    assert manifest["orientation"]["skipped_reason"] == "text_passthrough"
    assert manifest["dewarp"]["skipped_reason"] == "text_passthrough" and manifest["corrected"] is None
    assert manifest["artifacts"]["document.md"]["sha256"] == cli.sha256_file(output / "document.md")
    with pytest.raises(FileExistsError):
        cli._run(args)


@pytest.mark.parametrize("extension", [".docx", ".pptx", ".xlsx"])
def test_office_requires_real_archive(tmp_path, extension):
    source = tmp_path / f"bad{extension}"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("other.xml", "invalid")
    with pytest.raises(ValueError, match="invalid"):
        cli._validate_input(source, 1000, 1, 1000)


def test_symlink_input_rejected(tmp_path):
    source = tmp_path / "real.txt"
    source.write_text("abc")
    alias = tmp_path / "alias.txt"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        cli._validate_input(alias, 1000, 1, 1000)


def test_invalid_device_rejected():
    with pytest.raises(ValueError, match="device must be"):
        cli._check_device("cudafoo")


def test_auto_rotate_flag_defaults_on():
    parse = cli._parser().parse_args
    assert parse(["run", "--input", "a.pdf", "--output", "out"]).auto_rotate == "on"
    assert parse(["run", "--input", "a.pdf", "--output", "out", "--auto-rotate", "off"]).auto_rotate == "off"
    with pytest.raises(SystemExit):
        parse(["run", "--input", "a.pdf", "--output", "out", "--auto-rotate", "maybe"])
