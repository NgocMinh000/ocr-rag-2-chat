#!/usr/bin/env python3
"""Build a relocatable Ubuntu x86_64 offline bundle from verified local assets."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CHECKPOINT_SHA = "380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def call(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def copy_regular_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            if path.is_symlink() and not path.resolve().is_relative_to(source.parents[1]):
                raise RuntimeError(f"model symlink escapes its repository: {path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target, follow_symlinks=True)
        else:
            raise RuntimeError(f"unexpected model entry: {path}")


def build(args: argparse.Namespace) -> None:
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("builder requires Linux x86_64 and Python 3.12")
    if args.offline_wheels and not args.seed_wheels:
        raise ValueError("--offline-wheels requires --seed-wheels")
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.refresh_code:
        raise FileExistsError(f"refusing to overwrite: {output}")
    source_models = Path(args.mineru_models).expanduser().resolve()
    checkpoint = Path(args.vietocr_checkpoint).expanduser().resolve()
    if output.is_relative_to(source_models) or output.is_relative_to(ROOT):
        raise ValueError("output must be outside the model snapshot and source package")
    if digest(checkpoint) != EXPECTED_CHECKPOINT_SHA:
        raise RuntimeError("VietOCR checkpoint SHA-256 mismatch")
    if args.refresh_code:
        # Refresh only generated application assets; never include or alter live engine data/venv.
        if not (output / "SHA256SUMS").is_file() or digest(output / "models/vietocr/vgg_transformer.pth") != EXPECTED_CHECKPOINT_SHA:
            raise ValueError("--refresh-code requires a previously built, valid bundle")
    output.mkdir(parents=True, exist_ok=args.refresh_code)
    for name in ("install", "engine", "verify", "smoke", "serve", "fetch-orientation-model", "fetch-dewarp-models"):
        target = output / "bin" / f"{name}.sh"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "portable" / f"{name}.sh", target)
        target.chmod(0o755)
    if not args.refresh_code:
        copy_regular_tree(source_models, output / "models" / "mineru-pipeline")
    weight_target = output / "models" / "vietocr" / "vgg_transformer.pth"
    weight_target.parent.mkdir(parents=True, exist_ok=True)
    if not args.refresh_code:
        shutil.copyfile(checkpoint, weight_target)
    for name in ("mineru_vi_test.png",):
        target = output / "examples" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "examples" / name, target)
    expected = output / "examples" / "expected" / "mineru_vi_test.md"
    expected.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "examples" / "expected" / "mineru_vi_test.md", expected)
    server_readme = (ROOT / "docs" / "ENGINE_SERVER.md").read_text(encoding="utf-8")
    (output / "README.md").write_text(server_readme.replace("](engine/", "](docs/"), encoding="utf-8")
    copy_regular_tree(ROOT / "docs" / "engine", output / "docs")
    copy_regular_tree(ROOT / "examples" / "engine", output / "examples" / "client")
    copy_regular_tree(ROOT / "portable" / "server", output / "config")
    for notice in ("LICENSE.md", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(ROOT / notice, output / notice)
    shutil.copyfile(ROOT / "portable" / "constraints.txt", output / "constraints.txt")
    wheels = output / "wheels"
    wheels.mkdir(exist_ok=args.refresh_code)
    with tempfile.TemporaryDirectory(prefix="mineru-engine-build-") as temp:
        source_copy = Path(temp) / "source"
        shutil.copytree(
            ROOT,
            source_copy,
            ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.egg-info", "build", "dist", "models", "outputs", ".pytest_cache"),
        )
        call(sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels), str(source_copy))
    if args.seed_wheels:
        seed = Path(args.seed_wheels).expanduser().resolve()
        if not seed.is_dir():
            raise FileNotFoundError(seed)
        for wheel in seed.glob("*.whl"):
            if not wheel.name.startswith("mineru-"):
                shutil.copyfile(wheel, wheels / wheel.name)
    if not args.skip_wheels:
        torch_index = ["--no-index", "--find-links", str(wheels)] if args.offline_wheels else ["--index-url", "https://download.pytorch.org/whl/cu130"]
        call(sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--dest", str(wheels), *torch_index, "torch==2.11.0+cu130", "torchvision==0.26.0+cu130")
        project_wheel = next(wheels.glob("mineru-3.4.0-*.whl"))
        direct_project = f"mineru[pipeline] @ {project_wheel.as_uri()}"
        local_index = ["--no-index"] if args.offline_wheels else []
        call(sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--dest", str(wheels), "--find-links", str(wheels), *local_index, "--constraint", str(ROOT / "portable" / "constraints.txt"), direct_project, "einops==0.8.1", "gdown==5.2.2", "Pillow==12.3.0", "six==1.17.0")
        call(sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps", "--dest", str(wheels), "--find-links", str(wheels), *local_index, "vietocr==0.3.13")
    manifest_lines = []
    for file in sorted(output.rglob("*")):
        if file.relative_to(output).parts[0] in {".venv", "engine-data", "__pycache__"}:
            continue
        if file.is_symlink():
            raise RuntimeError(f"bundle contains a symlink: {file}")
        if file.is_file() and file.name != "SHA256SUMS":
            manifest_lines.append(f"{digest(file)}  {file.relative_to(output).as_posix()}")
    (output / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    if args.tar:
        archive = output.with_name(output.name + ".tar.gz")
        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            tar.add(output, arcname=output.name, recursive=False)
            for relative in ["SHA256SUMS", *(line.split("  ", 1)[1] for line in manifest_lines)]:
                tar.add(output / relative, arcname=f"{output.name}/{relative}", recursive=False)
        checksum = archive.with_name(archive.name + ".sha256")
        checksum.write_text(f"{digest(archive)}  {archive.name}\n", encoding="ascii")
        print(f"Archive: {archive} ({archive.stat().st_size} bytes)")
    print(f"Bundle: {output}; files: {len(manifest_lines)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mineru-models", required=True, help="PDF-Extract-Kit snapshot root")
    parser.add_argument("--vietocr-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-wheels", action="store_true", help="development only; output cannot install offline")
    parser.add_argument("--seed-wheels", help="reuse trusted, already downloaded wheels")
    parser.add_argument("--offline-wheels", action="store_true", help="verify a complete seeded wheelhouse without network")
    parser.add_argument("--tar", action="store_true", help="also create .tar.gz transfer archive")
    parser.add_argument("--refresh-code", action="store_true", help="refresh a previously generated bundle's code/docs; preserve venv and local data")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
