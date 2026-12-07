#!/usr/bin/env python3
"""Run copied source tests with an existing dev interpreter; no GPU/web startup."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="Development Python with pytest and engine dependencies")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tests = ["tests/test_engine_server.py", "tests/test_portable_engine.py", "tests/test_web_demo.py", "tests/test_orientation.py", "tests/test_dewarp.py",
             "tests/test_vietocr_recognizer.py", "tests/test_benchmark_vietocr.py"]
    command = [args.python, "-m", "pytest", "-p", "no:cacheprovider", *tests]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=root / "source/mineru-vietocr", env=environment,
                                capture_output=True, text=True, timeout=180)
        log = result.stdout + result.stderr
        status, code = ("passed" if result.returncode == 0 else "failed"), result.returncode
    except subprocess.TimeoutExpired as exc:
        log = f"Timed out after {exc.timeout}s\n"
        status, code = "timeout", 124
    report = {"status": status, "returncode": code, "elapsed_seconds": round(time.monotonic()-started, 3),
              "test_files": tests, "log": "unit-tests.txt", "gpu_ocr_exercised": False,
              "fresh_offline_install": False, "web_started": False}
    verification = root / "verification"
    verification.mkdir(exist_ok=True)
    (verification / "unit-tests.txt").write_text(log, encoding="utf-8")
    (verification / "unit-tests.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(log)
    print(json.dumps(report, indent=2))
    raise SystemExit(code)
