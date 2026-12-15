#!/usr/bin/env python3
"""Generate the engine's offline OpenAPI contract without loading any models."""
import argparse
import json
import tempfile
from pathlib import Path

from mineru_vietocr_engine.server import create_app
from mineru_vietocr_engine.settings import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        app = create_app(Settings(root, root / "data"), supervise=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
