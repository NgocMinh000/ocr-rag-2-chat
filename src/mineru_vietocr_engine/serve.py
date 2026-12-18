"""Launch the document-serving API and its resident GPU worker (Linux only)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", default=os.getenv("OCR_ENGINE_BUNDLE", "."))
    parser.add_argument("--data-dir", default=os.getenv("OCR_ENGINE_DATA", "./var/engine-data"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--server-files", action="append", metavar="DIR", default=None,
                        help="Allow the web UI to browse and OCR files under DIR on this server (repeatable). "
                             "Overrides OCR_ENGINE_SERVER_FILE_ROOTS.")
    parser.add_argument("--auto-rotate", choices=("on", "off"), default=None,
                        help="Detect and fix pages turned 90/180/270 degrees before OCR (default on; jobs may override). "
                             "Overrides OCR_ENGINE_AUTO_ROTATE.")
    parser.add_argument("--dewarp", choices=("on", "off"), default=None,
                        help="Flatten curved page photos after auto-rotate, before OCR (default on; jobs may override). "
                             "Overrides OCR_ENGINE_DEWARP.")
    parser.add_argument("--search", choices=("on", "off"), default=None,
                        help="Serve POST /v1/search from this process (BGE-M3 on CPU, ~2.2 GB RAM); off when the qa "
                             "service does retrieval. Overrides OCR_ENGINE_SEARCH.")
    args = parser.parse_args(argv)
    os.umask(0o077)
    os.environ["OCR_ENGINE_BUNDLE"] = str(Path(args.bundle_root).resolve())
    os.environ["OCR_ENGINE_DATA"] = str(Path(args.data_dir).resolve())
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.server_files is not None:
        os.environ["OCR_ENGINE_SERVER_FILE_ROOTS"] = os.pathsep.join(str(Path(d).expanduser().resolve()) for d in args.server_files)
    if args.auto_rotate is not None:
        os.environ["OCR_ENGINE_AUTO_ROTATE"] = args.auto_rotate
    if args.dewarp is not None:
        os.environ["OCR_ENGINE_DEWARP"] = args.dewarp
    if args.search is not None:
        os.environ["OCR_ENGINE_SEARCH"] = args.search
    from .settings import Settings
    settings = Settings.from_env()
    import uvicorn
    from .server import create_app
    # Multiple API processes/reload could spawn multiple GPU workers. Intentionally fixed to one.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, workers=1, proxy_headers=False,
                timeout_keep_alive=5, limit_concurrency=64, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
