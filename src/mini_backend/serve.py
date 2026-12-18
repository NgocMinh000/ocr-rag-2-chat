"""Chạy mini_backend: python -m mini_backend.serve [--host 127.0.0.1] [--port 8781]."""
from __future__ import annotations

from service_common import run, serve_parser
from service_contracts import DEFAULT_PORTS


def main(argv=None) -> int:
    args = serve_parser(__doc__, DEFAULT_PORTS["backend"]).parse_args(argv)
    from .app import create_app
    from .settings import Settings
    run(create_app(Settings.from_env()), args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
