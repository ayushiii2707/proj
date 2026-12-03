"""Serve the dashboard and checkpoint-free arcade replay from a clean checkout.

This is intentionally separate from ``scripts/serve.py``: the latter runs the
real MuJoCo simulator and needs checkpoints; this one serves only committed
HTML, videos, logs, and replay data.
"""
from __future__ import annotations

import argparse
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=os.path.join(ROOT, "dashboard"), **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve LangBridge's evidence-backed replay site")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"LangBridge replay: http://localhost:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
