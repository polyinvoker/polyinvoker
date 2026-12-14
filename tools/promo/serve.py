#!/usr/bin/env python3
"""Local static server + PNG/GIF sink for the PolyInvoker promo render studio.

Serves the repository root (so the studio can fetch baked `.glb` files and the shared
`examples/threejs/lib` helpers), maps `/node_modules/` to a vendor directory containing
`three` and `gifenc`, and accepts `POST /save?name=<file>` uploads from `studio.html`,
writing them into the output directory.

Loopback-only by design. Standard library only.

    python3 tools/promo/serve.py --vendor /path/with/node_modules --out docs/images --port 8765
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import re
import sys
import urllib.parse

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MAX_UPLOAD = 32 * 1024 * 1024
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,80}\.(png|gif|webp)$")


class PromoHandler(http.server.SimpleHTTPRequestHandler):
    vendor_dir = ""
    out_dir = ""

    def translate_path(self, path: str) -> str:
        parsed = urllib.parse.urlparse(path).path
        if parsed.startswith("/node_modules/"):
            rel = parsed[len("/node_modules/"):]
            full = os.path.realpath(os.path.join(self.vendor_dir, "node_modules", rel))
            if not full.startswith(os.path.realpath(self.vendor_dir)):
                return os.path.join(REPO_ROOT, "__denied__")
            return full
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/save":
            self.send_error(404)
            return
        name = urllib.parse.parse_qs(parsed.query).get("name", [""])[0]
        if not SAFE_NAME.match(name):
            self.send_error(400, "invalid file name")
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > MAX_UPLOAD:
            self.send_error(413, "bad length")
            return
        data = self.rfile.read(length)
        os.makedirs(self.out_dir, exist_ok=True)
        dest = os.path.join(self.out_dir, name)
        with open(dest, "wb") as f:
            f.write(data)
        sys.stderr.write(f"[promo] saved {dest} ({len(data)} bytes)\n")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def log_message(self, fmt: str, *args) -> None:  # keep console quiet except saves/errors
        if args and isinstance(args[1], str) and args[1].startswith(("4", "5")):
            super().log_message(fmt, *args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vendor", required=True, help="directory containing node_modules/three and node_modules/gifenc")
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "out", "promo", "renders"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    PromoHandler.vendor_dir = os.path.abspath(args.vendor)
    PromoHandler.out_dir = os.path.abspath(args.out)
    handler = functools.partial(PromoHandler, directory=REPO_ROOT)
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"PolyInvoker promo studio: http://127.0.0.1:{args.port}/tools/promo/studio.html", flush=True)
        print(f"  renders -> {PromoHandler.out_dir}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
