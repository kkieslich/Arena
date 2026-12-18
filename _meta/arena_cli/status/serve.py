"""`arena status serve`: samples this host on a timer and serves the page plus /api/status.

Also serves the 3DGS viewers: /splat/<run>/ (page), /splat/<run>/scene.sog (the compressed scene, splatview.py) and
/vendor/<viewer>/<file> (the viewer's own files, fetched once and pinned by hash); /view/<run>/ relays to the run's viser
server, live or started on demand (viser.py).

Listens on a unix socket (`--listen unix:PATH`, the socket is chmod 600) or a loopback TCP port. Every request needs
HTTP basic auth checked against `--auth-file` (lines `user:bcrypt-hash`, the format Caddy's basic_auth uses), so the
service never answers without credentials, whatever forwards to it. `--no-auth` is for local development only.
"""

from __future__ import annotations

import base64
import importlib
import json
import os
import re
import shutil
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from arena_cli.status import splatview, viser
from arena_cli.status.record import Store, host_name
from arena_cli.status.samplers import run_profile

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
MAX_CACHED = 16
CSP_PAGE = "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'"
# the viewer: its module from /vendor, workers from blob: URLs, wasm decoders, WebGL/WebGPU textures from blobs
CSP_VIEWER = "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' data: blob:; font-src 'self' data:; frame-ancestors 'none'"
SPLAT_PATH = re.compile(r"^/splat/([^/]+)(/(?:scene\.sog)?)?$")
VENDOR_PATH = re.compile(r"^/vendor/([^/]+)/([^/]+)$")
VIEW_PATH = re.compile(r"^/view/([^/]+)(/.*)?$")


class Auth:
    def __init__(self, path: str | None) -> None:
        self.users: dict[str, bytes] = {}
        self.ok: set[str] = set()
        self.lock = threading.Lock()
        if path is None:
            return
        self._check = importlib.import_module("bcrypt").checkpw  # optional dependency, only needed with auth on
        with open(path) as f:
            for ln in f:
                if ":" in ln and not ln.lstrip().startswith("#"):
                    user, h = ln.strip().split(":", 1)
                    self.users[user] = h.encode()
        if not self.users:
            raise SystemExit(f"{path}: no user:hash line")

    @property
    def enabled(self) -> bool:
        return bool(self.users)

    def allows(self, header: str | None) -> bool:
        if not self.enabled:
            return True
        if not header or not header.startswith("Basic "):
            return False
        with self.lock:
            if header in self.ok:
                return True
        try:
            user, pw = base64.b64decode(header[6:], validate=True).decode().split(":", 1)
        except ValueError:
            return False
        h = self.users.get(user)
        if h is None or not self._check(pw.encode(), h):
            return False
        with self.lock:
            if len(self.ok) >= MAX_CACHED:
                self.ok.clear()
            self.ok.add(header)
        return True


def snapshot(store: Store) -> dict[str, Any]:
    recs = store.merged()
    hosts: dict[str, float] = {}
    for r in recs:
        h = r.get("host", "?")
        hosts[h] = max(hosts.get(h, 0.0), float(r.get("updated", 0)))
    return {"v": 1, "now": time.time(), "served_by": host_name(), "hosts": hosts, "records": recs}


def make_handler(store: Store, auth: Auth, vendor_root: str | None = None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "arena-status"
        sys_version = ""

        def address_string(self) -> str:
            return "local"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            for k, v in {
                "Content-Type": ctype,
                "Content-Length": str(len(body)),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Robots-Tag": "noindex",
                "Content-Security-Policy": CSP_PAGE,
                **(extra or {}),
            }.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_file(self, path: str, ctype: str, cache: str) -> None:
            """Stream a large file (the compressed scene, the viewer bundle) without holding it in memory."""
            try:
                f = open(path, "rb")  # noqa: SIM115 - closed below
            except OSError:
                return self._send(404, b"not found", "text/plain")
            with f:
                size = os.fstat(f.fileno()).st_size
                self.send_response(200)
                for k, v in {"Content-Type": ctype, "Content-Length": str(size), "Cache-Control": cache, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex"}.items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    try:
                        shutil.copyfileobj(f, self.wfile, 1 << 20)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
            return None

        def _splat(self, run: str, rest: str | None) -> None:
            meta = splatview.ready(run)
            if meta is None:
                return self._send(404, b"no viewer copy of this run yet (arena status splat-view prepare RUN)", "text/plain")
            if not rest:
                return self._send(301, b"", "text/plain", {"Location": f"{run}/"})
            if rest == "/":
                return self._send(200, splatview.page(run, meta), "text/html; charset=utf-8", {"Content-Security-Policy": CSP_VIEWER})
            # the url carries ?v=<source mtime>, so a new conversion gets a new url and the browser may keep this one
            return self._send_file(os.path.join(meta["scene"], "viewer", splatview.OUT), "application/octet-stream", "private, max-age=604800")

        def _view(self, run: str, rest: str | None, query: str) -> None:
            if not viser.RUN_NAME.match(run):
                return self._send(404, b"not found", "text/plain")
            ws = self.headers.get("Upgrade", "").lower() == "websocket"
            if not rest and not ws:
                return self._send(301, b"", "text/plain", {"Location": f"{run}/"})
            rest = rest or "/"  # the viser client opens its websocket on the page url without the trailing slash
            tgt = viser.target(run)
            page = rest == "/" and not ws
            if page and (tgt is None or (tgt[0] == "viewer" and not viser.answers(tgt[1]))):
                state, msg = viser.ensure_viewer(run, viser.finished(run))
                if state != "ready" or (tgt := viser.target(run)) is None or not viser.answers(tgt[1]):
                    return self._send(200 if state in ("starting", "ready") else 503, viser.waiting_page(run, "starting" if state == "ready" else state, msg), "text/html; charset=utf-8")
            if tgt is None:
                return self._send(404, b"no viewer running for this run", "text/plain")
            return viser.relay(self, run, tgt[1], rest + (f"?{query}" if query else ""))

        def do_GET(self) -> None:
            if not auth.allows(self.headers.get("Authorization")):
                return self._send(401, b"", "text/plain", {"WWW-Authenticate": 'Basic realm="arena"'})
            path, _, query = self.path.partition("?")
            if path == "/api/status":
                return self._send(200, json.dumps(snapshot(store), separators=(",", ":")).encode(), "application/json")
            if path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            m = SPLAT_PATH.match(path)
            if m:
                return self._splat(m.group(1), m.group(2))
            m = VIEW_PATH.match(path)
            if m:
                return self._view(m.group(1), m.group(2), query)
            m = VENDOR_PATH.match(path)
            if m and m.group(1) == splatview.VIEWER_DIR and m.group(2) in splatview.VIEWER_FILES:
                d = vendor_root or splatview.viewer_dir()
                return self._send_file(os.path.join(d, m.group(2)), splatview.VIEWER_FILES[m.group(2)], "private, max-age=31536000, immutable")
            return self._send(404, b"not found", "text/plain")

        def do_HEAD(self) -> None:
            self.do_GET()

    return Handler


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def _sampler_loop(profile: str, store: Store, interval: float, stop: threading.Event) -> None:
    ctx: dict[str, Any] = {"profile": profile}
    while not stop.is_set():
        t0 = time.time()
        try:
            run_profile(profile, store, ctx=ctx)
            store.prune()
        except Exception as e:  # noqa: BLE001 - keep serving whatever the store holds
            print(f"arena status: sampling failed: {e}", file=sys.stderr, flush=True)
        stop.wait(max(1.0, interval - (time.time() - t0)))


def _reaper(stop: threading.Event) -> None:
    while not stop.wait(15):
        try:
            for run in viser.reap():
                print(f"arena status: stopped the idle viewer of {run}", flush=True)
        except Exception as e:  # noqa: BLE001 - the page must keep serving
            print(f"arena status: viewer reaper failed: {e}", file=sys.stderr, flush=True)


def serve(listen: str, store: Store, auth: Auth, profile: str | None, interval: float, vendor_root: str | None = None) -> None:
    if not auth.enabled and not listen.startswith("unix:") and not listen.startswith("127.0.0.1:"):
        raise SystemExit("refusing to serve without auth on a non-loopback address")
    handler = make_handler(store, auth, vendor_root)
    if listen.startswith("unix:"):
        path = listen[5:]
        os.makedirs(os.path.dirname(path) or ".", mode=0o700, exist_ok=True)
        probe = socket.socket(socket.AF_UNIX)
        try:
            probe.connect(path)
            raise SystemExit(f"{path}: another server is listening")
        except (FileNotFoundError, ConnectionRefusedError):
            if os.path.exists(path):
                os.unlink(path)
        finally:
            probe.close()
        old = os.umask(0o177)
        try:
            server: socketserver.BaseServer = UnixHTTPServer(path, handler)
        finally:
            os.umask(old)
    else:
        host, port = listen.rsplit(":", 1)
        server = ThreadingHTTPServer((host, int(port)), handler)
    stop = threading.Event()
    if profile:
        threading.Thread(target=_sampler_loop, args=(profile, store, interval, stop), daemon=True).start()
    threading.Thread(target=_reaper, args=(stop,), daemon=True).start()
    print(f"arena status: serving {listen} (auth {'on' if auth.enabled else 'OFF'}, profile {profile or '-'})", flush=True)
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
