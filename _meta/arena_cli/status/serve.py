"""`arena status serve`: samples this host on a timer and serves the page plus /api/status.

Listens on a unix socket (`--listen unix:PATH`, the socket is chmod 600) or a loopback TCP port. Every request needs
HTTP basic auth checked against `--auth-file` (lines `user:bcrypt-hash`, the format Caddy's basic_auth uses), so the
service never answers without credentials, whatever forwards to it. `--no-auth` is for local development only.
"""

from __future__ import annotations

import base64
import importlib
import json
import os
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from arena_cli.status.record import Store, host_name
from arena_cli.status.samplers import run_profile

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
MAX_CACHED = 16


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


def make_handler(store: Store, auth: Auth) -> type[BaseHTTPRequestHandler]:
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
                "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
                **(extra or {}),
            }.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:
            if not auth.allows(self.headers.get("Authorization")):
                return self._send(401, b"", "text/plain", {"WWW-Authenticate": 'Basic realm="arena"'})
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                return self._send(200, json.dumps(snapshot(store), separators=(",", ":")).encode(), "application/json")
            if path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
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


def serve(listen: str, store: Store, auth: Auth, profile: str | None, interval: float) -> None:
    if not auth.enabled and not listen.startswith("unix:") and not listen.startswith("127.0.0.1:"):
        raise SystemExit("refusing to serve without auth on a non-loopback address")
    handler = make_handler(store, auth)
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
    print(f"arena status: serving {listen} (auth {'on' if auth.enabled else 'OFF'}, profile {profile or '-'})", flush=True)
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
