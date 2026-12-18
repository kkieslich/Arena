"""Tests for remote 3DGS viewing through `arena status serve`: the /view relay (HTTP and websocket), the on-demand
viewer's start rules, the idle stop and the links."""

import base64
import pathlib
import socket
import socketserver
import threading
import time
from collections.abc import Iterator

import pytest

from arena_cli.status import viser
from arena_cli.status.record import Store
from arena_cli.status.samplers import splat
from arena_cli.status.serve import Auth, UnixHTTPServer, make_handler

AUTH = "Basic " + base64.b64encode(b"kolja:secret").decode()


class _Viser(socketserver.ThreadingTCPServer):
    """A stand-in for viser: answers GET with a page, upgrades websockets and echoes them; remembers each request."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, str]]] = []
        super().__init__(("127.0.0.1", 0), _ViserHandler)


class _ViserHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        f = self.request.makefile("rb")
        line = f.readline().decode().strip()
        headers = {}
        while ln := f.readline().decode().strip():
            k, _, v = ln.partition(":")
            headers[k.strip().lower()] = v.strip()
        self.server.seen.append((line, headers))  # pyright: ignore[reportAttributeAccessIssue]
        if headers.get("upgrade", "").lower() == "websocket":
            self.request.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
            while b := f.read1(65536):
                self.request.sendall(b)
        else:
            body = b"<html>viser</html>"
            self.request.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))


@pytest.fixture
def upstream() -> Iterator[_Viser]:
    srv = _Viser()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def served(tmp_path: pathlib.Path) -> Iterator[str]:
    import bcrypt

    auth_file = tmp_path / "auth"
    auth_file.write_text("kolja:" + bcrypt.hashpw(b"secret", bcrypt.gensalt(4)).decode() + "\n")
    sock = str(tmp_path / "s.sock")
    server = UnixHTTPServer(sock, make_handler(Store(str(tmp_path / "status")), Auth(str(auth_file)), str(tmp_path)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield sock
    server.shutdown()
    server.server_close()


def _raw(sock: str, request: str) -> tuple[socket.socket, bytes]:
    """Send a raw request; returns the open socket and everything up to the end of the response headers."""
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(5)
    s.connect(sock)
    s.sendall(request.encode())
    head = b""
    while b"\r\n\r\n" not in head:
        b = s.recv(1)
        if not b:
            break
        head += b
    return s, head


def _get(sock: str, path: str, auth: bool = True) -> tuple[int, bytes, bytes]:
    s, head = _raw(sock, f"GET {path} HTTP/1.1\r\nHost: fleet\r\n" + (f"Authorization: {AUTH}\r\n" if auth else "") + "\r\n")
    body = b""
    while b := s.recv(65536):
        body += b
    s.close()
    return int(head.split()[1]), head, body


def test_view_relays_http_without_credentials(served: str, upstream: _Viser, monkeypatch: pytest.MonkeyPatch) -> None:
    port = upstream.server_address[1]
    monkeypatch.setattr(viser, "target", lambda run: ("live", port) if run == "r1" else None)
    monkeypatch.setattr(viser, "answers", lambda port: True)
    assert _get(served, "/view/r1/", auth=False)[0] == 401
    code, _, body = _get(served, "/view/r1/")
    assert code == 200 and body == b"<html>viser</html>"
    line, headers = upstream.seen[-1]
    assert line == "GET / HTTP/1.1" and headers["host"] == f"127.0.0.1:{port}" and "authorization" not in headers
    assert headers["connection"] == "close"
    assert _get(served, "/view/r1/assets/x.js?v=2")[0] == 200 and upstream.seen[-1][0] == "GET /assets/x.js?v=2 HTTP/1.1"
    code, head, _ = _get(served, "/view/r1")
    assert code == 301 and b"Location: r1/" in head
    assert _get(served, "/view/..%2fx/")[0] == 404 and _get(served, "/view/.hidden/")[0] == 404


def test_view_relays_the_websocket_on_the_bare_path(served: str, upstream: _Viser, monkeypatch: pytest.MonkeyPatch) -> None:
    # the viser client opens its websocket on the page url without the trailing slash
    port = upstream.server_address[1]
    monkeypatch.setattr(viser, "target", lambda run: ("viewer", port))
    monkeypatch.setattr(viser, "CLIENTS", viser.Clients())
    req = f"GET /view/r1 HTTP/1.1\r\nHost: fleet\r\nAuthorization: {AUTH}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    s, head = _raw(served, req)
    assert head.startswith(b"HTTP/1.1 101")
    line, headers = upstream.seen[-1]
    assert line == "GET / HTTP/1.1" and headers["upgrade"] == "websocket" and headers["connection"] == "Upgrade"
    assert headers["sec-websocket-key"] == "dGhlIHNhbXBsZSBub25jZQ==" and "authorization" not in headers
    s.sendall(b"frame bytes")
    got = b""
    while len(got) < 11:
        got += s.recv(64)
    assert got == b"frame bytes"
    assert viser.CLIENTS.watching("r1", time.time()) == 1
    assert viser.CLIENTS.idle_for("r1", time.time(), 0) == 0.0
    s.close()
    deadline = time.time() + 5
    while viser.CLIENTS.conns and time.time() < deadline:
        time.sleep(0.05)
    assert not viser.CLIENTS.conns and viser.CLIENTS.watching("r1", time.time()) == 0


def test_view_starts_a_viewer_or_says_why_not(served: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(viser, "target", lambda run: None)
    monkeypatch.setattr(viser, "finished", lambda run: True)
    monkeypatch.setattr(viser, "ensure_viewer", lambda run, finished: ("starting", ""))
    code, _, body = _get(served, "/view/r1/")
    assert code == 200 and b"Starting the viewer" in body and b'http-equiv="refresh"' in body
    monkeypatch.setattr(viser, "ensure_viewer", lambda run, finished: ("busy", "2 trainings are using the GPU"))
    code, _, body = _get(served, "/view/r1/")
    assert code == 503 and b"2 trainings are using the GPU" in body and b"refresh" not in body
    assert _get(served, "/view/r1/assets/x.js")[0] == 404  # only the page starts a viewer


def _fake_podman(monkeypatch: pytest.MonkeyPatch, names: set[str], ports: dict[str, int] | None = None) -> list[str]:
    """podman with these containers running; returns the podman calls made."""
    calls: list[str] = []
    monkeypatch.setattr(viser, "containers", lambda: set(names))
    monkeypatch.setattr(viser, "port_of", lambda c: (ports or {}).get(c))
    monkeypatch.setattr(viser, "_podman", lambda *a, **k: calls.append(" ".join(a)) or "")
    return calls


def test_newest_request_wins_but_not_beside_two_trainings(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "started"
    cmd = tmp_path / "view_run.sh"
    cmd.write_text(f'#!/bin/sh\necho "$@" >> {log}\n')
    cmd.chmod(0o755)
    monkeypatch.setattr(viser, "VIEW_CMD", str(cmd))
    assert viser.ensure_viewer("r1", finished=False)[0] == "none"
    calls = _fake_podman(monkeypatch, {"kki_view_r2", "kki_exp_a", "great_napier"})
    assert viser.ensure_viewer("r1", finished=True) == ("starting", "")  # the open viewer of r2 makes way
    assert calls == ["stop -t 5 kki_view_r2"] and log.read_text() == "r1\n"
    calls = _fake_podman(monkeypatch, {"kki_view_r2", "kki_exp_a", "kki_exp_b"})
    state, msg = viser.ensure_viewer("r1", finished=True)
    assert state == "busy" and "2 trainings" in msg and calls == []  # the GPU is full: nothing stopped or started
    assert log.read_text() == "r1\n"
    _fake_podman(monkeypatch, {"kki_view_r1"}, {"kki_view_r1": 41000})
    assert viser.ensure_viewer("r1", finished=True)[0] == "ready"
    assert log.read_text() == "r1\n"
    cmd.write_text("#!/bin/sh\necho no checkpoint >&2\nexit 1\n")
    _fake_podman(monkeypatch, set())
    state, msg = viser.ensure_viewer("r1", finished=True)
    assert state == "none" and "no checkpoint" in msg


def test_idle_viewers_stop_and_watched_or_new_ones_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    now = time.time()
    clients = viser.Clients()
    monkeypatch.setattr(viser, "CLIENTS", clients)
    monkeypatch.setattr(viser, "IDLE_STOP_S", 120.0)
    calls = _fake_podman(monkeypatch, set())
    starts = {"old": now - 1000, "watched": now - 5000, "restarted": now - 10, "dropped": now - 1000}
    monkeypatch.setattr(viser, "viewer_starts", lambda: starts)
    clients.touch(clients.enter("watched"))
    clients.last["restarted"] = now - 5000  # an earlier viewer of the run was left long ago; this one just started
    dropped = clients.enter("dropped")  # a phone closed the tab without closing the socket: no pong since
    clients.conns[dropped] = ("dropped", now - 200)
    clients.last["dropped"] = now - 200
    assert clients.watching("dropped", now) == 0 and clients.watching("watched", now) == 1
    assert sorted(viser.reap(now)) == ["dropped", "old"]
    assert sorted(calls) == ["stop -t 10 kki_view_dropped", "stop -t 10 kki_view_old"]
    clients.conns[dropped] = ("dropped", now - 20)  # silent for less than STALE_S: still there
    assert clients.watching("dropped", now) == 1


def test_running_trainings_get_a_live_link(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPLAT_ROOT", str(tmp_path))
    monkeypatch.setattr(splat, "ROOT", str(tmp_path))
    assert splat.view_links("r1", live=True) == [{"label": "View live", "href": "view/r1/"}]
    assert splat.view_links("r1") is None
    (tmp_path / "runs" / "exp" / "r1" / "scene-1").mkdir(parents=True)
    (tmp_path / "runs" / "exp" / "r1" / "scene-1" / "ckpt_last.pt").write_bytes(b"")
    assert splat.view_links("r1") == [{"label": "Exact view (GPU)", "href": "view/r1/"}]
