"""Remote 3DGS viewing through `serve`: /view/<run>/ relays HTTP and the websocket to the run's viser server on this host.

Every 3DGRUT training container (`kki_exp_<run>`) runs viser (`with_viser_gui=True`) and publishes it on a loopback port,
so a running training is viewable live: viser renders on the host's GPU and streams frames; the browser downloads no
splats. viser serves its single-file page relative to its root and accepts the websocket on any path, so `serve` strips
the `/view/<run>` prefix and splices the two sockets: nothing about viser changes, and whatever forwards to `serve`
(a plain port forward on the VPS) only needs to pass websockets through.

A finished run has no viser; `ensure_viewer` starts one on demand (the splat pipeline's `grut/view_run.sh`, GPU 1, refused
while two trainings use it). There is one user, so the newest request wins: opening another run stops the open viewer.
`reap` stops a viewer 2 min after its last client. A client counts as gone once its websocket has been silent for
STALE_S: viser pings every 20 s and a browser answers, but a phone that drops a tab often never closes the socket.
"""

from __future__ import annotations

import io
import os
import re
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler

RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
VISER_PORT = "8080/tcp"
HOP_BY_HOP = {"authorization", "connection", "keep-alive", "proxy-authorization", "proxy-connection", "te", "trailer", "transfer-encoding", "host"}
# the splat pipeline's viewer launcher (scancapture grut/view_run.sh) in its deployed main copy
VIEW_CMD = os.environ.get("ARENA_SPLAT_VIEW_CMD", "/data/apptainer_cache/kki/splat/tools_main/grut/view_run.sh")
VIEW_PREFIX = "kki_view_"
TRAIN_PREFIX = "kki_exp_"
IDLE_STOP_S = float(os.environ.get("ARENA_SPLAT_VIEW_IDLE_S", "120"))
STALE_S = 35.0  # viser (websockets) pings every 20 s; a live browser's pong arrives well within this
MAX_TRAININGS_FOR_VIEW = 2


class Clients:
    """Websocket relays per run and when the browser last sent anything, so a viewer can be stopped once nobody
    watches."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.conns: dict[int, tuple[str, float]] = {}  # relay id -> (run, last bytes from the browser)
        self.last: dict[str, float] = {}  # run -> last sign of any client
        self._next = 0

    def enter(self, run: str) -> int:
        with self.lock:
            self._next += 1
            self.conns[self._next] = (run, time.time())
            self.last[run] = time.time()
            return self._next

    def touch(self, conn: int) -> None:
        with self.lock:
            if conn in self.conns:
                run = self.conns[conn][0]
                self.conns[conn] = (run, time.time())
                self.last[run] = time.time()

    def leave(self, conn: int) -> None:
        with self.lock:
            run, _ = self.conns.pop(conn, ("", 0.0))
            if run:
                self.last[run] = time.time()

    def watching(self, run: str, now: float) -> int:
        """Clients of the run that are not silent for STALE_S."""
        with self.lock:
            return sum(1 for r, t in self.conns.values() if r == run and now - t < STALE_S)

    def idle_for(self, run: str, now: float, started: float) -> float:
        """Seconds since the run's last live client, counted from the viewer's start at the earliest (a new viewer must
        not inherit an earlier one's idle time)."""
        if self.watching(run, now):
            return 0.0
        with self.lock:
            return now - max(self.last.get(run, started), started)


CLIENTS = Clients()


def _podman(*args: str, timeout: float = 20) -> str | None:
    try:
        r = subprocess.run(["podman", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def containers() -> set[str]:
    return set((_podman("ps", "--format", "{{.Names}}") or "").split())


def port_of(container: str) -> int | None:
    """The loopback port a container publishes viser on (`podman port`, never a guess)."""
    out = _podman("port", container, VISER_PORT) or ""
    for ln in out.splitlines():
        host, _, port = ln.strip().rpartition(":")
        if host in ("127.0.0.1", "0.0.0.0", "") and port.isdigit():
            return int(port)
    return None


def target(run: str) -> tuple[str, int] | None:
    """(kind, port) of the viser to relay to: the live training first, then an on-demand viewer."""
    if not RUN_NAME.match(run):
        return None
    names = containers()
    for kind, name in (("live", TRAIN_PREFIX + run), ("viewer", VIEW_PREFIX + run)):
        if name in names and (port := port_of(name)):
            return kind, port
    return None


def answers(port: int) -> bool:
    """Whether viser serves its page yet (a published port accepts connections before the server inside is up)."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
            s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            return s.recv(12).startswith(b"HTTP/1.1 200")
    except OSError:
        return False


def finished(run: str) -> bool:
    """Whether the run left a final checkpoint to view."""
    root = os.environ.get("SPLAT_ROOT", "/data/apptainer_cache/kki/splat")
    return RUN_NAME.match(run) is not None and any(os.path.exists(os.path.join(d, "ckpt_last.pt")) for d in _scenes(root, run))


def _scenes(root: str, run: str) -> list[str]:
    base = os.path.join(root, "runs", "exp", run)
    try:
        return [os.path.join(base, d) for d in os.listdir(base) if d.startswith("scene-")]
    except OSError:
        return []


# --- relaying ---------------------------------------------------------------------------------------------------------


def _pipe(src: socket.socket | io.BufferedIOBase, dst: socket.socket, seen: Callable[[], None] | None = None) -> None:
    """Copy until EOF; src is a socket or the handler's buffered reader (it may hold bytes already read). `seen` is
    called for every chunk."""
    read = src.read1 if isinstance(src, io.BufferedIOBase) else src.recv
    try:
        while True:
            b = read(65536)
            if not b:
                break
            if seen:
                seen()
            dst.sendall(b)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def relay(handler: BaseHTTPRequestHandler, run: str, port: int, path: str) -> None:
    """Send the handler's request to 127.0.0.1:port under `path` and splice both directions until they close.

    The browser's credentials stay here (Authorization is dropped); a plain request asks for `Connection: close`, a
    websocket upgrade keeps its own headers, and its relay counts as a watching client of the run."""
    ws = handler.headers.get("Upgrade", "").lower() == "websocket"
    try:
        up = socket.create_connection(("127.0.0.1", port), timeout=5)
    except OSError:
        handler.send_error(502, "viewer not answering")
        return
    up.settimeout(None)
    lines = [f"{handler.command} {path} HTTP/1.1", f"Host: 127.0.0.1:{port}"]
    for k, v in handler.headers.items():
        if k.lower() not in HOP_BY_HOP and not (ws is False and k.lower() == "upgrade"):
            lines.append(f"{k}: {v}")
    lines.append("Connection: Upgrade" if ws else "Connection: close")
    handler.close_connection = True
    conn = CLIENTS.enter(run) if ws else 0
    try:
        up.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
        t = None
        if ws:  # only a websocket sends after its request; GET has no body
            t = threading.Thread(target=_pipe, args=(handler.rfile, up, lambda: CLIENTS.touch(conn)), daemon=True)  # pyright: ignore[reportArgumentType]
            t.start()
        _pipe(up, handler.connection)
        if t:  # viser closed: stop reading the browser too
            try:
                handler.connection.shutdown(socket.SHUT_RD)
            except OSError:
                pass
            t.join(timeout=5)
    finally:
        if ws:
            CLIENTS.leave(conn)
        up.close()


# --- on-demand viewers for finished runs ------------------------------------------------------------------------------


def trainings(names: set[str]) -> list[str]:
    return sorted(n[len(TRAIN_PREFIX) :] for n in names if n.startswith(TRAIN_PREFIX))


def viewers(names: set[str]) -> list[str]:
    return sorted(n[len(VIEW_PREFIX) :] for n in names if n.startswith(VIEW_PREFIX))


def viewer_starts() -> dict[str, float]:
    """Running on-demand viewers and when each started (unix time)."""
    out = {}
    for ln in (_podman("ps", "--filter", f"name=^{VIEW_PREFIX}", "--format", "{{.Names}} {{.StartedAt}}") or "").splitlines():
        name, _, started = ln.partition(" ")
        if name.startswith(VIEW_PREFIX) and started.strip().isdigit():
            out[name[len(VIEW_PREFIX) :]] = float(started)
    return out


_start_lock = threading.Lock()


def ensure_viewer(run: str, finished: bool) -> tuple[str, str]:
    """Start the on-demand viewer for a finished run if the GPU allows, stopping any other one (the newest request
    wins); (state, message) with state in `ready`, `starting`, `busy`, `none`."""
    if not finished or not RUN_NAME.match(run):
        return "none", "no finished checkpoint for this run"
    with _start_lock:  # one check-stop-start at a time, so two requests cannot both start a viewer
        names = containers()
        if (VIEW_PREFIX + run) in names:
            return ("ready", "") if port_of(VIEW_PREFIX + run) else ("starting", "")
        if len(trainings(names)) >= MAX_TRAININGS_FOR_VIEW:
            return "busy", f"{len(trainings(names))} trainings are using the GPU; try again when one has finished"
        for other in viewers(names):
            _podman("stop", "-t", "5", VIEW_PREFIX + other, timeout=60)
        try:
            r = subprocess.run([VIEW_CMD, run], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return "none", f"could not start the viewer: {e}"
        if r.returncode:
            return "none", f"could not start the viewer: {(r.stderr or r.stdout).strip()[-300:]}"
        return "starting", ""


def reap(now: float | None = None) -> list[str]:
    """Stop on-demand viewers nobody has watched for IDLE_STOP_S; returns the stopped runs."""
    now = now or time.time()
    stopped = []
    for run, started in viewer_starts().items():
        if CLIENTS.idle_for(run, now, started) >= IDLE_STOP_S:
            _podman("stop", "-t", "10", VIEW_PREFIX + run, timeout=60)
            stopped.append(run)
    return stopped


def waiting_page(run: str, state: str, message: str) -> bytes:
    """Shown while a viewer starts (reloads itself) or when it cannot start."""
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    head = {"starting": "Starting the viewer…", "busy": "Viewer busy", "none": "No viewer"}.get(state, state)
    refresh = '<meta http-equiv="refresh" content="5">' if state == "starting" else ""
    body = "Loading the checkpoint on the GPU takes about a minute; this page reloads by itself." if state == "starting" else esc(message)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">{refresh}<title>{esc(run)} · viewer</title>
<style>body{{font:15px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;padding:16px;background:#0f1215;color:#e6e9ed}}
a{{color:#9cc2ff}}</style></head><body><p><a href="../../">&#8592; status</a></p><h3>{esc(head)}</h3><p>{esc(run)}</p><p>{body}</p></body></html>""".encode()
