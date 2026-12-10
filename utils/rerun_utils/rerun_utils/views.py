"""Rerun bridge processes per (domain_id, env_id): launch argv, shared state files and viewer URL."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import signal
import socket
import subprocess
import time
import urllib.parse
from pathlib import Path

try:
    from arena_bringup.viz_backends import rerun_launch_argv
except ImportError:

    def rerun_launch_argv(ns: str, web_port: int, grpc_port: int, extras: list[str] | None = None) -> list[str]:
        return [
            "ros2",
            "launch",
            "rerun_utils",
            "rerun_bridge.launch.py",
            f"ns:={ns}",
            f"web_port:={web_port}",
            f"grpc_port:={grpc_port}",
            *(extras or []),
        ]


LOOPBACK = "127.0.0.1"
START_TIMEOUT_S = 60.0
#: An on-demand view ends this long after its last viewer left (or after the start when none came): the bridge's
#: `idle_timeout_s`. Long enough to load the web viewer over a slow tunnel and to survive a reload.
IDLE_TIMEOUT_S = 60.0
STATE_ROOT = Path("/tmp/arena-viz")


class StartTimeout(TimeoutError):
    def __init__(self, pid: int, message: str) -> None:
        super().__init__(message)
        self.pid = pid


def _proc_stat(pid: int) -> list[str] | None:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None


def _start_time(pid: int) -> int | None:
    fields = _proc_stat(pid)
    return int(fields[19]) if fields is not None else None


def _alive(pid: int, started: int | None = None) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    fields = _proc_stat(pid)
    if fields is None or fields[0] == "Z":
        return False
    return started is None or int(fields[19]) == started


def _ancestry(pid: int | None = None) -> set[int]:
    current: int | None = os.getpid() if pid is None else pid
    chain: set[int] = set()
    while current is not None and current > 1 and current not in chain:
        chain.add(current)
        fields = _proc_stat(current)
        current = int(fields[1]) if fields is not None else None
    return chain


def _group_members(pgid: int) -> list[int]:
    members: list[int] = []
    with contextlib.suppress(OSError):
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            fields = _proc_stat(int(entry.name))
            if fields is not None and int(fields[2]) == pgid and fields[0] != "Z":
                members.append(int(entry.name))
    return members


def viewer_url(web_port: int, grpc_port: int) -> str:
    proxy = f"rerun+http://{LOOPBACK}:{grpc_port}/proxy"
    return f"http://{LOOPBACK}:{web_port}/?url={urllib.parse.quote(proxy, safe="")}"


def resolve_domain_id(domain_id: int | None = None) -> int:
    return int(domain_id) if domain_id is not None else int(os.environ.get("ROS_DOMAIN_ID", "0"))


def state_dir(domain_id: int | None = None) -> Path:
    return STATE_ROOT / str(resolve_domain_id(domain_id))


def log_dir() -> Path:
    if os.environ.get("ROS_LOG_DIR"):
        return Path(os.environ["ROS_LOG_DIR"])
    return Path(os.environ.get("ROS_HOME") or Path.home() / ".ros") / "log"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind((LOOPBACK, 0))
        return int(sock.getsockname()[1])


def accepts(port: int) -> bool:
    with contextlib.suppress(OSError), socket.create_connection((LOOPBACK, port), timeout=0.5):
        return True
    return False


@dataclasses.dataclass(frozen=True)
class View:
    env_id: int
    ns: str
    pid: int
    started: int | None
    web_port: int
    grpc_port: int
    log: str
    domain_id: int = 0

    @property
    def url(self) -> str:
        return viewer_url(self.web_port, self.grpc_port)

    @property
    def alive(self) -> bool:
        return _alive(self.pid, self.started)

    def public(self) -> dict[str, object]:
        return {
            "env_id": self.env_id,
            "domain_id": self.domain_id,
            "ns": self.ns,
            "pid": self.pid,
            "web_port": self.web_port,
            "grpc_port": self.grpc_port,
            "url": self.url,
            "alive": self.alive,
        }


_VIEW_FIELDS = frozenset(f.name for f in dataclasses.fields(View))


def _path(env_id: int, domain_id: int | None = None) -> Path:
    return state_dir(domain_id) / f"env_{env_id}.json"


def load(env_id: int, *, domain_id: int | None = None) -> View | None:
    """The live view of env_id on domain_id, pruning its state file when the process is gone."""
    path = _path(env_id, domain_id)
    try:
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict):
            return None
        view = View(**{k: v for k, v in raw.items() if k in _VIEW_FIELDS})
    except (OSError, ValueError, TypeError):
        return None
    if view.alive:
        return view
    path.unlink(missing_ok=True)
    return None


def load_all(*, domain_id: int | None = None) -> list[View]:
    directory = state_dir(domain_id)
    if not directory.is_dir():
        return []
    views: list[View] = []
    for path in sorted(directory.glob("env_*.json")):
        stem = path.stem.removeprefix("env_")
        if not stem.isdigit():
            continue
        view = load(int(stem), domain_id=domain_id)
        if view is not None:
            views.append(view)
    return views


def forget(env_id: int, *, domain_id: int | None = None) -> None:
    _path(env_id, domain_id).unlink(missing_ok=True)


def spawn(
    env_id: int,
    ns: str,
    web_port: int = 0,
    grpc_port: int = 0,
    extras: list[str] | None = None,
    timeout: float = START_TIMEOUT_S,
    *,
    domain_id: int | None = None,
) -> View:
    """Start the bridge detached on domain_id, record it, and wait until its web port accepts connections.

    The bridge ends itself `IDLE_TIMEOUT_S` after its last viewer left unless `extras` sets `idle_timeout_s:=`."""
    dom = resolve_domain_id(domain_id)
    existing = load(env_id, domain_id=dom)
    if existing is not None:
        return existing
    web_port = web_port or free_port()
    grpc_port = grpc_port or free_port()
    log = log_dir() / f"rerun_view_dom_{dom}_env_{env_id}_{time.strftime("%Y%m%d-%H%M%S")}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    proc_env = {**os.environ, "ROS_DOMAIN_ID": str(dom)}
    args = list(extras or [])
    if not any(arg.startswith("idle_timeout_s:=") for arg in args):
        args.append(f"idle_timeout_s:={IDLE_TIMEOUT_S}")
    with log.open("ab") as out:
        process = subprocess.Popen(
            rerun_launch_argv(ns, web_port, grpc_port, args),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=proc_env,
        )
    view = View(
        env_id=env_id,
        ns=ns,
        pid=process.pid,
        started=_start_time(process.pid),
        web_port=web_port,
        grpc_port=grpc_port,
        log=str(log),
        domain_id=dom,
    )
    directory = state_dir(dom)
    directory.mkdir(parents=True, exist_ok=True)
    _path(env_id, dom).write_text(json.dumps(dataclasses.asdict(view)))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            forget(env_id, domain_id=dom)
            raise RuntimeError(f"the rerun bridge exited with {process.returncode}, log {log}")
        if accepts(web_port):
            return view
        time.sleep(0.25)
    forget(env_id, domain_id=dom)
    raise StartTimeout(process.pid, f"web port {web_port} did not accept connections within {timeout:.0f} s, log {log}")


def stop(env_id: int, *, domain_id: int | None = None, grace_s: float = 3.0) -> bool:
    """Synchronously stop the Rerun bridge process group of (domain_id, env_id) and forget its state file."""
    view = load(env_id, domain_id=domain_id)
    if view is None:
        forget(env_id, domain_id=domain_id)
        return False
    try:
        pgid = os.getpgid(view.pid)
    except ProcessLookupError:
        forget(env_id, domain_id=domain_id)
        return True
    if pgid in _ancestry() or pgid == os.getpgid(os.getpid()):
        raise RuntimeError(f"refusing to signal current process group {pgid}")
    stages = (
        (signal.SIGINT, max(grace_s, 0.05)),
        (signal.SIGTERM, min(max(grace_s, 0.05), 2.0)),
        (signal.SIGKILL, 1.0),
    )
    for sig, wait_s in stages:
        if not _group_members(pgid) and not view.alive:
            break
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, sig)
        deadline = time.monotonic() + wait_s
        while (_group_members(pgid) or view.alive) and time.monotonic() < deadline:
            time.sleep(0.05)
        if not _group_members(pgid) and not view.alive:
            break
    forget(env_id, domain_id=domain_id)
    return True
