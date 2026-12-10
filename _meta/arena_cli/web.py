"""`arena web`: one web hub over Arena runtimes and benchmark dashboards (local Docker/Podman containers, ephemeral SSH tunnels, and direct URLs)."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import datetime
import http.client
import http.server
import importlib.util
import json
import os
import pathlib
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import typing
import urllib.parse

from arena_cli import cli, fork

DEFAULT_PORT = 8760
SERVICE_LABEL = "com.docker.compose.service=arena"
VIZ_PREFIX = "viz: "
CONTROL_HEADER = "X-Arena-Dashboard"
CONNECT_TIMEOUT_S = 90.0
TUNNEL_TIMEOUT_S = 15.0
PROXY_CONNECT_TIMEOUT_S = 5.0
PROXY_HEADER_TIMEOUT_S = 30.0
STATUS_TIMEOUT_S = 6.0
REFRESH_S = 1.0
DISCOVER_S = 10.0
SOURCED = "source /opt/arena_ws/source >/dev/null 2>&1"
SERVE_COMMAND = "exec ros2 run arena_evaluation evaluation_cli serve --runtime --port 0 --exit-on-eof"
FORK_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SIM_RE = re.compile(r"^[a-z0-9_]*$")
LAUNCH_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:=")
SSH_SPEC_RE = re.compile(r"^(?:(?P<name>[^=:\s]+)=)?(?P<host>\[[^\]]+\]|[^=:\s]+)(?::(?P<remote>\S+))?$")
MAX_BODY_BYTES = 65536
MAX_HEADER_BYTES = 131072
MAX_DOMAIN_ID = 232
RERUN_GRPC_SERVICE = "rerun.sdk_comms.v1alpha1.MessageProxyService"
RERUN_HUB_COOKIE = "arena_rerun_hub"


def _default_page(repo_root: pathlib.Path | None = None) -> pathlib.Path:
    root = repo_root if repo_root is not None else pathlib.Path(__file__).resolve().parents[2]
    repo_page = root / "arena_evaluation" / "arena_evaluation" / "arena_evaluation" / "benchmark" / "dashboard.html"
    if repo_page.is_file():
        return repo_page
    for entry in sys.path:
        if entry and (candidate := pathlib.Path(entry) / "arena_evaluation" / "benchmark" / "dashboard.html").is_file():
            return candidate.resolve()
    with contextlib.suppress(ImportError, ValueError):
        parent = importlib.util.find_spec("arena_evaluation")
        if parent is not None and parent.origin and (spec := importlib.util.find_spec("arena_evaluation.benchmark")) is not None and spec.origin:
            if (installed := pathlib.Path(spec.origin).resolve().with_name("dashboard.html")).is_file():
                return installed
    return repo_page


PAGE = _default_page()
PLACEHOLDER_RE = re.compile(r"[\w=.:@/-]*<\w+>[\w=.:@/-]*|\[[^\]]*\]")
HUB_META = b'<meta name="arena-hub" content="1">'
ENGINES = ("auto", "docker", "podman")
FORWARD_REQUEST_HEADERS = frozenset(
    {"accept", "access-control-request-headers", "access-control-request-method", "cache-control", "content-type", "grpc-accept-encoding", "grpc-encoding", "grpc-timeout", "if-match", "if-modified-since", "if-none-match", "if-range", "origin", "range", "x-arena-dashboard", "x-grpc-web", "x-user-agent"}
)
STRIP_RESPONSE_HEADERS = frozenset({"connection", "date", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "server", "upgrade"})


class HubError(Exception):
    """A hub request answered with an HTTP error status, a message and an optional next step."""

    def __init__(self, status: int, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.hint = hint


def detect_engine(choice: str = "auto") -> str:
    """Resolve the local container CLI: prefer `docker` when reachable, else `podman`, defaulting to `docker`."""
    if choice != "auto":
        return choice
    has_docker, has_podman = shutil.which("docker") is not None, shutil.which("podman") is not None
    if has_docker and not has_podman:
        return "docker"
    if has_docker:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            if subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False).returncode == 0:
                return "docker"
    return "podman" if has_podman else "docker"


def _split_data_fragment(spec: str, flag: str) -> tuple[str, str]:
    """Split optional `#data=DATA_ROOT` off `spec`, returning `(base_spec, data_dir)`."""
    base, sep, fragment = spec.strip().partition("#")
    if not sep:
        return base.strip(), ""
    key, eq, value = fragment.strip().partition("=")
    if key != "data" or not eq or not value.strip() or not base.strip() or "#" in value:
        raise ValueError(f"{flag} fragment must be #data=DATA_ROOT, got {spec!r}")
    return base.strip(), value.strip()


def remote_exec_script(remote: str, script: str, data_dir: str = "") -> str:
    """Shell snippet for `--ssh` hosts: resolve persistent dev container, ephemeral image, bare-metal ROS 2 workspace, or local venv, then run `script`."""
    is_serve = "evaluation_cli serve" in script
    inner = shlex.quote(f'_b="$ARENA_BENCHMARKS_ROOT"; {SOURCED}; export ARENA_BENCHMARKS_ROOT="$_b"; {script}{" --data-root \"$_b\"" if is_serve else ""}' if data_dir else f"{SOURCED}; {script}")
    data_init = f"D={shlex.quote(data_dir)}; case \"$D\" in \"~\") D=\"$HOME\" ;; \"~/\"*) D=\"$HOME/${{D#\\~/}}\" ;; esac; if [ -d \"$D\" ]; then D=$(cd \"$D\" 2>/dev/null && pwd -P || printf \"%s\" \"$D\"); fi; " if data_dir else ""
    exec_env = '-e "ARENA_BENCHMARKS_ROOT=$D" ' if data_dir else ""
    bare_cmd = f'export ARENA_BENCHMARKS_ROOT="$D"; {script}{" --data-root \"$D\"" if is_serve else ""}' if data_dir else script
    py_env = 'ARENA_BENCHMARKS_ROOT="$D"' if data_dir else 'ARENA_DATA_DIR="${ARENA_DATA_DIR:-$ws/data}"'
    py_flag = ' --data-root "$D"' if data_dir else ""
    py_fallback = (
        'for ws in "${WS:-}" "${ARENA_WS_DIR:-}" "$HOME/arena_ws"; do [ -n "$ws" ] && [ -d "$ws/src/Arena/arena_evaluation/arena_evaluation" ] && { '
        'py="$ws/src/Arena/.venv/bin/python3"; [ -x "$py" ] || py=python3; '
        f'{py_env} PYTHONPATH="$ws/src/Arena/arena_evaluation/arena_evaluation${{PYTHONPATH:+:$PYTHONPATH}}" '
        f'exec "$py" -m arena_evaluation.benchmark.cli serve --port 0 --exit-on-eof{py_flag}; }}; done; '
        if is_serve
        else ""
    )
    dev_filter = (
        '_is_dev() { local ins; ins=$("$ENG" inspect "$1" 2>/dev/null | tr -d " \\t\\n") || return 1; '
        'case "$ins" in *"\\"AutoRemove\\":true"*|*"\\"ARENA_LANE="*|*"\\"ARENA_ROLE=lane\\""*) return 1 ;; esac; '
        'printf "%s" "$ins" | grep -Eq "\\"ARENA_FORK=[^\\"]+" && return 1; '
        'if printf "%s" "$ins" | grep -Fq "\\"Cmd\\":["; then '
        'printf "%s" "$ins" | grep -Eq "\\"Cmd\\":\\[(\\"(/bin/)?(ba|z)?sh\\"|[^\\]]*sleep(\\",\\"|)?infinity[^\\]]*)\\]" || return 1; fi; '
        "return 0; }; "
    )
    explicit_branch = (
        f'WS=""; if [ -n "$T" ] && [ ! -d "$T" ]; then [ -n "$ENG" ] || {{ echo "no docker or podman on remote host for container $T" >&2; exit 1; }}; if [ -z "$D" ] || "$ENG" exec "$T" test -d "$D" >/dev/null 2>&1; then exec "$ENG" exec -i {exec_env}"$T" /entrypoint.sh bash --norc -c {inner}; fi; else WS="$T"; fi; '
    )
    ephemeral_run = (
        'if [ -z "$WS" ]; then for cand in "${ARENA_WS_DIR:-}" "$HOME/arena_ws"; do [ -n "$cand" ] && [ -d "$cand" ] && { WS="$cand"; break; }; done; fi; '
        'if [ -n "$WS" ] || [ -n "$D" ]; then IMG=$("$ENG" images --format "{{.Repository}}:{{.Tag}}" 2>/dev/null | grep -E "(^|/)arena:" | grep -v "<none>" | head -n 1); '
        'if [ -n "$IMG" ]; then VMOUNTS=(); [ -n "$WS" ] && VMOUNTS+=(-v "$WS:/opt/arena_ws"); [ -n "$D" ] && [ "$D" != "$WS" ] && VMOUNTS+=(-v "$D:$D"); '
        f'exec "$ENG" run --rm -i --network=host {exec_env}"${{VMOUNTS[@]}}" "$IMG" /entrypoint.sh bash --norc -c {inner}; fi; fi; '
    )
    return (
        f"{data_init}T={shlex.quote(remote)}; "
        'case "$T" in "~") T="$HOME" ;; "~/"*) T="$HOME/${T#\\~/}" ;; esac; '
        'ENG=""; if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then ENG=docker; '
        "elif command -v podman >/dev/null 2>&1; then ENG=podman; elif command -v docker >/dev/null 2>&1; then ENG=docker; fi; "
        f"{dev_filter}{explicit_branch}"
        'if [ -n "$WS" ] && [ -f /opt/ros/jazzy/setup.bash ] && [ -f "$WS/install/setup.bash" ]; then '
        f'source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; source "$WS/install/setup.bash" >/dev/null 2>&1; {bare_cmd}; exit $?; fi; '
        'if [ -n "$ENG" ]; then CID=""; '
        'if [ -n "$WS" ]; then RWS=$(cd "$WS" 2>/dev/null && pwd -P || printf "%s" "$WS"); '
        'for id in $("$ENG" ps -q 2>/dev/null); do _is_dev "$id" && "$ENG" inspect "$id" 2>/dev/null | tr -d " \\t" | grep -Fq "\\"Source\\":\\"$RWS\\"" && { CID="$id"; break; }; done; '
        f'elif [ -z "$T" ]; then for id in $("$ENG" ps -q --filter label={SERVICE_LABEL} 2>/dev/null); do _is_dev "$id" && {{ CID="$id"; break; }}; done; '
        '[ -z "$CID" ] && for id in $("$ENG" ps --format "{{.ID}} {{.Image}}" 2>/dev/null | awk \'$2 ~ /(^|\\/)arena:/ {print $1}\'); do _is_dev "$id" && { CID="$id"; break; }; done; fi; '
        'if [ -n "$CID" ] && [ -n "$D" ]; then "$ENG" exec "$CID" test -d "$D" >/dev/null 2>&1 || CID=""; fi; '
        f'[ -n "$CID" ] && exec "$ENG" exec -i {exec_env}"$CID" /entrypoint.sh bash --norc -c {inner}; '
        f"{ephemeral_run}fi; "
        'if [ -z "$T" ] && [ -f /opt/ros/jazzy/setup.bash ]; then for cand in "${ARENA_WS_DIR:-}" "$HOME/arena_ws"; do [ -n "$cand" ] && [ -f "$cand/install/setup.bash" ] && { '
        f'source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; source "$cand/install/setup.bash" >/dev/null 2>&1; {bare_cmd}; exit $?; }}; done; fi; '
        f'{py_fallback}echo "no running Arena container or workspace found on remote host" >&2; exit 1'
    )


@dataclasses.dataclass
class Target:
    """One Arena target: a local container (`dev`, `fork`, `container`), an ephemeral `ssh` tunnel, or a direct `url`."""

    container: str
    name: str
    kind: str
    state: str
    dashboard: subprocess.Popen[str] | None = None
    log: pathlib.Path | None = None
    port: int | None = None
    error: str | None = None
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    engine: str = "docker"
    host: str = "127.0.0.1"
    base_path: str = ""
    ssh_host: str = ""
    remote: str = ""
    data_dir: str = ""
    tunnel: subprocess.Popen[str] | None = None
    connected: bool = False
    data_root: str | None = None
    backoff_s: float = 1.0
    next_retry: float = 0.0

    @property
    def id(self) -> str:
        """The fork/target name, or dev, the one way the hub, the API and the page address a target."""
        return self.name

    @property
    def url(self) -> str:
        return f"/t/{urllib.parse.quote(self.id)}"

    def exec_argv(self, script: str, *, stdin: bool = False) -> list[str]:
        if self.kind == "ssh":
            return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.ssh_host, f"bash --norc --noprofile -c {shlex.quote(remote_exec_script(self.remote, script, self.data_dir))}"]
        if self.data_dir:
            flag = ' --data-root "$_b"' if "evaluation_cli serve" in script else ""
            return [self.engine, "exec", *(["-i"] if stdin else []), "-e", f"ARENA_BENCHMARKS_ROOT={self.data_dir}", self.container, "/entrypoint.sh", "bash", "--norc", "-c", f'_b="$ARENA_BENCHMARKS_ROOT"; {SOURCED}; export ARENA_BENCHMARKS_ROOT="$_b"; {script}{flag}']
        return [self.engine, "exec", *(["-i"] if stdin else []), self.container, "/entrypoint.sh", "bash", "--norc", "-c", f"{SOURCED}; {script}"]

    def dashboard_state(self) -> str:
        if self.kind == "url":
            return "up" if self.connected and self.port is not None else ("failed" if self.error else "down")
        tunnel_ok = self.kind != "ssh" or (self.tunnel is not None and self.tunnel.poll() is None)
        if self.dashboard is not None and self.dashboard.poll() is None and tunnel_ok and self.port is not None:
            return "up"
        if self.dashboard is not None and self.dashboard.poll() is None:
            return "starting"
        return "failed" if self.error else "down"


def parse_container_entry(spec: str) -> tuple[str | None, str, str]:
    """Parse `[NAME=]CONTAINER[#data=DATA_ROOT]` for `--container`."""
    raw, data_dir = _split_data_fragment(spec, "--container")
    if "=" in raw:
        alias, ref = (part.strip() for part in raw.split("=", 1))
        if not alias or not ref:
            raise ValueError(f"--container expects [NAME=]CONTAINER[#data=DATA_ROOT], got {spec!r}")
        return alias, ref, data_dir
    if not raw:
        raise ValueError("--container cannot be empty")
    return None, raw, data_dir


def parse_container_spec(spec: str) -> tuple[str | None, str]:
    """Parse `[NAME=]CONTAINER[#data=DATA_ROOT]`, returning `(alias, container)`."""
    alias, ref, _ = parse_container_entry(spec)
    return alias, ref


def parse_url_spec(spec: str) -> Target:
    """Parse `NAME=http://HOST:PORT[/prefix]` for `--url`."""
    name, sep, raw_url = (part.strip() for part in spec.partition("="))
    parsed = urllib.parse.urlsplit(raw_url) if sep else None
    if parsed is None or not name or parsed.scheme != "http" or not parsed.hostname:
        raise ValueError(f"--url expects NAME=http://HOST:PORT[/prefix], got {spec!r}")
    try:
        port = parsed.port or 80
    except ValueError as exc:
        raise ValueError(f"invalid port in --url {spec!r}") from exc
    return Target(container=raw_url, name=name, kind="url", state="running", host=parsed.hostname, port=port, base_path=normalize_prefix(parsed.path))


def parse_ssh_spec(spec: str) -> Target:
    """Parse `[NAME=]HOST[:PATH_OR_CONTAINER][#data=DATA_ROOT]` for `--ssh`."""
    base, data_dir = _split_data_fragment(spec, "--ssh")
    match = SSH_SPEC_RE.fullmatch(base)
    if match is None:
        raise ValueError(f"invalid --ssh spec {spec!r}")
    ssh_host, remote = match.group("host"), match.group("remote") or ""
    name = match.group("name") or ssh_host.rsplit("@", 1)[-1].strip("[]")
    label = f"ssh://{ssh_host}{f':{remote}' if remote else ''}{f'#data={data_dir}' if data_dir else ''}"
    return Target(container=label, name=name, kind="ssh", state="running", ssh_host=ssh_host, remote=remote, data_dir=data_dir)


def parse_containers(
    inspected: list[dict[str, typing.Any]],
    *,
    engine: str = "docker",
    explicit_names: dict[str, str | None] | None = None,
    explicit_entries: typing.Sequence[tuple[str | None, str, str]] | None = None,
    compose_ids: set[str] | None = None,
) -> list[Target]:
    """Targets from `docker/podman inspect` output: the arena service containers, forks named by their ARENA_FORK, plus `--container` entries."""
    entries = list(explicit_entries) if explicit_entries is not None else [(alias, ref, "") for ref, alias in (explicit_names or {}).items()]
    targets: list[Target] = []
    seen: set[str] = set()
    for entry in inspected:
        cid, cname = str(entry.get("Id") or ""), str(entry["Name"]).lstrip("/")
        if (cid or cname) in seen:
            continue
        seen.add(cid or cname)
        env = dict(item.split("=", 1) for item in (entry.get("Config", {}).get("Env") or []) if isinstance(item, str) and "=" in item)
        fork_name = env.get("ARENA_FORK", "")
        state = str(entry["State"]["Status"])
        matches = [(alias, data_dir) for alias, ref, data_dir in entries if ref in (cid, cname) or (cid and cid.startswith(ref))]
        is_compose = compose_ids is None or cid in compose_ids or cname in compose_ids
        if is_compose and not any(alias is None and not data_dir for alias, data_dir in matches):
            default_name = fork_name or "dev"
            if not any((alias or fork_name or cname) == default_name for alias, _ in matches):
                targets.append(Target(container=cname, name=default_name, kind="fork" if fork_name else "dev", state=state, engine=engine))
        for alias, data_dir in matches:
            name = alias or (fork_name or ("dev" if is_compose and not data_dir else cname))
            kind = "container" if (alias or data_dir or not is_compose) else ("fork" if fork_name else "dev")
            targets.append(Target(container=cname, name=name, kind=kind, state=state, engine=engine, data_dir=data_dir))
        if not is_compose and not matches:
            targets.append(Target(container=cname, name=fork_name or "dev", kind="fork" if fork_name else "dev", state=state, engine=engine))
    return sorted(targets, key=lambda target: (target.kind != "dev", target.name))


def list_argv(engine: str = "docker") -> list[str]:
    return [engine, "ps", "-a", "-q", "--filter", f"label={SERVICE_LABEL}"]


def inspect_argv(ids: list[str], engine: str = "docker") -> list[str]:
    return [engine, "inspect", *ids]


def runtime_up_argv(sim: str, tokens: list[str], template: bool = False) -> list[str]:
    if template:
        return ["arena", "runtime", "--bg", f"[sim:={sim}]", "headless:=true", f"[{' '.join(tokens)} ...]"]
    return ["arena", "runtime", "--bg", *([f"sim:={sim}"] if sim else []), "headless:=true", *tokens]


def runtime_down_argv() -> list[str]:
    return ["arena", "runtime", "down"]


def fork_down_argv(name: str) -> list[str]:
    return ["arena", "fork", "down", name]


def fork_new_argv(name: str) -> list[str]:
    return ["arena", "fork", "new", name]


def render(argv: list[str]) -> str:
    """argv as a shell command, with <placeholder> words left unquoted."""
    return " ".join(arg if PLACEHOLDER_RE.fullmatch(arg) else shlex.quote(arg) for arg in argv)


def usage_doc(help_text: str, usage_prefix: str) -> str:
    """The description beside the usage line that starts with usage_prefix in a verb's help."""
    for line in help_text.splitlines():
        usage, _, doc = line.strip().partition("   ")
        if usage.startswith(usage_prefix) and doc.strip():
            return doc.strip()
    raise ValueError(f"no usage line {usage_prefix!r} in the help")


def action_table(serve_command: str, engine: str = "docker") -> dict[str, dict[str, str]]:
    """The hub's actions with the commands they run, built by the same argv functions with placeholders."""
    ghost = Target(container="<container>", name="<target>", kind="dev", state="running", engine=engine)
    runtime = cli.registered_verb("runtime")
    up = runtime_up_argv("<sim>", ["<key>:=<value>"], template=True)
    down = runtime_down_argv()
    fork_down = fork_down_argv("<name>")
    fork_new = fork_new_argv("<name>")

    def entry(title: str, argv: list[str], doc: str) -> dict[str, str]:
        return {"label": title, "doc": doc, "command": render(ghost.exec_argv(render(argv)))}

    return {
        "connect": {"label": "Connect", "doc": "Start the dashboard of a container and open it through the hub.", "command": render(ghost.exec_argv(serve_command, stdin=True))},
        "runtime_up": entry(runtime.title, up, usage_doc(cli.RUNTIME_HELP, f"{' '.join(up[:2])} [")),
        "runtime_down": entry(runtime.subtitles[down[2]], down, usage_doc(cli.RUNTIME_HELP, " ".join(down))),
        "fork_down": entry(fork.COMMANDS[fork_down[2]].title, fork_down, fork.COMMANDS[fork_down[2]].short),
        "fork_new": entry(fork.COMMANDS[fork_new[2]].title, fork_new, fork.COMMANDS[fork_new[2]].short),
    }


def discover(engine: str = "docker", extra_containers: typing.Sequence[str] = ()) -> list[Target]:
    listed = subprocess.run(list_argv(engine), capture_output=True, text=True, timeout=30, check=False)
    if listed.returncode != 0:
        raise HubError(502, f"{engine} ps failed: {listed.stderr.strip() or listed.returncode}")
    compose_ids = listed.stdout.split()
    explicit_entries = [parse_container_entry(spec) for spec in extra_containers]
    seen_names: set[str] = set()
    for alias, ref, _ in explicit_entries:
        chosen = alias or ref
        if alias and chosen in seen_names:
            raise ValueError(f"duplicate target name {chosen!r}; give each target a distinct NAME= prefix")
        seen_names.add(chosen)
    ids: list[str] = list(compose_ids)
    for _, ref, _ in explicit_entries:
        if ref not in ids:
            ids.append(ref)
    if not ids:
        return []
    inspected = subprocess.run(inspect_argv(ids, engine), capture_output=True, text=True, timeout=30, check=False)
    if inspected.returncode != 0:
        raise HubError(502, f"{engine} inspect failed: {inspected.stderr.strip()}")
    return parse_containers(json.loads(inspected.stdout), engine=engine, explicit_entries=explicit_entries or None, compose_ids=set(compose_ids) if explicit_entries else None)


@dataclasses.dataclass
class Activity:
    t: str
    what: str
    target: str
    state: str = "running"
    output: str = ""
    started: float = dataclasses.field(default_factory=time.time)


class Hub:
    """The hub's state: local and remote targets, the dashboards it runs inside them, aggregated runs, and activity log."""

    def __init__(self, serve_command: str, only: str | None, *, engine: str = "auto", extra_containers: typing.Sequence[str] = (), urls: typing.Sequence[str] = (), ssh_targets: typing.Sequence[str] = ()) -> None:
        self.state_dir = pathlib.Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / f"arena-web-{os.getpid()}"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.engine = detect_engine(engine)
        self.extra_containers = list(extra_containers)
        self.has_static_only = bool(urls or ssh_targets) and not extra_containers
        self.refreshed_at = 0.0
        self.polled_at: float | None = None
        self.runtimes: dict[str, dict[str, typing.Any]] = {}
        self.runs: dict[str, dict[str, typing.Any]] = {}
        self.wake = threading.Event()
        self.discover_due = threading.Event()
        self.halt = threading.Event()
        self.thread: threading.Thread | None = None
        self.serve_command = serve_command
        self.actions = action_table(serve_command, self.engine)
        self.only = re.compile(only) if only else None
        self.targets: dict[str, Target] = {}
        for t in (*(parse_url_spec(s) for s in urls), *(parse_ssh_spec(s) for s in ssh_targets)):
            if t.id in self.targets:
                raise ValueError(f"duplicate target name {t.id!r}; give each target a distinct NAME= prefix")
            self.targets[t.id] = t
        self.errors: dict[str, str] = {}
        self.activity: list[Activity] = []
        self.busy: set[str] = set()
        self.lock = threading.Lock()

    def refresh(self) -> None:
        try:
            found = discover(self.engine, self.extra_containers)
        except (HubError, OSError, subprocess.TimeoutExpired, ValueError) as exc:
            if not (self.has_static_only and shutil.which(self.engine) is None):
                with self.lock:
                    self.errors[self.engine] = str(exc)
            return
        listed = {target.id for target in found}
        with self.lock:
            self.errors.pop(self.engine, None)
            for target in found:
                if self.only is not None and target.kind == "fork" and not self.only.search(target.id):
                    continue
                known = self.targets.get(target.id)
                if known is None:
                    self.targets[target.id] = target
                elif known.kind not in ("url", "ssh"):
                    known.state, known.container, known.engine, known.data_dir = target.state, target.container, target.engine, target.data_dir
            gone = [target for target_id, target in list(self.targets.items()) if target.kind not in ("url", "ssh") and target_id not in listed]
            for target in gone:
                del self.targets[target.id]
        for target in gone:
            self.stop(target)

    def _auto_connect(self, target: Target) -> None:
        try:
            self.connect(target, poke=False)
            target.backoff_s, target.next_retry = 1.0, 0.0
        except HubError:
            target.backoff_s = min(max(target.backoff_s * 2.0, 2.0), 60.0)
            target.next_retry = time.monotonic() + target.backoff_s

    def poll(self) -> None:
        """Auto-connect static `--url`/`--ssh` targets, then fetch `/api/runtime` and `/api/runs` concurrently."""
        now = time.monotonic()
        with self.lock:
            pending = [target for target in self.targets.values() if target.kind in ("url", "ssh") and target.dashboard_state() != "up" and now >= target.next_retry]
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(pending), 8)) as pool:
                list(pool.map(self._auto_connect, pending))
        with self.lock:
            up = [target for target in self.targets.values() if target.dashboard_state() == "up"]
        if up:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(up) * 2, 16)) as pool:
                rt_futs, run_futs = [pool.submit(_runtime, t) for t in up], [pool.submit(_runs, t) for t in up]
                rt_answers, run_answers = [f.result() for f in rt_futs], [f.result() for f in run_futs]
        else:
            rt_answers, run_answers = [], []
        with self.lock:
            self.runtimes = {target.id: answer for target, answer in zip(up, rt_answers, strict=True) if answer is not None}
            new_runs: dict[str, dict[str, typing.Any]] = {}
            for target, answer in zip(up, run_answers, strict=True):
                if answer is not None:
                    if isinstance(dr := answer.get("data_root"), str) and dr:
                        target.data_root = dr
                    new_runs[target.id] = answer
            self.runs = new_runs
            self.polled_at = time.monotonic()
            self.refreshed_at = time.time()

    def start(self) -> None:
        """Fill the cache once, then keep it fresh from a background thread until close."""
        self.refresh()
        self.poll()
        self.thread = threading.Thread(target=self._run, name="arena-web-refresh", daemon=True)
        self.thread.start()

    def poke(self, discover: bool = False) -> None:
        """Wake the background thread for an immediate pass, discovering containers too if asked."""
        if discover:
            self.discover_due.set()
        self.wake.set()

    def _run(self) -> None:
        discovered = time.monotonic()
        while not self.halt.is_set():
            self.wake.wait(REFRESH_S)
            if self.halt.is_set():
                break
            self.wake.clear()
            if self.discover_due.is_set() or time.monotonic() - discovered >= DISCOVER_S:
                self.discover_due.clear()
                self.refresh()
                discovered = time.monotonic()
            self.poll()

    def target(self, target_id: str) -> Target:
        with self.lock:
            target = self.targets.get(target_id)
        if target is None:
            self.refresh()
            with self.lock:
                target = self.targets.get(target_id)
        if target is None:
            raise HubError(404, f"no arena container {target_id!r}", "the Targets page lists them")
        return target

    def connect(self, target: Target, *, poke: bool = True) -> int:
        """The HTTP port of the target's dashboard, probing `--url` or starting container/SSH serve on demand."""
        with target.lock:
            if target.dashboard_state() == "up":
                assert target.port is not None
                return target.port
            if target.kind == "url":
                assert target.port is not None
                identity = _fetch_json(target.host, target.port, f"{target.base_path}/api/identity")
                if identity is None:
                    target.connected, target.error = False, f"cannot reach {target.container}/api/identity"
                    raise HubError(502, target.error, "check that arena evaluation serve is listening on that URL")
                if isinstance(dr := identity.get("data_root"), str) and dr:
                    target.data_root = dr
                target.error, target.connected, port = None, True, target.port
            else:
                if target.state != "running":
                    raise HubError(409, f"{target.id} is {target.state}", "start it with arena fork exec or source arena")
                self._stop_locked(target)
                target.error = None
                target.log = self.state_dir / f"{re.sub(r'[^A-Za-z0-9._-]', '_', target.id)}.log"
                with target.log.open("w") as log:
                    proc = subprocess.Popen(target.exec_argv(self.serve_command, stdin=True), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)
                target.dashboard = proc
                line = _first_line(proc, CONNECT_TIMEOUT_S)
                remote_port = urllib.parse.urlsplit(line[len(VIZ_PREFIX) :].strip()).port if line.startswith(VIZ_PREFIX) else None
                if remote_port is None:
                    self._stop_locked(target)
                    target.error = explain(line or _tail(target.log))
                    raise HubError(502, target.error, f"the dashboard's log is {target.log}")
                port = self._open_ssh_tunnel(target, remote_port) if target.kind == "ssh" else remote_port
                target.port = port
        if poke:
            self.poke()
        return port

    def _open_ssh_tunnel(self, target: Target, remote_port: int) -> int:
        assert target.log is not None
        last_err = "ssh port forward failed"
        for _ in range(3):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                lport = int(s.getsockname()[1])
            with target.log.open("a") as log:
                argv = ["ssh", "-T", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10", "-L", f"127.0.0.1:{lport}:127.0.0.1:{remote_port}", target.ssh_host]
                tunnel = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log, text=True, start_new_session=True)
            deadline = time.monotonic() + TUNNEL_TIMEOUT_S
            while time.monotonic() < deadline:
                if tunnel.poll() is not None:
                    last_err = explain(_tail(target.log))
                    break
                if target.dashboard is not None and target.dashboard.poll() is not None:
                    _terminate_proc(tunnel)
                    target.error = explain(_tail(target.log))
                    self._stop_locked(target)
                    raise HubError(502, target.error, f"the dashboard's log is {target.log}")
                status, identity = _probe_http("127.0.0.1", lport, "/api/identity")
                if status is not None:
                    if isinstance(identity, dict) and isinstance(dr := identity.get("data_root"), str) and dr:
                        target.data_root = dr
                    target.tunnel = tunnel
                    return lport
                time.sleep(0.03)
            _terminate_proc(tunnel)
        self._stop_locked(target)
        target.error = last_err
        raise HubError(502, target.error, f"the dashboard's log is {target.log}")

    def _stop_locked(self, target: Target) -> None:
        if target.kind == "url":
            target.connected = False
            return
        proc, tunnel = target.dashboard, target.tunnel
        target.dashboard, target.tunnel, target.port = None, None, None
        if tunnel is not None:
            _terminate_proc(tunnel)
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(OSError):
            if proc.stdin is not None:
                proc.stdin.close()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            _terminate_proc(proc)

    def stop(self, target: Target) -> None:
        with target.lock:
            self._stop_locked(target)
        self.poke()

    def close(self) -> None:
        self.halt.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join(15)
        with self.lock:
            targets = list(self.targets.values())
        for target in targets:
            self.stop(target)
        shutil.rmtree(self.state_dir, ignore_errors=True)

    def summary(self) -> dict[str, typing.Any]:
        if self.polled_at is None:
            self.refresh()
            self.poll()
        with self.lock:
            targets = list(self.targets.values())
            runtimes = dict(self.runtimes)
            errors = dict(self.errors)
            busy = sorted(self.busy)
            polled_at = self.polled_at
            refreshed_at = self.refreshed_at
        rows = []
        for target in targets:
            state = target.dashboard_state()
            rows.append({"id": target.id, "url": target.url, "name": target.name, "kind": target.kind, "container": target.state, "dashboard": {"state": state, "error": target.error}, "runtime": runtimes.get(target.id) if state == "up" else None})
        age = time.monotonic() - polled_at if polled_at is not None else 0.0
        return {"targets": rows, "errors": [f"{name}: {error}" for name, error in errors.items()], "busy": busy, "actions": self.actions, "age_s": round(age, 1), "refreshed_at": refreshed_at}

    def aggregated_runs(self) -> dict[str, typing.Any]:
        """Unified runs across all `up` targets, sorted newest `created_at` first, plus per-target errors."""
        if self.polled_at is None:
            self.refresh()
            self.poll()
        with self.lock:
            targets, runs_by_target = list(self.targets.values()), dict(self.runs)
        merged: list[dict[str, typing.Any]] = []
        errors = {target.id: target.error for target in targets if target.error}
        for target in targets:
            payload = runs_by_target.get(target.id) if target.dashboard_state() == "up" else None
            entries = payload.get("runs") if isinstance(payload, dict) else None
            if not isinstance(entries, list):
                continue
            data_root = str((payload or {}).get("data_root") or target.data_root or "")
            for entry in entries:
                if isinstance(entry, dict):
                    merged.append({"target": target.id, "target_url": target.url, "target_kind": target.kind, "data_root": data_root, **entry})
        merged.sort(key=_created_sort_key, reverse=True)
        return {"runs": merged, "errors": errors}

    def run_action(self, what: str, key: str, argv: list[str], timeout: float, after: typing.Callable[[], None] | None = None) -> Activity:
        with self.lock:
            if key in self.busy:
                raise HubError(409, f"{key} is busy with another action", "the Activity list shows it")
            self.busy.add(key)
            entry = Activity(t=datetime.datetime.now().strftime("%H:%M:%S"), what=what, target=key)
            self.activity.insert(0, entry)
            del self.activity[50:]

        def work() -> None:
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            timer = threading.Timer(timeout, proc.kill)
            timer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    entry.output = (entry.output + line)[-600:]
                rc = proc.wait()
                if not timer.is_alive():
                    entry.state, entry.output = "failed", f"{entry.output.strip()}\nno answer within {timeout:g}s".strip()
                else:
                    entry.state = "done" if rc == 0 else "failed"
                    entry.output = entry.output.strip()
            finally:
                timer.cancel()
                with self.lock:
                    self.busy.discard(key)
                if after is not None:
                    after()

        threading.Thread(target=work, name=f"arena-web-{what}", daemon=True).start()
        return entry

    def act(self, target_id: str, action: str, body: dict[str, typing.Any]) -> Activity:
        target = self.target(target_id)
        if action == "connect":
            self.connect(target)
            return Activity(t=datetime.datetime.now().strftime("%H:%M:%S"), what="connect", target=target.id, state="done")
        if action in ("runtime_up", "runtime_down") and target.kind == "url":
            raise HubError(400, f"{target.id} is a direct URL target without container exec")
        if action == "runtime_up":
            sim = body.get("sim", "")
            if not isinstance(sim, str) or not SIM_RE.match(sim.strip()):
                raise HubError(400, f"sim must be a simulator name (lowercase letters, digits, '_') or empty for the container's default, got {sim!r}")
            tokens = _launch_tokens(body.get("args", ""))
            argv = runtime_up_argv(sim.strip(), tokens)
            return self.run_action(f"runtime up ({sim.strip() or 'default sim'}) in {target.id}", target.id, target.exec_argv(shlex.join(argv)), 120, self.poke)
        if action == "runtime_down":
            return self.run_action(f"runtime down in {target.id}", target.id, target.exec_argv(shlex.join(runtime_down_argv())), 120, self.poke)
        if action == "fork_down":
            if target.kind != "fork":
                raise HubError(400, f"{target.id} is not a fork")
            if body.get("confirm") != target.name:
                raise HubError(400, f"deleting a fork needs confirm={target.name!r} in the body")
            dev = self._dev()
            self.stop(target)
            return self.run_action(f"fork down {target.name}", target.id, dev.exec_argv(shlex.join(fork_down_argv(target.name))), 300, self._poke_discover)
        raise HubError(404, f"no target action {action!r}", "actions: connect, runtime_up, runtime_down, fork_down")

    def fork_new(self, body: dict[str, typing.Any]) -> Activity:
        name = body.get("name", "")
        if not isinstance(name, str) or not FORK_NAME_RE.match(name):
            raise HubError(400, f"fork names are lowercase letters, digits and '-', got {name!r}")
        dev = self._dev()
        return self.run_action(f"fork new {name}", "fork-new", dev.exec_argv(shlex.join(fork_new_argv(name))), 900, self._poke_discover)

    def _poke_discover(self) -> None:
        self.poke(True)

    def _dev(self) -> Target:
        with self.lock:
            dev = next((target for target in self.targets.values() if target.kind == "dev"), None)
        if dev is None or dev.state != "running":
            raise HubError(409, "no running dev container, the fork verbs run there", "source arena")
        return dev


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, OSError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(2)


def _probe_http(host: str, port: int, path: str, timeout: float = 0.5) -> tuple[int | None, dict[str, typing.Any] | None]:
    with contextlib.suppress(OSError, ValueError, http.client.HTTPException):
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            raw = response.read()
            parsed = json.loads(raw) if response.status == 200 and raw else None
            return response.status, (parsed if isinstance(parsed, dict) else None)
        finally:
            connection.close()
    return None, None


def _fetch_json(host: str, port: int | None, path: str) -> dict[str, typing.Any] | None:
    if port is None:
        return None
    status, payload = _probe_http(host, port, path, timeout=STATUS_TIMEOUT_S)
    return payload if status == 200 else None


def _runtime(target: Target) -> dict[str, typing.Any] | None:
    return _fetch_json(target.host, target.port, f"{target.base_path}/api/runtime")


def _runs(target: Target) -> dict[str, typing.Any] | None:
    return _fetch_json(target.host, target.port, f"{target.base_path}/api/runs")


def _created_sort_key(item: dict[str, typing.Any]) -> tuple[float, str, str]:
    raw = str(item.get("created_at") or "")
    with contextlib.suppress(ValueError):
        if raw:
            dt = datetime.datetime.fromisoformat(raw)
            return ((dt if dt.tzinfo is not None else dt.replace(tzinfo=datetime.UTC)).timestamp(), raw, str(item.get("run_id") or ""))
    return (-1.0, raw, str(item.get("run_id") or ""))


def _backend_gone(target: Target, exc: OSError) -> bool:
    """Whether a failed proxy request means the target's dashboard is gone (refused, or its serve or tunnel exited), not just slow."""
    if isinstance(exc, ConnectionRefusedError):
        return True
    return any(proc is not None and proc.poll() is not None for proc in (target.dashboard, target.tunnel))


def _decode_chunked(data: bytes) -> bytes:
    out, pos = bytearray(), 0
    while pos < len(data) and (end := data.find(b"\r\n", pos)) >= 0:
        size = int(data[pos:end].split(b";", 1)[0].strip() or b"0", 16)
        if size == 0:
            break
        out.extend(data[end + 2 : end + 2 + size])
        pos = end + 4 + size
    return bytes(out)


def _match_rerun_grpc_parts(parts: list[str]) -> list[str] | None:
    if len(parts) == 2 and parts[0] == RERUN_GRPC_SERVICE:
        return parts
    if len(parts) == 3 and parts[0] == "proxy" and parts[1] == RERUN_GRPC_SERVICE:
        return parts[1:]
    if parts == ["proxy"]:
        return parts
    return None


def _cookie_value(cookie_header: str | None, name: str) -> str | None:
    if not cookie_header:
        return None
    for item in cookie_header.split(";"):
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        if key.strip() == name:
            return val.strip()
    return None


def _parse_live_ids(dom_raw: str, env_raw: str) -> tuple[int, int] | None:
    if not (dom_raw.isdigit() and env_raw.isdigit()):
        return None
    dom, env = int(dom_raw), int(env_raw)
    return (dom, env) if 0 <= dom <= MAX_DOMAIN_ID and env >= 0 else None


def _hub_viewer_cookie(container: str, rest: list[str], query: str) -> str | None:
    if not query or rest[:3] != ["api", "rerun", "viewer"] or rest[3:] not in ([], ["index.html"]):
        return None
    qs = urllib.parse.parse_qs(query)
    dom_vals, env_vals = qs.get("domain_id"), qs.get("env_id")
    if not dom_vals or not env_vals or (ids := _parse_live_ids(dom_vals[0], env_vals[0])) is None:
        return None
    return f"{RERUN_HUB_COOKIE}={urllib.parse.quote(container, safe='')}:{ids[0]}:{ids[1]}; Path=/; HttpOnly; SameSite=Lax"


def _resolve_rerun_hub_route(
    raw_path: str,
    *,
    referer: str | None,
    cookie: str | None,
    prefix: str,
) -> tuple[str, int, int]:
    split = urllib.parse.urlsplit(raw_path)
    if split.query:
        qs = urllib.parse.parse_qs(split.query)
        tgt_vals, dom_vals, env_vals = qs.get("target"), qs.get("domain_id"), qs.get("env_id")
        if tgt_vals and tgt_vals[0] and dom_vals and env_vals and (ids := _parse_live_ids(dom_vals[0], env_vals[0])) is not None:
            return tgt_vals[0], ids[0], ids[1]
    if referer:
        ref = urllib.parse.urlsplit(referer)
        ref_parts = [urllib.parse.unquote(part) for part in ref.path.split("/") if part]
        if prefix:
            mounted = [part for part in prefix.split("/") if part]
            if ref_parts[: len(mounted)] == mounted:
                ref_parts = ref_parts[len(mounted) :]
        if ref_parts[:1] == ["t"] and len(ref_parts) >= 2 and ref_parts[1]:
            ref_qs = urllib.parse.parse_qs(ref.query)
            dom_vals, env_vals = ref_qs.get("domain_id"), ref_qs.get("env_id")
            if dom_vals and env_vals and (ids := _parse_live_ids(dom_vals[0], env_vals[0])) is not None:
                return ref_parts[1], ids[0], ids[1]
    cookie_raw = _cookie_value(cookie, RERUN_HUB_COOKIE)
    if cookie_raw and cookie_raw.count(":") >= 2:
        tgt_enc, dom_part, env_part = cookie_raw.rsplit(":", 2)
        tgt = urllib.parse.unquote(tgt_enc)
        if tgt and (ids := _parse_live_ids(dom_part, env_part)) is not None:
            return tgt, ids[0], ids[1]
    raise HubError(400, "missing Rerun live stream route (target, domain_id, env_id)", "open Watch Live from a target dashboard")


def _launch_tokens(args: object) -> list[str]:
    """key:=value launch arguments from a free-text field, one per whitespace-separated (shell-quoted) token."""
    if not isinstance(args, str):
        raise HubError(400, "args must be text of key:=value launch arguments")
    try:
        tokens = shlex.split(args)
    except ValueError as exc:
        raise HubError(400, f"args do not parse: {exc}") from exc
    bad = [token for token in tokens if not LAUNCH_TOKEN_RE.match(token)]
    if bad:
        raise HubError(400, f"launch arguments are key:=value, got {', '.join(bad)}")
    return tokens


def _first_line(proc: subprocess.Popen[str], timeout: float) -> str:
    out: list[str] = []
    reader = threading.Thread(target=lambda: out.append(proc.stdout.readline() if proc.stdout else ""), daemon=True)
    reader.start()
    reader.join(timeout)
    return out[0] if out else ""


def explain(output: str) -> str:
    """One line on why a container's dashboard did not start, from what it printed."""
    if "evaluation_cli" in output and ("No such file" in output or "No executable found" in output or "Package 'arena_evaluation' not found" in output):
        return "no arena_evaluation dashboard in this container, it predates arena web: update and build it (arena update, arena build)"
    if "invalid choice: 'serve'" in output or "unrecognized arguments: --runtime" in output or "unrecognized arguments: --exit-on-eof" in output:
        return "this container's arena_evaluation predates serve --runtime: update and build it (arena update, arena build)"
    lines = [line.strip() for line in output.splitlines() if line.strip() and not line.startswith("[ros2run]")]
    return (lines[-1] if lines else "the dashboard exited without output")[:200]


def _tail(log: pathlib.Path | None) -> str:
    if log is None or not log.is_file():
        return ""
    return log.read_text(errors="replace")[-600:]


class HubServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], hub: Hub, prefix: str = "") -> None:
        self.hub = hub
        self.prefix = normalize_prefix(prefix)
        super().__init__(address, _Handler)


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def hub(self) -> Hub:
        return typing.cast(HubServer, self.server).hub

    def log_message(self, format: str, *args: typing.Any) -> None:
        pass

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    @property
    def prefix(self) -> str:
        return typing.cast(HubServer, self.server).prefix

    def _dispatch(self, method: str) -> None:
        self.close_connection = True
        parts = [urllib.parse.unquote(part) for part in urllib.parse.urlsplit(self.path).path.split("/") if part]
        grpc_parts = _match_rerun_grpc_parts(parts)
        if grpc_parts is None and self.prefix:
            mounted = [part for part in self.prefix.split("/") if part]
            if parts[: len(mounted)] != mounted:
                self._json({"error": f"this hub is served under {self.prefix}", "hint": f"open {self.prefix}/"}, 404)
                return
            parts = parts[len(mounted) :]
            grpc_parts = _match_rerun_grpc_parts(parts)
        try:
            if grpc_parts is not None:
                container, dom_id, env_id = _resolve_rerun_hub_route(
                    self.path,
                    referer=self.headers.get("Referer"),
                    cookie=self.headers.get("Cookie"),
                    prefix=self.prefix,
                )
                self._proxy(method, container, ["api", "rerun", "live", str(dom_id), str(env_id), *grpc_parts], include_query=False)
            elif parts[:1] == ["t"] and len(parts) >= 2:
                self._proxy(method, parts[1], parts[2:])
            elif method in ("GET", "HEAD") and not parts:
                self._page()
            elif parts[:1] == ["hub"]:
                self._hub("GET" if method == "HEAD" else method, parts[1:])
            else:
                raise HubError(404, f"no endpoint {self.path}", "/ is the Targets page, /t/<container>/ a target's dashboard")
        except HubError as exc:
            self._json({"error": exc.message, "hint": exc.hint}, exc.status)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _page(self) -> None:
        if not PAGE.is_file():
            raise HubError(500, f"the dashboard page is missing at {PAGE}", "check out the arena_evaluation submodule")
        self._send(200, "text/html; charset=utf-8", _mark(PAGE.read_bytes(), self.prefix))

    def _body(self) -> dict[str, typing.Any]:
        if self.headers.get(CONTROL_HEADER) != "1":
            raise HubError(403, f"control requests need the {CONTROL_HEADER}: 1 header", "the page sends it, other origins cannot")
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            raise HubError(413, f"request body over {MAX_BODY_BYTES} bytes")
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        except ValueError as exc:
            raise HubError(400, f"the request body is not JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise HubError(400, "the request body must be a JSON object")
        return body

    def _hub(self, method: str, rest: list[str]) -> None:
        hub = self.hub
        if method == "GET" and rest == ["targets"]:
            self._json(hub.summary())
        elif method == "GET" and rest == ["runs"]:
            self._json(hub.aggregated_runs())
        elif method == "GET" and rest == ["activity"]:
            with hub.lock:
                self._json({"items": [dataclasses.asdict(item) for item in hub.activity]})
        elif method == "POST" and len(rest) == 3 and rest[0] == "targets":
            self._json(dataclasses.asdict(hub.act(rest[1], rest[2], self._body())))
        elif method == "POST" and rest == ["fork_new"]:
            self._json(dataclasses.asdict(hub.fork_new(self._body())))
        else:
            raise HubError(404, f"no hub endpoint {method} /hub/{'/'.join(rest)}")

    def _proxy(self, method: str, container: str, rest: list[str], *, include_query: bool = True) -> None:
        hub = self.hub
        target = hub.target(container)
        port = hub.connect(target)
        split_url = urllib.parse.urlsplit(self.path)
        raw_path, raw_query = split_url.path, split_url.query
        encoded_rest = "/".join(urllib.parse.quote(part, safe="@:=+,~-._") for part in rest)
        if encoded_rest and raw_path.endswith("/"):
            encoded_rest += "/"
        upstream = f"{target.base_path}/{encoded_rest}" if encoded_rest else (f"{target.base_path}/" if target.base_path else "/")
        if include_query and raw_query:
            upstream += f"?{raw_query}"
        req_length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(req_length) if req_length > 0 else b""
        req_lines = [f"{method} {upstream} HTTP/1.1", f"Host: {target.host}:{port}", "Connection: close"]
        req_lines.extend(f"{key}: {value}" for key, value in self.headers.items() if key.lower() in FORWARD_REQUEST_HEADERS)
        if req_length > 0 or method == "POST":
            req_lines.append(f"Content-Length: {len(body)}")
        raw_request = ("\r\n".join(req_lines) + "\r\n\r\n").encode("iso-8859-1") + body
        headers_received = False
        try:
            with socket.create_connection((target.host, port), timeout=PROXY_CONNECT_TIMEOUT_S) as sock:
                with contextlib.suppress(OSError):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(PROXY_HEADER_TIMEOUT_S)
                sock.sendall(raw_request)
                buf = bytearray()
                while b"\r\n\r\n" not in buf and (chunk := sock.recv(16384)):
                    buf.extend(chunk)
                    if len(buf) > MAX_HEADER_BYTES:
                        raise OSError("upstream response headers exceeded limit")
                if b"\r\n\r\n" not in buf:
                    raise OSError("upstream closed connection before sending headers")
                headers_received = True
                sock.settimeout(None)
                raw_head, _, remainder = bytes(buf).partition(b"\r\n\r\n")
                head_lines = raw_head.decode("iso-8859-1").split("\r\n")
                status_parts = head_lines[0].split(" ", 2)
                if len(status_parts) < 2 or not status_parts[1].isdigit():
                    raise OSError(f"invalid upstream status line {head_lines[0]!r}")
                status_code, reason = int(status_parts[1]), (status_parts[2] if len(status_parts) > 2 else "")
                resp_headers = [(k.strip(), v.strip()) for line in head_lines[1:] if ":" in line for k, v in (line.split(":", 1),)]
                header_map = {k.lower(): v for k, v in resp_headers}
                content_type = header_map.get("content-type", "application/octet-stream")
                if rest[:1] != ["api"] and method == "GET" and content_type.lower().startswith("text/html"):
                    chunks = [remainder] if remainder else []
                    while body_chunk := sock.recv(65536):
                        chunks.append(body_chunk)
                    data = b"".join(chunks)
                    if "chunked" in header_map.get("transfer-encoding", "").lower():
                        data = _decode_chunked(data)
                else:
                    self.send_response(status_code, reason)
                    for hname, hval in resp_headers:
                        if hname.lower() not in STRIP_RESPONSE_HEADERS:
                            self.send_header(hname, hval)
                    if method in ("GET", "HEAD") and (hub_cookie := _hub_viewer_cookie(container, rest, raw_query)) is not None:
                        self.send_header("Set-Cookie", hub_cookie)
                    is_stream = content_type.lower().startswith(("text/event-stream", "application/grpc-web"))
                    if content_type.lower().startswith("text/event-stream") and "cache-control" not in header_map:
                        self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if method != "HEAD":
                        with contextlib.suppress(OSError):
                            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        if remainder:
                            self.wfile.write(remainder)
                            self.wfile.flush()
                        if is_stream:
                            sock.setblocking(False)
                            client_sock = self.connection
                            watch_client = True
                            while not hub.halt.is_set():
                                watched = [sock, client_sock] if watch_client else [sock]
                                readable, _, _ = select.select(watched, [], [], 0.5)
                                if sock in readable:
                                    try:
                                        body_chunk = sock.recv(65536)
                                    except BlockingIOError:
                                        body_chunk = None
                                    if body_chunk == b"":
                                        break
                                    if body_chunk:
                                        self.wfile.write(body_chunk)
                                        self.wfile.flush()
                                if watch_client and client_sock in readable:
                                    try:
                                        if not client_sock.recv(1, socket.MSG_PEEK):
                                            break
                                        watch_client = False
                                    except BlockingIOError:
                                        pass
                        else:
                            while body_chunk := sock.recv(65536):
                                self.wfile.write(body_chunk)
                                self.wfile.flush()
                    return
        except TimeoutError as exc:
            if not headers_received:
                raise HubError(504, f"the dashboard of {target.id} sent no response headers within {PROXY_HEADER_TIMEOUT_S:g} s", "it keeps running; retry, or check its log if this repeats") from exc
            raise HubError(502, f"upstream connection to {target.id} dropped: {exc}", "reload to reconnect") from exc
        except OSError as exc:
            if not headers_received:
                if _backend_gone(target, exc):
                    hub.stop(target)
                    raise HubError(502, f"the dashboard of {target.id} is gone: {exc}", "reload to reconnect") from exc
                raise HubError(502, f"the dashboard of {target.id} did not answer: {exc}", "it keeps running; retry") from exc
            if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                raise
            raise HubError(502, f"upstream connection to {target.id} dropped: {exc}", "reload to reconnect") from exc
        self._send(status_code, content_type, _mark(data, self.prefix))

    def _json(self, body: object, code: int = 200) -> None:
        self._send(code, "application/json", json.dumps(body, default=str).encode())

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


def normalize_prefix(prefix: str) -> str:
    """A mount path as `/sub`, empty when the hub owns the root."""
    trimmed = prefix.strip().strip("/")
    return f"/{trimmed}" if trimmed else ""


def _mark(html: bytes, prefix: str) -> bytes:
    root = f'<meta name="arena-root" content="{prefix}">'.encode()
    return html.replace(b"<head>", b"<head>\n" + HUB_META + root, 1)


def open_browser(url: str) -> str | None:
    """Open url in the desktop's browser through xdg-open, returning why it was not opened."""
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return "no DISPLAY or WAYLAND_DISPLAY"
    opener = shutil.which("xdg-open")
    if opener is None:
        return "xdg-open is not installed"
    subprocess.Popen([opener, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="arena web",
        description="One web hub over Arena runtimes and benchmark dashboards: local Docker/Podman containers, SSH hosts, and URLs. Runs until Ctrl-C.",
        epilog=(
            "Data roots & run layout:\n"
            "  By convention, runs live under <ws>/data/benchmarks/<run_id> ($ARENA_DATA_DIR/benchmarks/<run_id>)\n"
            "  and study intent is tagged with `--meta purpose=...` on `arena evaluation benchmark`.\n"
            "  When a study/campaign stores run folders directly under <ROOT>/<run_id> outside <ws>/data/benchmarks,\n"
            "  append `#data=ROOT` to `--ssh` or `--container` (passes ROOT as the explicit benchmarks root via\n"
            "  ARENA_BENCHMARKS_ROOT / --data-root); use distinct `NAME=` prefixes for multiple roots on one host."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--listen", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to listen on (default {DEFAULT_PORT})")
    parser.add_argument("--engine", choices=ENGINES, default="auto", help="local container engine (default auto: docker, else podman)")
    parser.add_argument("--container", action="append", default=[], metavar="[NAME=]CONTAINER[#data=ROOT]", help="extra local container, optionally serving explicit benchmarks root ROOT/<run_id> via #data=ROOT (repeatable)")
    parser.add_argument("--ssh", action="append", default=[], metavar="[NAME=]HOST[:TARGET][#data=ROOT]", help="ephemeral remote target over ssh, optionally serving explicit benchmarks root ROOT/<run_id> via #data=ROOT (repeatable)")
    parser.add_argument("--url", action="append", default=[], metavar="NAME=URL", help="already-running arena evaluation serve URL (repeatable)")
    parser.add_argument("--only", default=None, metavar="REGEX", help="only forks whose name matches REGEX, dev containers always show")
    parser.add_argument("--serve-command", default=SERVE_COMMAND, help="the command each container runs for its dashboard, in a sourced shell")
    parser.add_argument("--prefix", default="", metavar="PATH", help="serve under this path when a reverse proxy mounts the hub there, e.g. /arena")
    parser.add_argument("--no-open", action="store_true", help="do not open the hub in the browser (xdg-open) once it listens")
    args = parser.parse_args(argv)
    try:
        seen_containers: set[str] = set()
        for spec in args.container:
            alias, _, _ = parse_container_entry(spec)
            if alias:
                if alias in seen_containers:
                    raise ValueError(f"duplicate target name {alias!r}; give each target a distinct NAME= prefix")
                seen_containers.add(alias)
        hub = Hub(args.serve_command, args.only, engine=args.engine, extra_containers=args.container, urls=args.url, ssh_targets=args.ssh)
    except ValueError as exc:
        print(f"arena web: {exc}", file=sys.stderr)
        return 2
    previous = {signum: signal.signal(signum, signal.default_int_handler) for signum in (signal.SIGTERM, signal.SIGHUP)}
    server: HubServer | None = None
    try:
        server = HubServer((args.listen, args.port), hub, args.prefix)
        hub.start()
        link = f"http://{'127.0.0.1' if args.listen in ('', '0.0.0.0') else args.listen}:{server.server_address[1]}{server.prefix}/"
        print(f"arena web: {link} over this machine, {len(hub.targets)} targets", flush=True)
        if not args.no_open and (reason := open_browser(link)) is not None:
            print(f"arena web: not opening a browser, {reason}", file=sys.stderr)
        for source, error in hub.errors.items():
            print(f"arena web: {source}: {error}", file=sys.stderr)
        server.serve_forever(poll_interval=0.5)
    except OSError as exc:
        if server is not None:
            raise
        print(f"arena web: cannot listen on {args.listen}:{args.port}: {exc.strerror}, pick another with --port", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.server_close()
        hub.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return 0
