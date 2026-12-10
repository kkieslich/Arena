import contextlib
import http.server
import json
import os
import pathlib
import re
import shlex
import socket
import stat
import sys
import threading
import time
import typing
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from arena_cli import cli, fork, web

STUB_DASHBOARD = r"""
import http.server, json, socket, sys, threading

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html", b"<html><head><title>stub</title></head></html>")
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for name in ("run", "live"):
                self.wfile.write(f"event: {name}\ndata: {{}}\n\n".encode())
                self.wfile.flush()
        else:
            self._send(200, "application/json", json.dumps({"path": self.path, "running": True, "container": sys.argv[1]}).encode())

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._send(200, "application/json", json.dumps({"path": self.path, "body": json.loads(body), "header": self.headers.get("X-Arena-Dashboard")}).encode())

server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(f"viz: http://127.0.0.1:{server.server_address[1]}/runtime", flush=True)
threading.Thread(target=server.serve_forever, daemon=True).start()
for _ in sys.stdin:
    pass
"""

FAKE_DOCKER = r"""#!/usr/bin/env python3
import json, os, subprocess, sys

containers = json.loads(os.environ["FAKE_CONTAINERS"])
args = sys.argv[1:]
if os.environ.get("FAKE_DOCKER_LOG"):
    with open(os.environ["FAKE_DOCKER_LOG"], "a") as log:
        log.write(json.dumps(args) + "\n")
if args[0] == "ps":
    print("\n".join(c["Id"] for c in containers))
elif args[0] == "inspect":
    print(json.dumps([c for c in containers if c["Id"] in args[1:]]))
elif args[0] == "exec":
    rest = [a for a in args[1:] if a != "-i"]
    container, script = rest[0], rest[-1].split("; ", 1)[1]
    if "stub_dashboard.py" not in script:
        print(f"fake exec in {container}: {script}", file=sys.stderr)
        sys.exit(3)
    os.environ["FAKE_CONTAINER"] = container
    sys.exit(subprocess.call(["bash", "--norc", "--noprofile", "-c", script]))
"""


def _container(cid: str, name: str, fork: str, status: str = "running", network: str = "host") -> dict:
    return {"Id": cid, "Name": f"/{name}", "State": {"Status": status}, "HostConfig": {"NetworkMode": network}, "Config": {"Env": ["PATH=/usr/bin", *([f"ARENA_FORK={fork}"] if fork else [])]}}


@pytest.fixture
def fake_docker(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    docker.chmod(docker.stat().st_mode | stat.S_IEXEC)
    stub = tmp_path / "stub_dashboard.py"
    stub.write_text(STUB_DASHBOARD)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(tmp_path / "docker.log"))
    monkeypatch.setenv("FAKE_CONTAINERS", json.dumps([_container("c1", "arena-ws-arena-1", ""), _container("c2", "arena-ws-p1-arena-1", "p1"), _container("c3", "arena-ws-old-arena-1", "old", "exited")]))
    return stub


@pytest.fixture
def hub(fake_docker: pathlib.Path) -> Iterator[tuple[str, web.Hub]]:
    state = web.Hub(f'exec {sys.executable} {fake_docker} "$FAKE_CONTAINER"', None)
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", state
    finally:
        server.shutdown()
        server.server_close()
        state.close()


def _call(url: str, body: object | None = None, header: bool = True) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **({"X-Arena-Dashboard": "1"} if header else {})}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_parse_containers_names_forks_by_arena_fork_and_lists_dev_first() -> None:
    targets = web.parse_containers([_container("b", "arena-ws-zeta-arena-1", "zeta"), _container("a", "arena-ws-arena-1", ""), _container("c", "arena-ws-alpha-arena-1", "alpha", "exited")])
    assert [(t.id, t.kind, t.container, t.state) for t in targets] == [("dev", "dev", "arena-ws-arena-1", "running"), ("alpha", "fork", "arena-ws-alpha-arena-1", "exited"), ("zeta", "fork", "arena-ws-zeta-arena-1", "running")]


def test_targets_list_running_and_stopped_containers_unconnected(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    status, data = _call(f"{base}/hub/targets")
    assert status == 200 and data["errors"] == []
    assert [(t["id"], t["kind"], t["container"], t["dashboard"]["state"]) for t in data["targets"]] == [("dev", "dev", "running", "down"), ("old", "fork", "exited", "down"), ("p1", "fork", "running", "down")]
    assert [t["url"] for t in data["targets"]] == ["/t/dev", "/t/old", "/t/p1"]


def test_proxy_starts_the_dashboard_and_forwards_paths_bodies_headers_events_and_pages(hub: tuple[str, web.Hub]) -> None:
    base, state = hub
    status, got = _call(f"{base}/t/p1/api/runtime?x=1")
    post_status, posted = _call(f"{base}/t/p1/api/runtime/hold", {"seconds": 2})
    with urllib.request.urlopen(f"{base}/t/p1/events", timeout=30) as stream:
        events = stream.read().decode()
    with urllib.request.urlopen(f"{base}/t/p1/", timeout=30) as page:
        html = page.read()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        _, targets = _call(f"{base}/hub/targets")
        if next(t for t in targets["targets"] if t["id"] == "p1")["runtime"] is not None:
            break
        time.sleep(0.1)

    assert status == 200 and got == {"path": "/api/runtime?x=1", "running": True, "container": "arena-ws-p1-arena-1"}
    assert post_status == 200 and posted == {"path": "/api/runtime/hold", "body": {"seconds": 2}, "header": "1"}
    assert events == "event: run\ndata: {}\n\nevent: live\ndata: {}\n\n"
    assert b'<head>\n<meta name="arena-hub" content="1"><meta name="arena-root" content=""><title>stub</title>' in html
    p1 = next(t for t in targets["targets"] if t["id"] == "p1")
    assert p1["dashboard"]["state"] == "up" and p1["runtime"]["running"] is True
    assert state.targets["p1"].dashboard is not None


def test_closing_the_hub_ends_the_dashboards_through_stdin(hub: tuple[str, web.Hub]) -> None:
    base, state = hub
    _call(f"{base}/t/dev/api/runtime")
    proc = state.targets["dev"].dashboard
    assert proc is not None and proc.poll() is None
    state.close()
    assert proc.wait(10) == 0
    assert not state.state_dir.exists()


def test_stopped_and_unknown_containers_answer_with_errors(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    assert _call(f"{base}/t/old/api/runtime") == (409, {"error": "old is exited", "hint": "start it with arena fork exec or source arena"})
    assert _call(f"{base}/t/nope/api/runtime")[0] == 404


def test_hub_controls_need_the_header_and_valid_input(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    forged = _call(f"{base}/hub/targets/p1/runtime_up", {"sim": "flatsim"}, header=False)
    bad_sim = _call(f"{base}/hub/targets/p1/runtime_up", {"sim": "Bad Sim"})
    bad_args = _call(f"{base}/hub/targets/p1/runtime_up", {"sim": "dummy", "args": "world:=a nonsense"})
    bad_name = _call(f"{base}/hub/fork_new", {"name": "Bad Name"})
    no_confirm = _call(f"{base}/hub/targets/p1/fork_down", {})
    not_fork = _call(f"{base}/hub/targets/dev/fork_down", {"confirm": "dev"})
    unknown = _call(f"{base}/hub/targets/p1/explode", {})
    assert forged[0] == 403 and "X-Arena-Dashboard" in forged[1]["error"]
    assert bad_sim[0] == 400 and "sim must be a simulator name" in bad_sim[1]["error"]
    assert bad_args == (400, {"error": "launch arguments are key:=value, got nonsense", "hint": None})
    assert bad_name[0] == 400 and "fork names" in bad_name[1]["error"]
    assert no_confirm[0] == 400 and "confirm='p1'" in no_confirm[1]["error"]
    assert not_fork == (400, {"error": "dev is not a fork", "hint": None})
    assert unknown[0] == 404 and "runtime_up" in unknown[1]["hint"]


def test_actions_run_in_the_container_and_land_in_the_activity_log(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    status, started = _call(f"{base}/hub/targets/p1/runtime_up", {"sim": "dummy"})
    deadline = time.monotonic() + 20
    items: list[dict] = []
    while time.monotonic() < deadline:
        items = _call(f"{base}/hub/activity")[1]["items"]
        if items and items[0]["state"] != "running":
            break
        time.sleep(0.2)
    assert status == 200 and started["what"] == "runtime up (dummy) in p1" and started["state"] == "running"
    assert items[-1]["what"] == "runtime up (dummy) in p1" and items[-1]["state"] == "failed"
    assert items[-1]["output"] == "fake exec in arena-ws-p1-arena-1: arena runtime --bg sim:=dummy headless:=true"


def test_actions_stream_their_output_and_time_out(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    state = web.Hub("true", None)
    try:
        slow = state.run_action("slow", "a", ["bash", "-c", "echo building; sleep 2; echo done"], 30)
        deadline = time.monotonic() + 5
        while "building" not in slow.output and time.monotonic() < deadline:
            time.sleep(0.05)
        assert slow.state == "running" and slow.output == "building\n" and slow.started <= time.time()
        stuck = state.run_action("stuck", "b", ["bash", "-c", "echo waiting; sleep 30"], 0.5)
        deadline = time.monotonic() + 10
        while (slow.state == "running" or stuck.state == "running") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (slow.state, slow.output) == ("done", "building\ndone")
        assert (stuck.state, stuck.output) == ("failed", "waiting\nno answer within 0.5s")
        assert state.busy == set()
    finally:
        state.close()


def test_runtime_up_passes_extra_args_quoted_and_leaves_an_empty_sim_to_the_container(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    _call(f"{base}/hub/targets/p1/runtime_up", {"sim": "", "args": "world:=map_empty 'robot.name:=a b'"})
    deadline = time.monotonic() + 20
    items: list[dict] = []
    while time.monotonic() < deadline:
        items = _call(f"{base}/hub/activity")[1]["items"]
        if items and items[0]["state"] != "running":
            break
        time.sleep(0.2)
    assert items[0]["what"] == "runtime up (default sim) in p1"
    assert items[0]["output"] == "fake exec in arena-ws-p1-arena-1: arena runtime --bg headless:=true world:=map_empty 'robot.name:=a b'"


def _docker_log() -> list[list[str]]:
    path = pathlib.Path(os.environ["FAKE_DOCKER_LOG"])
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _docker_calls(verb: str) -> int:
    return sum(1 for args in _docker_log() if args[0] == verb)


def _idle(base: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        items = _call(f"{base}/hub/activity")[1]["items"]
        if all(item["state"] != "running" for item in items):
            return
        time.sleep(0.1)


def _words(argv: list[str], values: dict[str, str]) -> list[str]:
    out: list[str] = []
    for arg in argv:
        arg = re.sub(r"\[(.*?)(?: \.\.\.)?\]", r"\1", arg)
        for key, value in values.items():
            arg = arg.replace(f"<{key}>", value)
        out.extend(shlex.split(arg) if " " in arg else [arg])
    return out


def test_action_commands_equal_what_the_actions_run(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    actions = _call(f"{base}/hub/targets")[1]["actions"]
    assert list(actions) == ["connect", "runtime_up", "runtime_down", "fork_down", "fork_new"]
    assert all({"label", "doc"} <= set(entry) for entry in actions.values())

    def last_exec(trigger: typing.Callable[[], object], container: str) -> list[str]:
        before = len(_docker_log())
        trigger()
        _idle(base)
        return next(args for args in reversed(_docker_log()[before:]) if args[0] == "exec" and container in args)

    values = {"container": "arena-ws-p1-arena-1", "sim": "dummy", "key": "world", "value": "map_empty", "name": "zz"}
    dev = {**values, "container": "arena-ws-arena-1"}
    runs = {
        "connect": (lambda: _call(f"{base}/t/p1/api/runtime"), values),
        "runtime_up": (lambda: _call(f"{base}/hub/targets/p1/runtime_up", {"sim": "dummy", "args": "world:=map_empty"}), values),
        "runtime_down": (lambda: _call(f"{base}/hub/targets/p1/runtime_down", {}), values),
        "fork_down": (lambda: _call(f"{base}/hub/targets/p1/fork_down", {"confirm": "p1"}), {**dev, "name": "p1"}),
        "fork_new": (lambda: _call(f"{base}/hub/fork_new", {"name": "zz"}), dev),
    }
    for action, (trigger, filled) in runs.items():
        logged = last_exec(trigger, filled["container"])
        assert _words(shlex.split(actions[action]["command"]), filled) == _words(["docker", *logged], {}), action


def test_action_docs_come_from_the_cli_help(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    actions = _call(f"{base}/hub/targets")[1]["actions"]
    assert actions["runtime_up"]["doc"] == web.usage_doc(cli.RUNTIME_HELP, "arena runtime [")
    assert actions["runtime_down"]["doc"] == web.usage_doc(cli.RUNTIME_HELP, "arena runtime down")
    assert actions["fork_down"]["doc"] == fork.COMMANDS["down"].short
    assert actions["fork_new"]["doc"] == fork.COMMANDS["new"].short
    assert [actions[a]["label"] for a in ("runtime_up", "runtime_down", "fork_down", "fork_new")] == ["Start Runtime", "Stop Runtime", "Delete Fork", "New Fork"]
    assert "arena runtime --bg [sim:=<sim>] headless:=true [<key>:=<value> ...]" in actions["runtime_up"]["command"]


def test_targets_answer_from_the_cache_without_running_discovery(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    before = _docker_calls("ps")
    ages = [_call(f"{base}/hub/targets")[1]["age_s"] for _ in range(5)]
    assert before >= 1 and _docker_calls("ps") == before
    assert all(0 <= age < web.DISCOVER_S for age in ages)


def test_poke_after_an_action_lists_a_new_container_before_the_discovery_interval(hub: tuple[str, web.Hub], monkeypatch: pytest.MonkeyPatch) -> None:
    base, _ = hub
    assert [t["id"] for t in _call(f"{base}/hub/targets")[1]["targets"]] == ["dev", "old", "p1"]
    monkeypatch.setenv("FAKE_CONTAINERS", json.dumps([_container("c1", "arena-ws-arena-1", ""), _container("c2", "arena-ws-p1-arena-1", "p1"), _container("c4", "arena-ws-p2-arena-1", "p2")]))
    assert _call(f"{base}/hub/targets/p1/fork_down", {"confirm": "p1"})[0] == 200
    deadline = time.monotonic() + web.DISCOVER_S / 2
    ids: list[str] = []
    while time.monotonic() < deadline:
        ids = [t["id"] for t in _call(f"{base}/hub/targets")[1]["targets"]]
        if "p2" in ids:
            break
        time.sleep(0.1)
    assert ids == ["dev", "p1", "p2"]


def test_a_reverse_proxy_mount_serves_the_page_under_its_prefix(fake_docker: pathlib.Path) -> None:
    state = web.Hub(f'exec {sys.executable} {fake_docker} "$FAKE_CONTAINER"', None)
    server = web.HubServer(("127.0.0.1", 0), state, "/arena/")
    state.start()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert web.normalize_prefix("/arena/") == "/arena" and web.normalize_prefix("") == ""
        with urllib.request.urlopen(f"{base}/arena/", timeout=10) as page:
            html = page.read()
        assert b'<meta name="arena-root" content="/arena">' in html
        assert _call(f"{base}/arena/hub/targets")[0] == 200
        outside = _call(f"{base}/hub/targets")
        assert outside[0] == 404 and "/arena" in outside[1]["hint"]
    finally:
        server.shutdown()
        server.server_close()
        state.close()


def test_root_serves_the_marked_dashboard_page(hub: tuple[str, web.Hub]) -> None:
    base, _ = hub
    if not web.PAGE.is_file():
        pytest.skip("arena_evaluation is not checked out next to _meta")
    with urllib.request.urlopen(f"{base}/", timeout=10) as page:
        html = page.read()
    assert b'<meta name="arena-hub" content="1">' in html and b"function targetsPage()" in html


def test_open_browser_runs_xdg_open_only_with_a_display(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    opened = tmp_path / "opened"
    opener = bindir / "xdg-open"
    opener.write_text(f'#!/bin/sh\necho "$1" > {opened}\n')
    opener.chmod(opener.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert web.open_browser("http://127.0.0.1:1/") == "no DISPLAY or WAYLAND_DISPLAY"
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert web.open_browser("http://127.0.0.1:8760/") is None
    deadline = time.monotonic() + 5
    while not opened.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert opened.read_text() == "http://127.0.0.1:8760/\n"
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert web.open_browser("http://127.0.0.1:8760/") == "xdg-open is not installed"


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("FileNotFoundError: [Errno 2] No such file or directory: '/opt/arena_ws/install/arena_evaluation/lib/arena_evaluation/evaluation_cli'", "no arena_evaluation dashboard in this container"),
        ("evaluation_cli: error: argument command: invalid choice: 'serve' (choose from 'list', 'status')", "predates serve --runtime"),
        ("evaluation_cli: error: unrecognized arguments: --exit-on-eof", "predates serve --runtime"),
        ("Traceback (most recent call last):\n  File x\nRuntimeError: boom\n[ros2run]: Process exited with failure 1\n", "RuntimeError: boom"),
        ("", "the dashboard exited without output"),
    ],
)
def test_explain_turns_dashboard_failures_into_one_line(output: str, expected: str) -> None:
    explained = web.explain(output)
    assert expected in explained and "\n" not in explained and len(explained) <= 200


def test_sigterm_ends_the_hub_and_removes_its_state(tmp_path: pathlib.Path) -> None:
    import subprocess

    env = {**os.environ, "XDG_RUNTIME_DIR": str(tmp_path), "ARENA_WS_DIR": str(tmp_path), "PYTHONPATH": str(pathlib.Path(web.__file__).resolve().parents[1])}
    proc = subprocess.Popen([sys.executable, "-m", "arena_cli", "web", "--port", "0", "--no-open"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    assert proc.stdout is not None and proc.stdout.readline().startswith("arena web: http://127.0.0.1:")
    assert [p.name for p in tmp_path.iterdir()] == [f"arena-web-{proc.pid}"]
    proc.terminate()
    assert proc.wait(15) == 0
    assert list(tmp_path.iterdir()) == []


def test_arena_web_is_a_listed_verb_with_its_flags() -> None:
    verb = cli.registered_verb("web")
    assert "web" in cli.SECTIONS["Attach"] and not verb.hidden
    assert verb.short.startswith("Serve the web app")
    assert {"--port", "--listen", "--prefix", "--only", "--no-open"} <= set(verb.complete.flags)


def test_hub_without_a_docker_cli_records_the_error_and_lists_nothing(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    hub = web.Hub(web.SERVE_COMMAND, None)
    try:
        hub.refresh()
    finally:
        hub.close()
    assert hub.targets == {}
    assert "docker" in hub.errors["docker"]


def test_main_refuses_a_taken_port_and_leaves_no_state(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        assert web.main(["--port", str(taken.getsockname()[1])]) == 2
    assert "pick another with --port" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def _write_exe(path: pathlib.Path, content: str) -> pathlib.Path:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_detect_engine_prefers_reachable_docker_and_falls_back_to_podman(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert web.detect_engine("docker") == "docker"
    assert web.detect_engine("podman") == "podman"
    assert web.detect_engine("auto") == "docker"

    podman_only = tmp_path / "podman_only"
    podman_only.mkdir()
    _write_exe(podman_only / "podman", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(podman_only))
    assert web.detect_engine("auto") == "podman"

    dead_docker = tmp_path / "dead_docker"
    dead_docker.mkdir()
    _write_exe(dead_docker / "docker", "#!/bin/sh\nexit 1\n")
    _write_exe(dead_docker / "podman", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(dead_docker))
    assert web.detect_engine("auto") == "podman"

    live_docker = tmp_path / "live_docker"
    live_docker.mkdir()
    _write_exe(live_docker / "docker", "#!/bin/sh\nexit 0\n")
    _write_exe(live_docker / "podman", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(live_docker))
    assert web.detect_engine("auto") == "docker"


def test_podman_engine_and_explicit_containers_discover_and_exec(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_podman = r"""#!/usr/bin/env python3
import json, os, subprocess, sys
all_c = json.loads(os.environ["FAKE_PODMAN_ALL"])
labeled = set(json.loads(os.environ["FAKE_PODMAN_LABELED"]))
args = sys.argv[1:]
if args[0] == "ps":
    print("\n".join(c["Id"] for c in all_c if c["Id"] in labeled))
elif args[0] == "inspect":
    wanted = set(args[1:])
    print(json.dumps([c for c in all_c if c["Id"] in wanted or c["Name"].lstrip("/") in wanted]))
elif args[0] == "exec":
    rest = [a for a in args[1:] if a != "-i"]
    container, script = rest[0], rest[-1].split("; ", 1)[1]
    os.environ["FAKE_CONTAINER"] = container
    sys.exit(subprocess.call(["bash", "--norc", "--noprofile", "-c", script]))
"""
    _write_exe(bindir / "podman", fake_podman.replace("#!/usr/bin/env python3", f"#!{sys.executable}"))
    stub = tmp_path / "stub_dashboard.py"
    stub.write_text(STUB_DASHBOARD)
    containers = [
        {"Id": "p1", "Name": "great_napier", "State": {"Status": "running"}, "Config": {"Env": None}},
        {"Id": "p2", "Name": "raw_gpu_1", "State": {"Status": "running"}, "Config": {"Env": ["PATH=/usr/bin"]}},
        {"Id": "p3", "Name": "raw_gpu_2", "State": {"Status": "running"}, "Config": {"Env": ["PATH=/usr/bin"]}},
    ]
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    monkeypatch.setattr(web.shutil, "which", lambda cmd: str(bindir / "podman") if cmd == "podman" else None)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("FAKE_PODMAN_ALL", json.dumps(containers))
    monkeypatch.setenv("FAKE_PODMAN_LABELED", json.dumps(["p1"]))

    state = web.Hub(f'exec {sys.executable} {stub} "$FAKE_CONTAINER"', None, engine="auto", extra_containers=["gpu=raw_gpu_1", "raw_gpu_2"])
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert state.engine == "podman"
        _, summary = _call(f"{base}/hub/targets")
        assert [(t["id"], t["kind"]) for t in summary["targets"]] == [("dev", "dev"), ("gpu", "container"), ("raw_gpu_2", "container")]
        status, payload = _call(f"{base}/t/gpu/api/runtime")
        assert status == 200 and payload["container"] == "raw_gpu_1"
    finally:
        server.shutdown()
        server.server_close()
        state.close()


def test_parse_ssh_and_url_specs_cover_all_forms_and_reject_invalid() -> None:
    s1 = web.parse_ssh_spec("inst")
    assert (s1.id, s1.kind, s1.ssh_host, s1.remote, s1.host) == ("inst", "ssh", "inst", "", "127.0.0.1")
    s2 = web.parse_ssh_spec("dell:/opt/arena/ws_s2")
    assert (s2.id, s2.ssh_host, s2.remote) == ("dell", "dell", "/opt/arena/ws_s2")
    s3 = web.parse_ssh_spec("gpu=user@gpu-box:arena-dev")
    assert (s3.id, s3.ssh_host, s3.remote) == ("gpu", "user@gpu-box", "arena-dev")
    s4 = web.parse_ssh_spec("user@gpu-box")
    assert (s4.id, s4.ssh_host, s4.remote) == ("gpu-box", "user@gpu-box", "")
    s5 = web.parse_ssh_spec("[::1]:/srv/ws")
    assert (s5.id, s5.ssh_host, s5.remote) == ("::1", "[::1]", "/srv/ws")
    for bad_ssh in ("", "=host", "host:", "name="):
        with pytest.raises(ValueError):
            web.parse_ssh_spec(bad_ssh)

    u1 = web.parse_url_spec("inst=http://10.8.0.4:8765")
    assert (u1.id, u1.kind, u1.host, u1.port, u1.base_path) == ("inst", "url", "10.8.0.4", 8765, "")
    u2 = web.parse_url_spec("dell = http://10.8.0.9:9000/sub/ ")
    assert (u2.id, u2.host, u2.port, u2.base_path) == ("dell", "10.8.0.9", 9000, "/sub")
    for bad_url in ("http://10.8.0.4:8765", "inst=https://10.8.0.4:8765", "inst=not-a-url", "=http://127.0.0.1:80"):
        with pytest.raises(ValueError):
            web.parse_url_spec(bad_url)


def test_url_targets_and_hub_runs_aggregate_across_targets_newest_first(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.server

    def make_eval_server(prefix: str, data_root: str, runs: list[dict[str, typing.Any]]) -> http.server.ThreadingHTTPServer:
        class EvalHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == f"{prefix}/api/identity":
                    body = json.dumps({"app": "arena-evaluation", "data_root": data_root, "runtime": True}).encode()
                elif self.path == f"{prefix}/api/runtime":
                    body = json.dumps({"running": True, "root": data_root}).encode()
                elif self.path == f"{prefix}/api/runs":
                    body = json.dumps({"data_root": data_root, "runs": runs}).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), EvalHandler)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return srv

    dell_runs = [
        {"run_id": "run-old", "suite": "nav", "contest": "c1", "simulator": "isaac", "created_at": "2026-12-08T09:00:00+00:00", "state": "done", "steps_total": 4, "metadata": {"tags": ["baseline"], "starred": False}},
        {"run_id": "run-mid", "suite": "nav", "contest": "c2", "simulator": "isaac", "created_at": "2026-12-09T08:00:00+00:00", "state": "running", "steps_total": 8, "metadata": {"tags": ["gpu"], "starred": True}},
    ]
    inst_runs = [
        {"run_id": "run-new", "suite": "social", "contest": "c3", "simulator": "mujoco", "created_at": "2026-12-09T11:30:00+00:00", "state": "done", "steps_total": 2, "metadata": {"notes": "latest", "starred": True}},
    ]
    srv_dell = make_eval_server("", "/srv/dell/benchmarks", dell_runs)
    srv_inst = make_eval_server("/sub", "/srv/inst/benchmarks", inst_runs)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        dead_port = unused.getsockname()[1]

    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))

    state = web.Hub(
        web.SERVE_COMMAND,
        None,
        urls=[
            f"dell=http://127.0.0.1:{srv_dell.server_address[1]}",
            f"inst=http://127.0.0.1:{srv_inst.server_address[1]}/sub",
            f"broken=http://127.0.0.1:{dead_port}",
        ],
    )
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert state.errors == {}
        status, payload = _call(f"{base}/hub/runs")
        assert status == 200
        assert [r["run_id"] for r in payload["runs"]] == ["run-new", "run-mid", "run-old"]
        assert [r["target"] for r in payload["runs"]] == ["inst", "dell", "dell"]
        assert [r["target_url"] for r in payload["runs"]] == ["/t/inst", "/t/dell", "/t/dell"]
        assert [r["target_kind"] for r in payload["runs"]] == ["url", "url", "url"]
        assert [r["data_root"] for r in payload["runs"]] == ["/srv/inst/benchmarks", "/srv/dell/benchmarks", "/srv/dell/benchmarks"]
        assert payload["runs"][0]["metadata"] == {"notes": "latest", "starred": True}
        assert list(payload["errors"]) == ["broken"]

        state.refresh()
        assert set(state.targets) == {"dell", "inst", "broken"}
        px_status, px_runs = _call(f"{base}/t/inst/api/runs")
        assert px_status == 200 and px_runs["runs"][0]["run_id"] == "run-new"
        state.stop(state.targets["dell"])
        assert _call(f"{base}/t/dell/api/runs")[0] == 200
    finally:
        server.shutdown()
        server.server_close()
        state.close()
        srv_dell.shutdown()
        srv_dell.server_close()
        srv_inst.shutdown()
        srv_inst.server_close()


def test_ssh_target_spawns_ephemeral_serve_and_local_tunnel_and_cleans_up_on_close(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    remote_stub = tmp_path / "remote_stub.py"
    remote_stub.write_text(
        r"""
import http.server, json, sys, threading

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/api/identity":
            b = json.dumps({"app": "arena-evaluation", "data_root": "/remote/benchmarks", "runtime": True}).encode()
        elif self.path == "/api/runs":
            b = json.dumps({"data_root": "/remote/benchmarks", "runs": [{"run_id": "ssh-run-1", "created_at": "2026-12-09T12:00:00+00:00", "metadata": {"host": "remote"}}]}).encode()
        else:
            b = json.dumps({"path": self.path, "running": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
print(f"viz: http://127.0.0.1:{srv.server_address[1]}/runtime", flush=True)
threading.Thread(target=srv.serve_forever, daemon=True).start()
sys.stdin.read()
"""
    )
    fake_ssh = f"""#!{sys.executable}
import os, pathlib, select, signal, socket, subprocess, sys, threading

args = sys.argv[1:]
pid_dir = pathlib.Path({str(pid_dir)!r})
if "-N" in args and "-L" in args:
    spec = args[args.index("-L") + 1]
    _, lport_s, _, rport_s = spec.split(":")
    lport, rport = int(lport_s), int(rport_s)
    (pid_dir / f"tunnel-{{os.getpid()}}").write_text(str(lport))
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", lport))
    listener.listen(16)
    stop = False
    def _end(*_):
        global stop
        stop = True
        listener.close()
    signal.signal(signal.SIGTERM, _end)
    def pump(src, dst):
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try: s.shutdown(socket.SHUT_RDWR)
                except OSError: pass
                s.close()
    while not stop:
        try:
            client, _ = listener.accept()
        except OSError:
            break
        upstream = socket.create_connection(("127.0.0.1", rport), timeout=5)
        threading.Thread(target=pump, args=(client, upstream), daemon=True).start()
        threading.Thread(target=pump, args=(upstream, client), daemon=True).start()
    sys.exit(0)
else:
    (pid_dir / f"serve-{{os.getpid()}}").write_text(args[-2])
    sys.exit(subprocess.call([{sys.executable!r}, {str(remote_stub)!r}]))
"""
    _write_exe(bindir / "ssh", fake_ssh)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))

    state = web.Hub(web.SERVE_COMMAND, None, ssh_targets=["remotebox:/opt/ws"])
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        target = state.targets["remotebox"]
        assert target.dashboard_state() == "up"
        assert target.dashboard is not None and target.tunnel is not None
        serve_pid, tunnel_pid = target.dashboard.pid, target.tunnel.pid

        _, runs = _call(f"{base}/hub/runs")
        assert [r["run_id"] for r in runs["runs"]] == ["ssh-run-1"]
        assert runs["runs"][0]["target"] == "remotebox" and runs["runs"][0]["target_kind"] == "ssh"
        status, rt = _call(f"{base}/t/remotebox/api/runtime")
        assert status == 200 and rt["running"] is True
    finally:
        server.shutdown()
        server.server_close()
        state.close()

    for pid in (serve_pid, tunnel_pid):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_remote_exec_script_resolves_podman_mounted_ws_ephemeral_image_and_explicit_container(tmp_path: pathlib.Path) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ws = tmp_path / "ws_s2"
    ws.mkdir()
    log = tmp_path / "podman.log"
    fake_podman = f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
with open({str(log)!r}, "a") as fh:
    fh.write(json.dumps(args) + "\\n")
mode = os.environ.get("PODMAN_MODE", "mounted")
if args[0] == "ps":
    print("cid-mounted" if mode == "mounted" else "")
elif args[0] == "inspect":
    print(json.dumps([{{"Id": "cid-mounted", "Mounts": [{{"Source": {str(ws.resolve())!r}, "Destination": "/opt/arena_ws"}}]}}]))
elif args[0] == "images":
    print("localhost/arena:s2-rc2\\n<none>:<none>")
"""
    _write_exe(bindir / "podman", fake_podman)
    import subprocess

    base_env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script("arena-dev", "echo ok")], env=base_env, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script(str(ws), "echo ok")], env={**base_env, "PODMAN_MODE": "mounted"}, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script(str(ws), "echo ok")], env={**base_env, "PODMAN_MODE": "ephemeral"}, check=True)

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    exec_calls = [c for c in calls if c[0] in ("exec", "run")]
    assert exec_calls[0][:3] == ["exec", "-i", "arena-dev"]
    assert exec_calls[1][:3] == ["exec", "-i", "cid-mounted"]
    assert exec_calls[2][:6] == ["run", "--rm", "-i", "--network=host", "-v", f"{ws}:/opt/arena_ws"] and exec_calls[2][6] == "localhost/arena:s2-rc2"


def test_streaming_proxy_preserves_range_206_wasm_rerun_viewer_html_grpc_web_trailers_and_head(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client
    import http.server

    rrd_bytes = b"RRF2" + bytes(range(28))
    wasm_bytes = b"\x00asm\x01\x00\x00\x00\x01\x04\x01`\x00\x00"
    viewer_html = b"<!doctype html><html><head><title>Rerun Viewer</title></head><body>canvas</body></html>"
    dash_html = b"<!doctype html><html><head><title>Arena Dashboard</title></head><body>runs</body></html>"
    grpc_body_frame = b"\x00\x00\x00\x00\x05hello\x80\x00\x00\x00\x0fgrpc-status: 0\r\n"
    seen_grpc_headers: dict[str, str] = {}
    seen_get_paths: list[str] = []

    class UpstreamHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def _reply(self, code: int, ctype: str, data: bytes, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            seen_get_paths.append(self.path)
            if self.path == "/api/identity":
                self._reply(200, "application/json", json.dumps({"app": "arena-evaluation", "data_root": "/tmp", "runtime": False}).encode())
            elif self.path == "/api/runs":
                self._reply(200, "application/json", json.dumps({"data_root": "/tmp", "runs": []}).encode())
            elif self.path in ("/", "/runs/r1"):
                self._reply(200, "text/html; charset=utf-8", dash_html)
            elif self.path == "/api/rerun/viewer":
                self._reply(307, "text/plain", b"", {"Location": "/api/rerun/viewer/"})
            elif self.path in ("/api/rerun/viewer/", "/api/rerun/viewer/index.html"):
                self._reply(200, "text/html; charset=utf-8", viewer_html)
            elif self.path == "/api/rerun/viewer/re_viewer_bg.wasm":
                self._reply(200, "application/wasm", wasm_bytes)
            elif self.path == "/api/runs/r1/episodes/e0/replay.rrd":
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[len("bytes=") :].split("-", 1)
                    start, end = int(start_s), int(end_s)
                    part = rrd_bytes[start : end + 1]
                    self._reply(206, "application/octet-stream", part, {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{len(rrd_bytes)}"})
                else:
                    self._reply(200, "application/octet-stream", rrd_bytes, {"Accept-Ranges": "bytes"})
            else:
                self._reply(404, "application/json", b"{}")

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            for key in ("Content-Type", "Accept", "X-Grpc-Web", "Grpc-Timeout", "X-User-Agent"):
                if val := self.headers.get(key):
                    seen_grpc_headers[key.lower()] = val
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/grpc-web+proto")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Trailer", "grpc-status")
            self.send_header("Access-Control-Expose-Headers", "grpc-status,grpc-message")
            self.end_headers()
            first, second = grpc_body_frame[:10], grpc_body_frame[10:]
            for chunk in (first, second):
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\ngrpc-status: 0\r\n\r\n")
            self.wfile.flush()

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    threading.Thread(target=upstream.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))

    state = web.Hub(web.SERVE_COMMAND, None, urls=[f"viz=http://127.0.0.1:{upstream.server_address[1]}"])
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    host, port = "127.0.0.1", server.server_address[1]
    base = f"http://{host}:{port}"
    try:
        # 1. Dashboard HTML is marked, Rerun viewer HTML under /api/rerun/viewer/ (including trailing slash!) is NOT marked
        with urllib.request.urlopen(f"{base}/t/viz", timeout=10) as resp:
            assert b'<meta name="arena-hub" content="1">' in resp.read()
        with urllib.request.urlopen(f"{base}/t/viz/runs/r1", timeout=10) as resp:
            assert b'<meta name="arena-hub" content="1">' in resp.read()
        with urllib.request.urlopen(f"{base}/t/viz/api/rerun/viewer/", timeout=10) as resp:
            assert resp.status == 200 and resp.read() == viewer_html
        assert "/api/rerun/viewer/" in seen_get_paths and "/api/rerun/viewer" not in seen_get_paths
        with urllib.request.urlopen(f"{base}/t/viz/api/rerun/viewer/index.html", timeout=10) as resp:
            assert resp.read() == viewer_html

        # 2. Binary .wasm preserves MIME type and exact bytes
        with urllib.request.urlopen(f"{base}/t/viz/api/rerun/viewer/re_viewer_bg.wasm", timeout=10) as resp:
            assert resp.headers.get("Content-Type") == "application/wasm"
            assert resp.read() == wasm_bytes

        # 3. Range request returns 206 Partial Content with Content-Range and exact slice
        range_req = urllib.request.Request(f"{base}/t/viz/api/runs/r1/episodes/e0/replay.rrd", headers={"Range": "bytes=4-11"})
        with urllib.request.urlopen(range_req, timeout=10) as resp:
            assert resp.status == 206
            assert resp.headers.get("Content-Range") == f"bytes 4-11/{len(rrd_bytes)}"
            assert resp.headers.get("Accept-Ranges") == "bytes"
            assert resp.read() == rrd_bytes[4:12]

        # 4. HEAD request returns Content-Length and zero body bytes
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("HEAD", "/t/viz/api/runs/r1/episodes/e0/replay.rrd")
        head_resp = conn.getresponse()
        assert head_resp.status == 200
        assert head_resp.getheader("Content-Length") == str(len(rrd_bytes))
        assert head_resp.read() == b""
        conn.close()

        # 5. gRPC-Web streaming forwards headers and preserves both 0x80 trailer frame and HTTP chunk trailer
        with socket.create_connection((host, port), timeout=10) as raw_sock:
            req = (
                "POST /t/viz/api/rerun/live/60/0/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Content-Type: application/grpc-web+proto\r\n"
                "Accept: application/grpc-web+proto\r\n"
                "X-Grpc-Web: 1\r\n"
                "Grpc-Timeout: 30S\r\n"
                "X-User-Agent: grpc-web-javascript/0.1\r\n"
                "Content-Length: 5\r\n\r\n"
            ).encode("iso-8859-1") + b"\x00\x00\x00\x00\x00"
            raw_sock.sendall(req)
            chunks: list[bytes] = []
            while part := raw_sock.recv(16384):
                chunks.append(part)
        wire = b"".join(chunks)
        assert seen_grpc_headers == {
            "content-type": "application/grpc-web+proto",
            "accept": "application/grpc-web+proto",
            "x-grpc-web": "1",
            "grpc-timeout": "30S",
            "x-user-agent": "grpc-web-javascript/0.1",
        }
        assert b"Content-Type: application/grpc-web+proto\r\n" in wire
        assert b"grpc-status: 0\r\n" in wire
        assert wire.endswith(b"0\r\ngrpc-status: 0\r\n\r\n")
    finally:
        server.shutdown()
        server.server_close()
        state.close()
        upstream.shutdown()
        upstream.server_close()


def test_default_page_falls_back_to_importable_arena_evaluation_package(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_repo = tmp_path / "standalone_repo"
    empty_repo.mkdir()
    site_pkgs = tmp_path / "site_pkgs"
    bench_pkg = site_pkgs / "arena_evaluation" / "benchmark"
    bench_pkg.mkdir(parents=True)
    (site_pkgs / "arena_evaluation" / "__init__.py").write_text("")
    (bench_pkg / "__init__.py").write_text("")
    installed_html = bench_pkg / "dashboard.html"
    installed_html.write_text("<html><head><title>installed</title></head></html>")

    monkeypatch.syspath_prepend(str(site_pkgs))
    assert web._default_page(empty_repo) == installed_html.resolve()

    repo_html = empty_repo / "arena_evaluation" / "arena_evaluation" / "arena_evaluation" / "benchmark" / "dashboard.html"
    repo_html.parent.mkdir(parents=True)
    repo_html.write_text("<html><head><title>repo</title></head></html>")
    assert web._default_page(empty_repo) == repo_html


def test_ssh_and_container_specs_extract_data_root_without_colliding_with_user_at_host() -> None:
    s1 = web.parse_ssh_spec("s2=user@gpu-box:arena-dev#data=/srv/campaigns/s2")
    assert (s1.id, s1.ssh_host, s1.remote, s1.data_dir) == ("s2", "user@gpu-box", "arena-dev", "/srv/campaigns/s2")
    assert "#data=/srv/campaigns/s2" in s1.container

    s2 = web.parse_ssh_spec("user@gpu-box#data=~/studies/run_root")
    assert (s2.id, s2.ssh_host, s2.remote, s2.data_dir) == ("gpu-box", "user@gpu-box", "", "~/studies/run_root")

    s3 = web.parse_ssh_spec("[::1]:/opt/ws#data=/mnt/ext_data")
    assert (s3.id, s3.ssh_host, s3.remote, s3.data_dir) == ("::1", "[::1]", "/opt/ws", "/mnt/ext_data")

    for bad in ("host#", "host#data=", "host#other=/tmp", "#data=/tmp", "host#data=/a#data=/b"):
        with pytest.raises(ValueError):
            web.parse_ssh_spec(bad)

    c1 = web.parse_container_entry("study=great_napier#data=/srv/study_a")
    assert c1 == ("study", "great_napier", "/srv/study_a")
    assert web.parse_container_spec("study=great_napier#data=/srv/study_a") == ("study", "great_napier")
    c2 = web.parse_container_entry("great_napier#data=/srv/study_b")
    assert c2 == (None, "great_napier", "/srv/study_b")
    for bad_c in ("c#", "c#data=", "c#root=/x", "#data=/x"):
        with pytest.raises(ValueError):
            web.parse_container_entry(bad_c)

    target = web.Target(container="box", name="study", kind="container", state="running", engine="podman", data_dir="/srv/study_a")
    argv = target.exec_argv(web.SERVE_COMMAND, stdin=True)
    assert argv[:6] == ["podman", "exec", "-i", "-e", "ARENA_BENCHMARKS_ROOT=/srv/study_a", "box"]
    assert 'export ARENA_BENCHMARKS_ROOT="$_b"' in argv[-1] and '--data-root "$_b"' in argv[-1]


def test_remote_exec_script_injects_benchmarks_root_and_falls_back_when_unmounted_or_lane(tmp_path: pathlib.Path) -> None:
    import subprocess

    bindir = tmp_path / "bin"
    bindir.mkdir()
    ws = tmp_path / "ws"
    (ws / "src" / "Arena" / "arena_evaluation" / "arena_evaluation").mkdir(parents=True)
    ext_data = tmp_path / "campaigns" / "s2"
    ext_data.mkdir(parents=True)
    log = tmp_path / "calls.jsonl"

    fake_podman = f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
mode = os.environ.get("TEST_MODE", "exec_mounted")
ws_src = {str(ws.resolve())!r}
containers = {{
    "cid-dev": {{"Id": "cid-dev", "HostConfig": {{"AutoRemove": False}}, "Config": {{"Cmd": ["bash"], "Env": []}}, "Mounts": [{{"Source": ws_src, "Destination": "/opt/arena_ws"}}]}},
    "cid-rm-lane": {{"Id": "cid-rm-lane", "HostConfig": {{"AutoRemove": True}}, "Config": {{"Cmd": ["bash"], "Env": []}}, "Mounts": [{{"Source": ws_src, "Destination": "/opt/arena_ws"}}]}},
    "cid-fork-lane": {{"Id": "cid-fork-lane", "HostConfig": {{"AutoRemove": False}}, "Config": {{"Cmd": ["bash"], "Env": ["ARENA_FORK=lane1"]}}, "Mounts": [{{"Source": ws_src, "Destination": "/opt/arena_ws"}}]}},
    "cid-cmd-lane": {{"Id": "cid-cmd-lane", "HostConfig": {{"AutoRemove": False}}, "Config": {{"Cmd": ["bash", "-lc", "ros2 launch arena_bringup start_arena.launch.py"], "Env": []}}, "Mounts": [{{"Source": ws_src, "Destination": "/opt/arena_ws"}}]}},
}}
if args[0] == "ps":
    if mode in ("exec_mounted", "exec_unmounted"):
        print("cid-dev")
    elif mode == "lanes_only":
        print("cid-rm-lane\\ncid-fork-lane\\ncid-cmd-lane")
    elif mode == "lanes_plus_dev":
        print("cid-rm-lane\\ncid-fork-lane\\ncid-cmd-lane\\ncid-dev")
    else:
        print("")
elif args[0] == "inspect":
    cid = args[-1]
    print(json.dumps([containers[cid]] if cid in containers else []))
elif args[0] == "images":
    print("localhost/arena:s2-rc2")
elif args[0] == "exec" and "test" in args and "-d" in args:
    sys.exit(0 if mode in ("exec_mounted", "lanes_plus_dev") else 1)
elif args[0] in ("exec", "run"):
    with open({str(log)!r}, "a") as fh:
        fh.write(json.dumps({{"kind": args[0], "args": args[1:]}}) + "\\n")
"""
    _write_exe(bindir / "podman", fake_podman)

    fake_py = f"""#!{sys.executable}
import json, os, sys
with open({str(log)!r}, "a") as fh:
    fh.write(json.dumps({{"kind": "py_fallback", "ARENA_BENCHMARKS_ROOT": os.environ.get("ARENA_BENCHMARKS_ROOT"), "argv": sys.argv[1:]}}) + "\\n")
"""
    venv_bin = ws / "src" / "Arena" / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    _write_exe(venv_bin / "python3", fake_py)

    base_env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    serve_cmd = web.SERVE_COMMAND
    resolved_ext = str(ext_data.resolve())

    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script("arena-dev", serve_cmd, "~/campaigns/s2")], env={**base_env, "TEST_MODE": "exec_mounted"}, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script("arena-dev", serve_cmd, "~/campaigns/s2")], env={**base_env, "TEST_MODE": "exec_unmounted"}, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script(str(ws), serve_cmd, str(ext_data))], env={**base_env, "TEST_MODE": "exec_mounted"}, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script(str(ws), serve_cmd, str(ext_data))], env={**base_env, "TEST_MODE": "exec_unmounted"}, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script(str(ws), serve_cmd, str(ext_data))], env={**base_env, "TEST_MODE": "lanes_only"}, check=True)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script("", serve_cmd, "")], env={**base_env, "TEST_MODE": "lanes_plus_dev"}, check=True)

    no_engine_env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    py_ws = tmp_path / "py_ws"
    (py_ws / "src" / "Arena" / "arena_evaluation" / "arena_evaluation").mkdir(parents=True)
    py_venv = py_ws / "src" / "Arena" / ".venv" / "bin"
    py_venv.mkdir(parents=True)
    _write_exe(py_venv / "python3", fake_py)
    subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", web.remote_exec_script(str(py_ws), serve_cmd, "~/campaigns/s2")], env=no_engine_env, check=True)

    bare_script = web.remote_exec_script(str(ws), 'printf "%s" "$ARENA_BENCHMARKS_ROOT"', "~/campaigns/s2").replace("/opt/ros/jazzy/setup.bash", str(tmp_path / "fake_ros_setup.bash"))
    (tmp_path / "fake_ros_setup.bash").write_text("export ARENA_DATA_DIR=/ws_default\n")
    (ws / "install").mkdir(exist_ok=True)
    (ws / "install" / "setup.bash").write_text("export ARENA_DATA_DIR=/ws_default\n")
    bare_res = subprocess.run(["/bin/bash", "--norc", "--noprofile", "-c", bare_script], env=no_engine_env, capture_output=True, text=True, check=True)
    assert bare_res.stdout == resolved_ext

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert records[0]["kind"] == "exec" and "arena-dev" in records[0]["args"] and f"ARENA_BENCHMARKS_ROOT={resolved_ext}" in records[0]["args"]
    assert records[1]["kind"] == "run" and f"{resolved_ext}:{resolved_ext}" in records[1]["args"] and f"ARENA_BENCHMARKS_ROOT={resolved_ext}" in records[1]["args"]
    assert records[2]["kind"] == "exec" and "cid-dev" in records[2]["args"] and f"ARENA_BENCHMARKS_ROOT={resolved_ext}" in records[2]["args"]
    assert records[3]["kind"] == "run" and f"{resolved_ext}:{resolved_ext}" in records[3]["args"] and f"{ws}:/opt/arena_ws" in records[3]["args"]
    assert records[4]["kind"] == "run" and all(lane not in records[4]["args"] for lane in ("cid-rm-lane", "cid-fork-lane", "cid-cmd-lane"))
    assert records[5]["kind"] == "exec" and "cid-dev" in records[5]["args"]
    assert records[6]["kind"] == "py_fallback" and records[6]["ARENA_BENCHMARKS_ROOT"] == resolved_ext and "--data-root" in records[6]["argv"]


def test_multiple_named_ssh_targets_on_same_host_serve_distinct_data_roots(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    remote_stub = tmp_path / "remote_multi_stub.py"
    remote_stub.write_text(
        r"""
import http.server, json, os, sys, threading

data_root = os.environ.get("ARENA_BENCHMARKS_ROOT") or (os.environ.get("ARENA_DATA_DIR", "/default/ws/data") + "/benchmarks")
run_id = "campaign-run" if "campaign" in data_root else "default-run"

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/api/identity":
            b = json.dumps({"app": "arena-evaluation", "data_root": data_root, "runtime": False}).encode()
        elif self.path == "/api/runs":
            b = json.dumps({"data_root": data_root, "runs": [{"run_id": run_id, "created_at": "2026-12-09T14:00:00+00:00"}]}).encode()
        else:
            b = json.dumps({"running": False}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
print(f"viz: http://127.0.0.1:{srv.server_address[1]}/", flush=True)
threading.Thread(target=srv.serve_forever, daemon=True).start()
sys.stdin.read()
"""
    )
    ws = tmp_path / "ws"
    (ws / "src" / "Arena" / "arena_evaluation" / "arena_evaluation").mkdir(parents=True)
    venv_bin = ws / "src" / "Arena" / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    _write_exe(venv_bin / "python3", f"#!{sys.executable}\nimport os, sys\nos.execv({sys.executable!r}, [{sys.executable!r}, {str(remote_stub)!r}])\n")

    fake_ssh = f"""#!{sys.executable}
import os, signal, socket, subprocess, sys, threading

args = sys.argv[1:]
if "-N" in args and "-L" in args:
    _, lport_s, _, rport_s = args[args.index("-L") + 1].split(":")
    lport, rport = int(lport_s), int(rport_s)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", lport))
    listener.listen(16)
    stop = False
    def _end(*_):
        global stop
        stop = True
        listener.close()
    signal.signal(signal.SIGTERM, _end)
    def pump(src, dst):
        try:
            while d := src.recv(65536):
                dst.sendall(d)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try: s.shutdown(socket.SHUT_RDWR)
                except OSError: pass
                s.close()
    while not stop:
        try:
            c, _ = listener.accept()
        except OSError:
            break
        u = socket.create_connection(("127.0.0.1", rport), timeout=5)
        threading.Thread(target=pump, args=(c, u), daemon=True).start()
        threading.Thread(target=pump, args=(u, c), daemon=True).start()
    sys.exit(0)
else:
    sys.exit(subprocess.call(["/bin/bash", "--norc", "--noprofile", "-c", args[-1]], env={{"PATH": "/usr/bin:/bin", "HOME": {str(tmp_path)!r}}}))
"""
    _write_exe(bindir / "ssh", fake_ssh)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))

    with pytest.raises(ValueError, match="duplicate target name"):
        web.Hub(web.SERVE_COMMAND, None, ssh_targets=[f"user@box:{ws}", f"user@box:{ws}#data=/srv/campaign_s2"])

    state = web.Hub(
        web.SERVE_COMMAND,
        None,
        ssh_targets=[
            f"box_main=user@box:{ws}",
            f"box_campaign=user@box:{ws}#data=/srv/campaign_s2",
        ],
    )
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert state.targets["box_main"].data_root == f"{ws}/data/benchmarks"
        assert state.targets["box_campaign"].data_root == "/srv/campaign_s2"
        status, payload = _call(f"{base}/hub/runs")
        assert status == 200
        by_target = {r["target"]: (r["run_id"], r["data_root"]) for r in payload["runs"]}
        assert by_target == {
            "box_main": ("default-run", f"{ws}/data/benchmarks"),
            "box_campaign": ("campaign-run", "/srv/campaign_s2"),
        }
    finally:
        server.shutdown()
        server.server_close()
        state.close()


def test_hub_routes_root_rerun_grpc_web_streams_by_referer_cookie_and_prefix(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.server

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    seen: list[tuple[str, str, bytes]] = []

    def _make_target_dashboard(tag: str) -> http.server.ThreadingHTTPServer:
        class _DashHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/api/rerun/viewer/"):
                    body = b"<!doctype html><html><body>viewer</body></html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                payload = json.dumps({"app": "arena-evaluation", "data_root": f"/{tag}", "runtime": False, "runs": []}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((tag, self.path, raw))
                self.send_response(200)
                self.send_header("Content-Type", "application/grpc-web+proto")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                msg = f"{tag}:{self.path}".encode()
                for chunk in (b"\x00" + len(msg).to_bytes(4, "big") + msg, b"\x80\x00\x00\x00\x0fgrpc-status: 0\r\n"):
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DashHandler)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return srv

    dash_a = _make_target_dashboard("w_a")
    dash_b = _make_target_dashboard("w_b")
    state = web.Hub(
        web.SERVE_COMMAND,
        None,
        urls=[
            f"w_a=http://127.0.0.1:{dash_a.server_address[1]}",
            f"w_b=http://127.0.0.1:{dash_b.server_address[1]}",
        ],
    )
    server = web.HubServer(("127.0.0.1", 0), state, prefix="/arena")
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    host_base = f"http://127.0.0.1:{server.server_address[1]}"
    grpc_url = f"{host_base}/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages"
    try:
        unrouted = urllib.request.Request(
            grpc_url,
            data=b"\x00\x00\x00\x00\x00",
            headers={"Content-Type": "application/grpc-web+proto", "X-Grpc-Web": "1"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(unrouted, timeout=5)
        assert exc_info.value.code == 400

        with urllib.request.urlopen(f"{host_base}/arena/t/w_a/api/rerun/viewer/?url=rerun%2Bhttp%3A%2F%2Flocalhost%2Fproxy&domain_id=90&env_id=0", timeout=5) as viewer_resp:
            assert viewer_resp.status == 200
            set_cookie = viewer_resp.headers.get("Set-Cookie") or ""
            assert "arena_rerun_hub=w_a:90:0" in set_cookie

        req_a = urllib.request.Request(
            grpc_url,
            data=b"\x00\x00\x00\x00\x00",
            headers={
                "Content-Type": "application/grpc-web+proto",
                "X-Grpc-Web": "1",
                "Referer": f"{host_base}/arena/t/w_a/api/rerun/viewer/?url=rerun%2Bhttp%3A%2F%2Flocalhost%2Fproxy&domain_id=90&env_id=0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_a, timeout=5) as resp_a:
            assert resp_a.status == 200
            assert resp_a.headers.get("Content-Type") == "application/grpc-web+proto"
            assert b"w_a:/api/rerun/live/90/0/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages" in resp_a.read()

        req_b_cookie = urllib.request.Request(
            grpc_url,
            data=b"\x00\x00\x00\x00\x00",
            headers={
                "Content-Type": "application/grpc-web+proto",
                "X-Grpc-Web": "1",
                "Cookie": "arena_rerun_hub=w_b:91:2",
            },
            method="POST",
        )
        with urllib.request.urlopen(req_b_cookie, timeout=5) as resp_b:
            assert resp_b.status == 200
            assert b"w_b:/api/rerun/live/91/2/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages" in resp_b.read()

        assert seen == [
            ("w_a", "/api/rerun/live/90/0/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages", b"\x00\x00\x00\x00\x00"),
            ("w_b", "/api/rerun/live/91/2/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages", b"\x00\x00\x00\x00\x00"),
        ]
    finally:
        server.shutdown()
        server.server_close()
        state.close()
        dash_a.shutdown()
        dash_a.server_close()
        dash_b.shutdown()
        dash_b.server_close()


def _slow_dashboard(delay_s: float) -> http.server.ThreadingHTTPServer:
    class _SlowHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path.startswith("/slow"):
                time.sleep(delay_s)
            payload = json.dumps({"app": "arena-evaluation", "path": self.path, "runtime": False, "runs": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return srv


def test_proxy_answers_504_on_a_slow_dashboard_and_keeps_it_connected(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(web, "PROXY_HEADER_TIMEOUT_S", 0.3)
    dash = _slow_dashboard(1.5)
    state = web.Hub(web.SERVE_COMMAND, None, urls=[f"slow=http://127.0.0.1:{dash.server_address[1]}"])
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    stopped: list[str] = []
    original_stop = state.stop
    monkeypatch.setattr(state, "stop", lambda target: (stopped.append(target.id), original_stop(target)))
    try:
        code, body = _call(f"{base}/t/slow/slow/replay")
        assert code == 504
        assert "keeps running" in body["hint"]
        assert stopped == []
        assert state.target("slow").dashboard_state() == "up"
        code, body = _call(f"{base}/t/slow/api/identity")
        assert code == 200 and body["path"] == "/api/identity"
    finally:
        server.shutdown()
        server.server_close()
        state.close()
        dash.shutdown()
        dash.server_close()


def test_proxy_streams_a_body_slower_than_the_header_timeout(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import http.server

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(web, "PROXY_HEADER_TIMEOUT_S", 0.3)

    class _TrickleHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/api/identity":
                payload = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", "6")
            self.end_headers()
            for part in (b"ab", b"cd", b"ef"):
                self.wfile.write(part)
                self.wfile.flush()
                time.sleep(0.4)

    dash = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrickleHandler)
    threading.Thread(target=dash.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    state = web.Hub(web.SERVE_COMMAND, None, urls=[f"tr=http://127.0.0.1:{dash.server_address[1]}"])
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/t/tr/api/runs/r/episodes/e/replay.rrd", timeout=10) as resp:
            assert resp.read() == b"abcdef"
    finally:
        server.shutdown()
        server.server_close()
        state.close()
        dash.shutdown()
        dash.server_close()


def test_proxy_keeps_a_live_dashboard_that_drops_a_request_and_stops_one_that_refuses(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    dash = _slow_dashboard(0.0)
    port = dash.server_address[1]
    state = web.Hub(web.SERVE_COMMAND, None, urls=[f"d=http://127.0.0.1:{port}"])
    server = web.HubServer(("127.0.0.1", 0), state)
    state.start()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _call(f"{base}/t/d/api/identity")[0] == 200
        dash.shutdown()
        dash.server_close()
        with socket.socket() as dropper:
            dropper.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            dropper.bind(("127.0.0.1", port))
            dropper.listen()

            dropper.settimeout(0.1)
            dropping = threading.Event()
            dropping.set()

            def drop_all() -> None:
                while dropping.is_set():
                    with contextlib.suppress(OSError):
                        conn, _ = dropper.accept()
                        conn.recv(65536)
                        conn.close()

            threading.Thread(target=drop_all, daemon=True).start()
            code, body = _call(f"{base}/t/d/api/x")
            assert code == 502 and "did not answer" in body["error"]
            assert state.target("d").connected
            dropping.clear()
            time.sleep(0.2)
        code, body = _call(f"{base}/t/d/api/x")
        assert code == 502
        assert not state.target("d").connected
    finally:
        server.shutdown()
        server.server_close()
        state.close()


def test_backend_gone_tells_a_dead_or_refusing_dashboard_from_a_slow_one() -> None:
    import subprocess as sp

    alive = sp.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    dead = sp.Popen([sys.executable, "-c", "pass"])
    dead.wait(5)
    try:
        target = web.Target(container="c", name="c", kind="container", state="running", dashboard=typing.cast(typing.Any, alive))
        assert web._backend_gone(target, ConnectionRefusedError()) is True
        assert web._backend_gone(target, TimeoutError()) is False
        assert web._backend_gone(target, ConnectionResetError()) is False
        target.dashboard = typing.cast(typing.Any, dead)
        assert web._backend_gone(target, ConnectionResetError()) is True
        url_target = web.parse_url_spec("u=http://127.0.0.1:9")
        assert web._backend_gone(url_target, OSError("closed before headers")) is False
    finally:
        alive.kill()
        alive.wait(5)
