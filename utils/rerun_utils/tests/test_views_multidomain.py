from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from rerun_utils import views

STAND_IN = """#!/usr/bin/env python3
import os, pathlib, signal, socket, sys, time
args = dict(a.split(":=", 1) for a in sys.argv[1:] if ":=" in a)
ports = [int(args["web_port"]), int(args["grpc_port"])]
if "DomainMarker" in os.environ:
    pathlib.Path(os.environ["DomainMarker"]).write_text(os.environ.get("ROS_DOMAIN_ID", ""))
if "ArgsMarker" in os.environ:
    pathlib.Path(os.environ["ArgsMarker"]).write_text(" ".join(sys.argv[1:]))
socks = []
for port in ports:
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen()
    socks.append(s)
if os.environ.get("IGNORE_SIGINT") == "1":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
else:
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
while True:
    time.sleep(0.05)
"""


@pytest.fixture()
def isolated_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    state_root = tmp_path / "arena-viz"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "ros2"
    script.write_text(STAND_IN)
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(views, "STATE_ROOT", state_root)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ["PATH"]}")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "log"))
    yield tmp_path
    if state_root.is_dir():
        for dom_dir in state_root.iterdir():
            if dom_dir.name.isdigit():
                for v in views.load_all(domain_id=int(dom_dir.name)):
                    views.stop(v.env_id, domain_id=int(dom_dir.name), grace_s=0.1)


def test_resolve_domain_id_and_default_state_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    assert views.resolve_domain_id() == 0
    assert views.resolve_domain_id(None) == 0
    assert views.resolve_domain_id(17) == 17
    assert views.state_dir() == Path("/tmp/arena-viz/0")
    assert views.state_dir(17) == Path("/tmp/arena-viz/17")

    monkeypatch.setenv("ROS_DOMAIN_ID", "9")
    assert views.resolve_domain_id() == 9
    assert views.resolve_domain_id(0) == 0
    assert views.state_dir() == Path("/tmp/arena-viz/9")


def test_view_deserializes_legacy_json_without_domain_id_and_ignores_unknown_keys(isolated_views: Path) -> None:
    del isolated_views
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        dom_dir = views.state_dir(0)
        dom_dir.mkdir(parents=True, exist_ok=True)
        legacy_payload = {
            "env_id": 2,
            "ns": "/env_2",
            "pid": sleeper.pid,
            "started": views._start_time(sleeper.pid),
            "web_port": 9092,
            "grpc_port": 9878,
            "log": "/tmp/legacy.log",
            "future_extra_field": "ignored",
        }
        (dom_dir / "env_2.json").write_text(json.dumps(legacy_payload))

        loaded = views.load(2, domain_id=0)
        assert loaded is not None
        assert loaded.domain_id == 0
        assert loaded.env_id == 2
        assert loaded.public()["domain_id"] == 0
        assert loaded.public()["alive"] is True
    finally:
        views.stop(2, domain_id=0, grace_s=0.1)
        sleeper.wait(timeout=5)


def test_multidomain_spawn_list_forget_and_stop_isolation(isolated_views: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker_11 = isolated_views / "dom11.txt"
    marker_22 = isolated_views / "dom22.txt"

    monkeypatch.setenv("ROS_DOMAIN_ID", "0")
    monkeypatch.setenv("DomainMarker", str(marker_11))
    v11 = views.spawn(0, "/arena/env_0", domain_id=11)
    assert v11.domain_id == 11
    assert marker_11.read_text() == "11"
    assert (views.state_dir(11) / "env_0.json").is_file()

    # Idempotent spawn returns the live view on the same domain without starting a second bridge.
    v11_again = views.spawn(0, "/arena/env_0", domain_id=11)
    assert v11_again.pid == v11.pid

    # Same env_id on a different domain_id is completely isolated.
    monkeypatch.setenv("DomainMarker", str(marker_22))
    v22 = views.spawn(0, "/arena/env_0", domain_id=22)
    assert v22.domain_id == 22
    assert v22.pid != v11.pid
    assert marker_22.read_text() == "22"

    assert [v.pid for v in views.load_all(domain_id=0)] == []
    assert [v.pid for v in views.load_all(domain_id=11)] == [v11.pid]
    assert [v.pid for v in views.load_all(domain_id=22)] == [v22.pid]

    # Stopping (domain 11, env 0) leaves (domain 22, env 0) untouched.
    assert views.stop(0, domain_id=11, grace_s=1.0) is True
    assert views.stop(0, domain_id=11, grace_s=1.0) is False
    assert views.load(0, domain_id=11) is None
    assert not (views.state_dir(11) / "env_0.json").exists()

    still_up = views.load(0, domain_id=22)
    assert still_up is not None and still_up.alive
    assert views.stop(0, domain_id=22, grace_s=1.0) is True
    assert views.load(0, domain_id=22) is None


def test_stop_escalates_past_ignored_sigint(isolated_views: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    del isolated_views
    monkeypatch.setenv("IGNORE_SIGINT", "1")
    v = views.spawn(3, "/env_3", domain_id=31)
    assert v.alive
    assert views.stop(3, domain_id=31, grace_s=0.15) is True
    assert not v.alive
    assert views.load(3, domain_id=31) is None


def test_an_on_demand_view_ends_itself_once_idle_unless_the_caller_says_otherwise(isolated_views: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = isolated_views / "args.txt"
    monkeypatch.setenv("ArgsMarker", str(marker))
    views.spawn(4, "/env_4", domain_id=41)
    assert f"idle_timeout_s:={views.IDLE_TIMEOUT_S}" in marker.read_text().split()
    views.spawn(5, "/env_5", extras=["idle_timeout_s:=0", "max_rate_hz:=10.0"], domain_id=41)
    args = marker.read_text().split()
    assert [a for a in args if a.startswith("idle_timeout_s:=")] == ["idle_timeout_s:=0"]
    assert "max_rate_hz:=10.0" in args
