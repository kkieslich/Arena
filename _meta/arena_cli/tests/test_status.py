"""Tests for `arena status`: records, the store, the CLI, the TensorBoard reader and the served page."""

import base64
import http.client
import json
import os
import pathlib
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator

import pytest

from arena_cli.status import emit, make
from arena_cli.status.__main__ import main
from arena_cli.status.record import KEEP_FINISHED_S, KEEP_STALE_S, Store, validate
from arena_cli.status.samplers import sample
from arena_cli.status.samplers.splat import scan_events
from arena_cli.status.serve import Auth, make_handler, UnixHTTPServer

META = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def store(tmp_path: pathlib.Path) -> Store:
    return Store(str(tmp_path / "status"))


def test_make_sets_id_and_drops_empty_fields() -> None:
    r = make("splat.train", "office9", "running", progress={"done": 1, "total": 2}, metrics={}, parent=None)
    assert r["id"] == "splat.train/office9"
    assert "metrics" not in r and "parent" not in r
    with pytest.raises(ValueError):
        make("splat.train", "x", "exploded")


def test_validate_rejects_missing_keys() -> None:
    with pytest.raises(ValueError):
        validate({"kind": "a", "state": "ok"})
    assert validate({"kind": "a", "name": "b", "state": "ok"})["id"] == "a/b"


def test_put_upserts_and_replace_drops_unreported(store: Store) -> None:
    emit("scan.upload", "s1", "running", store=store)
    emit("scan.upload", "s1", "done", store=store)
    store.replace([make("gpu", "g0", "ok"), make("gpu", "g1", "ok")], "sampler.host.gpus", "dell")
    store.replace([make("gpu", "g0", "running")], "sampler.host.gpus", "dell")
    recs = {r["id"]: r for r in store.load()}
    assert recs["scan.upload/s1"]["state"] == "done"
    assert recs["gpu/g0"]["state"] == "running" and "gpu/g1" not in recs
    assert recs["gpu/g0"]["host"] == "dell" and recs["gpu/g0"]["source"] == "sampler.host.gpus"


def test_live_record_goes_stale_and_finished_one_is_pruned(store: Store) -> None:
    emit("splat.train", "live", "running", ttl_s=10, store=store)
    emit("splat.train", "old", "done", store=store)
    later = time.time() + 60
    by = {r["name"]: r for r in store.load(later)}
    assert by["live"]["stale"] and not by["old"]["stale"]
    now = time.time()
    assert store.prune(now + KEEP_STALE_S + 1) == 1
    assert [r["name"] for r in store.load()] == ["old"]
    assert store.prune(now + KEEP_FINISHED_S + 1) == 1
    assert store.load() == []


def test_cli_emit_and_ingest(store: Store, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "x.log"
    log.write_text("a\n\nb\rc\n")
    main(["--store", str(tmp_path / "status"), "emit", "splat.stage", "office9", "running", "--progress", "3/4:photos", "--metric", "psnr=27.5", "--field", "gpu=1", "--log-file", str(log)])
    batch = {"host": "laptop", "batches": [{"source": "sampler.scan.server", "records": [make("scan.server", "kkvio", "up")]}]}
    monkeypatch.setattr(sys, "stdin", type("S", (), {"buffer": type("B", (), {"read": lambda self, n: json.dumps(batch).encode()})()})())
    main(["--store", str(tmp_path / "status"), "ingest", "--source", "laptop"])
    recs = {r["id"]: r for r in store.load()}
    st = recs["splat.stage/office9"]
    assert st["progress"] == {"done": 3.0, "total": 4.0, "unit": "photos"}
    assert st["metrics"] == {"psnr": 27.5} and st["fields"] == {"gpu": "1"} and st["log"] == ["a", "b", "c"]
    assert recs["scan.server/kkvio"]["host"] == "laptop" and recs["scan.server/kkvio"]["source"] == "laptop.sampler.scan.server"
    main(["--store", str(tmp_path / "status"), "list"])
    assert "kkvio" in capsys.readouterr().out


def test_failing_sampler_becomes_a_failed_record(monkeypatch: pytest.MonkeyPatch) -> None:
    from arena_cli.status import samplers

    def broken(ctx: dict[str, object]) -> list[dict[str, object]]:
        raise RuntimeError("boom")

    monkeypatch.setattr(samplers, "profiles", lambda: {"t": [broken]})
    out = sample("t")
    (recs,) = out.values()
    assert recs[0]["kind"] == "status.sampler" and recs[0]["state"] == "failed" and "boom" in recs[0]["summary"]


def _event(wall: float, step: int, scalars: dict[str, float]) -> bytes:
    def ld(field: int, payload: bytes) -> bytes:
        return bytes([field << 3 | 2, len(payload)]) + payload

    summary = b"".join(ld(1, ld(1, tag.encode()) + bytes([2 << 3 | 5]) + struct.pack("<f", v)) for tag, v in scalars.items())
    data = bytes([1 << 3 | 1]) + struct.pack("<d", wall) + bytes([2 << 3 | 0, step & 0x7F | 0x80, step >> 7]) + (ld(5, summary) if scalars else b"")
    return struct.pack("<Q", len(data)) + b"\0" * 4 + data + b"\0" * 4


def test_tensorboard_reader_is_incremental(tmp_path: pathlib.Path) -> None:
    ev = tmp_path / "events.out.tfevents.1"
    ev.write_bytes(_event(100.0, 200, {"train/psnr": 20.5}) + _event(110.0, 300, {}))
    st: dict[str, object] = {}
    scan_events(str(ev), st)
    assert st["step"] == 300 and st["wall0"] == 100.0 and st["wall"] == 110.0
    assert st["scalars"] == {"train/psnr": [200, pytest.approx(20.5)]}
    off = st["off"]
    with ev.open("ab") as f:
        f.write(_event(120.0, 400, {})[:10])
    scan_events(str(ev), st)
    assert st["off"] == off and st["step"] == 300


@pytest.fixture
def served(tmp_path: pathlib.Path, store: Store) -> Iterator[tuple[str, Store]]:
    pytest.importorskip("bcrypt")
    import bcrypt

    auth_file = tmp_path / "auth"
    auth_file.write_text("kolja:" + bcrypt.hashpw(b"secret", bcrypt.gensalt(4)).decode() + "\n")
    sock = str(tmp_path / "run" / "s.sock")
    os.makedirs(os.path.dirname(sock))
    server = UnixHTTPServer(sock, make_handler(store, Auth(str(auth_file))))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield sock, store
    server.shutdown()
    server.server_close()


def _get(sock: str, path: str, user: str | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("localhost")
    s = socket.socket(socket.AF_UNIX)
    s.connect(sock)
    conn.sock = s
    headers = {"Authorization": "Basic " + base64.b64encode(user.encode()).decode()} if user else {}
    conn.request("GET", path, headers=headers)
    r = conn.getresponse()
    return r.status, r.read()


def test_serve_requires_auth_and_serves_records(served: tuple[str, Store]) -> None:
    sock, store = served
    emit("splat.train", "office9", "running", store=store)
    assert _get(sock, "/api/status")[0] == 401
    assert _get(sock, "/api/status", "kolja:wrong")[0] == 401
    code, body = _get(sock, "/api/status", "kolja:secret")
    assert code == 200 and [r["name"] for r in json.loads(body)["records"]] == ["office9"]
    code, body = _get(sock, "/", "kolja:secret")
    assert code == 200 and b"Arena status" in body


def test_module_runs_without_a_workspace(tmp_path: pathlib.Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(META), "ARENA_STATUS_DIR": str(tmp_path)}
    env.pop("ARENA_WS_DIR", None)
    r = subprocess.run([sys.executable, "-m", "arena_cli.status", "emit", "x", "y", "ok"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert list((tmp_path / "records").rglob("x~y.json"))


def test_push_skips_quietly_when_the_serving_host_is_away(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["push", "--profile", "host", "--ssh", "status-host.invalid", "--remote", "true"]) == 0
    assert "skipped" in capsys.readouterr().err


def test_a_producers_own_report_wins_and_the_adapter_fills_gaps(store: Store) -> None:
    store.replace([make("splat.train", "r1", "running", progress={"done": 900, "total": 30000, "unit": "step"}, rate=12.0)], "sampler.splat.training", "dell")
    store.put(make("splat.train", "r1", "running", stage="train", parent="splat.stage/s1"), host="dell")
    (rec,) = store.merged()
    assert rec["source"] == "emit" and rec["stage"] == "train" and rec["progress"]["done"] == 900 and rec["rate"] == 12.0
    assert rec["sources"] == ["emit", "sampler.splat.training"]
