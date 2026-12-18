"""Tests for the 3DGS viewer of `arena status`: which runs have a copy, the initial camera, the served routes and links."""

import base64
import http.client
import json
import os
import pathlib
import socket
import struct
import threading
from collections.abc import Iterator

import pytest

from arena_cli.status import splatview
from arena_cli.status.record import Store
from arena_cli.status.samplers import splat
from arena_cli.status.serve import Auth, UnixHTTPServer, make_handler

PROPS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def _ply(path: pathlib.Path, points: list[tuple[float, float, float]]) -> None:
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
    head += "".join(f"property float {p}\n" for p in PROPS) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode())
        for p in points:
            f.write(struct.pack("<3f", *p) + bytes(4 * (len(PROPS) - 3)))


def _run(root: pathlib.Path, run: str, points: list[tuple[float, float, float]], converted: bool = True) -> pathlib.Path:
    scene = root / "runs" / "exp" / run / "scene-1"
    (scene / "viewer").mkdir(parents=True)
    _ply(scene / "export_last.ply", points)
    (scene / "metrics.json").write_text('{"mean_psnr": 27.2}')
    if converted:
        (scene / "viewer" / "scene.sog").write_bytes(b"SOG" * 1000)
        meta = {"run": run, "source": splatview._source_id(str(scene)), "bytes": 3000, "camera": splatview.initial_camera(str(scene))}
        (scene / "viewer" / "meta.json").write_text(json.dumps(meta))
    return scene


ROOM = [(x * 0.5, y * 0.5, z * 0.5) for x in range(-4, 5) for y in range(-3, 4) for z in range(-1, 9)]


@pytest.fixture
def splat_root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    root = tmp_path / "splat"
    monkeypatch.setenv("SPLAT_ROOT", str(root))
    return root


def test_only_converted_current_runs_are_ready(splat_root: pathlib.Path) -> None:
    scene = _run(splat_root, "good_30k", ROOM)
    _run(splat_root, "raw_30k", ROOM, converted=False)
    assert splatview.ready("good_30k") is not None
    assert splatview.ready("raw_30k") is None
    assert splatview.ready("../exp/good_30k") is None and splatview.scene_dir("..") is None
    os.utime(scene / "export_last.ply", (1, 1))  # a new export makes the copy stale
    assert splatview.ready("good_30k") is None
    assert set(splatview.finished_runs(1)) == {"good_30k", "raw_30k"}
    os.utime(scene / "metrics.json", (1, 1))
    assert splatview.finished_runs(1) == ["raw_30k"]


def test_initial_camera_origin_inside_else_framed_and_override(splat_root: pathlib.Path) -> None:
    inside = _run(splat_root, "inside", ROOM, converted=False)
    assert splatview.initial_camera(str(inside)) == {"position": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 1.0], "fov": 65.0}
    outside = _run(splat_root, "outside", [(x + 10.0, y, z) for x, y, z in ROOM], converted=False)
    assert splatview.initial_camera(str(outside)) is None
    (outside / "viewer" / "camera.json").write_text(json.dumps({"position": [1, 2, 3], "target": [1, 2, 4], "fov": 50}))
    # PLY coordinates (-y up) turned into the viewer's (+y up): 180 degrees about z
    assert splatview.initial_camera(str(outside)) == {"position": [-1, -2, 3], "target": [-1, -2, 4], "fov": 50.0}


@pytest.fixture
def served(tmp_path: pathlib.Path, splat_root: pathlib.Path) -> Iterator[str]:
    import bcrypt

    auth_file = tmp_path / "auth"
    auth_file.write_text("kolja:" + bcrypt.hashpw(b"secret", bcrypt.gensalt(4)).decode() + "\n")
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "index.js").write_text("export function createViewer() {}")
    sock = str(tmp_path / "s.sock")
    server = UnixHTTPServer(sock, make_handler(Store(str(tmp_path / "status")), Auth(str(auth_file)), str(vendor)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield sock
    server.shutdown()
    server.server_close()


def _get(sock: str, path: str, auth: bool = True) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("localhost")
    s = socket.socket(socket.AF_UNIX)
    s.connect(sock)
    conn.sock = s
    conn.request("GET", path, headers={"Authorization": "Basic " + base64.b64encode(b"kolja:secret").decode()} if auth else {})
    r = conn.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def test_viewer_routes(served: str, splat_root: pathlib.Path) -> None:
    _run(splat_root, "good_30k", ROOM)
    assert _get(served, "/splat/good_30k/", auth=False)[0] == 401
    assert _get(served, "/splat/good_30k/scene.sog", auth=False)[0] == 401
    code, hdr, body = _get(served, "/splat/good_30k/")
    assert code == 200 and b"createViewer" in body and b"../../vendor/" + splatview.VIEWER_DIR.encode() in body
    assert "worker-src 'self' blob:" in hdr["Content-Security-Policy"]
    boot = json.loads(body.split(b'id="boot">')[1].split(b"</script>")[0])
    assert boot["settings"]["cameras"][0]["initial"]["position"] == [0.0, 0.0, 0.0]
    assert _get(served, "/splat/good_30k")[1].get("Location") == "good_30k/"
    code, hdr, body = _get(served, "/splat/good_30k/scene.sog?v=1")
    assert code == 200 and body == b"SOG" * 1000 and hdr["Content-Length"] == "3000"
    for bad in ("/splat/other/", "/splat/../../etc/", "/splat/good_30k/export_last.ply", "/splat/good_30k/meta.json"):
        assert _get(served, bad)[0] == 404, bad
    code, hdr, body = _get(served, f"/vendor/{splatview.VIEWER_DIR}/index.js")
    assert code == 200 and hdr["Content-Type"] == "text/javascript" and b"createViewer" in body
    assert _get(served, f"/vendor/{splatview.VIEWER_DIR}/../auth")[0] == 404
    assert _get(served, "/vendor/other-1.0/index.js")[0] == 404


def test_finished_runs_get_a_view_link(splat_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(splat, "ROOT", str(splat_root))
    _run(splat_root, "good_30k", ROOM)
    _run(splat_root, "raw_30k", ROOM, converted=False)
    assert splat.view_links("good_30k") == [{"label": "View", "href": "splat/good_30k/"}]
    assert splat.view_links("raw_30k") is None
    (splat_root / "runs" / "exp" / "results.txt").write_text("good_30k   psnr: 27.2,  ssim: 0.76,  lpips: 0.55,   N=2489070\nraw_30k   psnr: 27.1,  ssim: 0.76,  lpips: 0.55,   N=2479976\n")
    recs = {r["name"]: r for r in splat.results({})}
    assert recs["good_30k"]["links"][0]["href"] == "splat/good_30k/" and "links" not in recs["raw_30k"]


def test_page_says_when_ppisp_colours_are_missing(splat_root: pathlib.Path) -> None:
    scene = _run(splat_root, "pp_30k", ROOM)
    meta = splatview.ready("pp_30k")
    assert meta is not None and b"PPISP" not in splatview.page("pp_30k", meta)
    (scene / "parsed.yaml").write_text("n_iterations: 30000\npost_processing:\n  method: ppisp\n  use_controller: true\nrender:\n  method: 3dgut\n")
    assert splatview.post_processing(str(scene)) == "ppisp"
    assert b"PPISP per-photo tone/colour not applied" in splatview.page("pp_30k", meta)
