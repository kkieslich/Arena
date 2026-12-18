"""Look at a trained 3DGS scene from the status page: compressed copies of finished trainings and the page that shows them.

A finished training leaves `runs/exp/<run>/scene-*/export_last.ply` (2-3 M Gaussians, 600 MB): far too much for a
phone. `prepare` converts it once into `viewer/scene.sog` next to it (PlayCanvas SOG, about 20x smaller) with
`splat-transform` in a container, and `serve` shows it at `/splat/<run>/` with the SuperSplat viewer. Neither
the converter nor the viewer is part of this package: the converter image is built from the pinned npm version on first
use, and the viewer's files are fetched from the npm registry once and checked against a pinned hash, then served by
`serve` itself (no third-party requests from the phone).

The PLY is the standard 3DGS layout 3DGRUT exports (pre-activation opacity and scale, channel-major SH). The conversion
keeps its coordinates: the viewer turns splat content 180 degrees about z (the 3DGS/COLMAP convention, y down), which puts
these -y-up scenes upright.
"""

from __future__ import annotations

import base64
import fcntl
import glob
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from typing import Any

from arena_cli.status.record import default_dir

CONVERTER_VERSION = "3.13.1"
IMAGE = os.environ.get("ARENA_SPLAT_TRANSFORM_IMAGE", f"localhost/arena_splat_transform:{CONVERTER_VERSION}")
# SOG's k-means runs on WebGPU (Dawn on Vulkan): seconds on a GPU, hours on one CPU core. The NVIDIA driver files come
# from CDI at run time; the GLX-based ICD it ships finds no display in a container, the EGL one works headless.
CONTAINERFILE = f"""FROM docker.io/library/node:22-slim
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 libx11-6 libxext6 && rm -rf /var/lib/apt/lists/*
RUN npm install -g --no-fund --no-audit @playcanvas/splat-transform@{CONVERTER_VERSION} && npm cache clean --force
RUN printf '%s\\n' '{{"file_format_version": "1.0.1", "ICD": {{"library_path": "libEGL_nvidia.so.0", "api_version": "1.3.0"}}}}' > /usr/local/share/nvidia_egl_icd.json
ENV VK_ICD_FILENAMES=/usr/local/share/nvidia_egl_icd.json
ENTRYPOINT ["splat-transform"]
"""
# the GPU the conversion may use (a CDI index, `nvidia.com/gpu=N`), or "cpu"; on dell GPU 0 belongs to other users
GPU = os.environ.get("ARENA_SPLAT_GPU", "1")
VIEWER_VERSION = "1.44.0"
VIEWER_TARBALL = f"https://registry.npmjs.org/@playcanvas/supersplat-viewer/-/supersplat-viewer-{VIEWER_VERSION}.tgz"
VIEWER_INTEGRITY = "sha512-Yfg2yl465pp8EZ6voTGu6JTas45TMRQqxAnVXdzi13lKqh/gSdxnDAliSk/p7w2pK/4s+pVpUZu7ysPiNVvrHg=="
VIEWER_DIR = f"supersplat-viewer-{VIEWER_VERSION}"
VIEWER_FILES = {"index.js": "text/javascript", "index.css": "text/css", "gsaf-decoder.wasm": "application/wasm", "zstd-decoder.wasm": "application/wasm"}
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SOURCE = "export_last.ply"
OUT = "scene.sog"
META = "meta.json"


def splat_root() -> str:
    return os.environ.get("SPLAT_ROOT", "/data/apptainer_cache/kki/splat")


def scene_dir(run: str) -> str | None:
    """The newest finished scene of a run (export and metrics written), or None. The run name is checked, never a path."""
    if not RUN_NAME.match(run):
        return None
    done = [s for s in glob.glob(os.path.join(splat_root(), "runs", "exp", run, "scene-*")) if os.path.exists(os.path.join(s, SOURCE)) and os.path.exists(os.path.join(s, "metrics.json"))]
    return max(done, key=os.path.getmtime) if done else None


def post_processing(scene: str) -> str:
    """The run's post-processing method from its parsed.yaml (`post_processing:` / `  method: ppisp`), or ""."""
    try:
        with open(os.path.join(scene, "parsed.yaml"), encoding="utf-8") as f:
            block = False
            for ln in f:
                if not ln.startswith(" "):
                    block = ln.rstrip() == "post_processing:"
                elif block and ln.strip().startswith("method:"):
                    return ln.split(":", 1)[1].strip().strip("'\"")
    except OSError:
        pass
    return ""


def _source_id(scene: str) -> dict[str, Any]:
    st = os.stat(os.path.join(scene, SOURCE))
    return {"size": st.st_size, "mtime": int(st.st_mtime)}


def ready(run: str) -> dict[str, Any] | None:
    """The viewer metadata of a run whose compressed copy is current, else None. Cheap: two stats and a small read."""
    scene = scene_dir(run)
    if not scene:
        return None
    try:
        with open(os.path.join(scene, "viewer", META)) as f:
            meta = json.load(f)
        if meta.get("source") != _source_id(scene) or not os.path.exists(os.path.join(scene, "viewer", OUT)):
            return None
    except (OSError, ValueError):
        return None
    meta["scene"] = scene
    return meta


def content_path(run: str) -> str | None:
    meta = ready(run)
    return os.path.join(meta["scene"], "viewer", OUT) if meta else None


def finished_runs(days: float) -> list[str]:
    """Runs with a finished scene from the last `days`, newest first."""
    cut = time.time() - days * 86400
    out = []
    for d in glob.glob(os.path.join(splat_root(), "runs", "exp", "*")):
        run = os.path.basename(d)
        scene = scene_dir(run)
        if scene:
            mt = os.path.getmtime(os.path.join(scene, "metrics.json"))
            if mt >= cut:
                out.append((mt, run))
    return [r for _, r in sorted(out, reverse=True)]


# --- initial camera ---------------------------------------------------------------------------------------------------


def _ply_layout(f: io.BufferedReader) -> tuple[int, int, int]:
    """(vertex count, header length, bytes per vertex) of a binary little-endian PLY of float properties."""
    head = f.read(65536)
    end = head.index(b"end_header\n") + len(b"end_header\n")
    n = stride = 0
    for ln in head[:end].decode("ascii", "replace").splitlines():
        p = ln.split()
        if p[:2] == ["element", "vertex"]:
            n = int(p[2])
        elif p[:1] == ["property"]:
            if p[1] not in ("float", "float32"):
                raise ValueError(f"unexpected PLY property type {p[1]}")
            stride += 4
        elif p[:1] == ["format"] and p[1] != "binary_little_endian":
            raise ValueError(f"unexpected PLY format {p[1]}")
    return n, end, stride


def position_box(ply: str, samples: int = 4000, lo: float = 0.05, hi: float = 0.95) -> tuple[list[float], list[float]]:
    """Robust bounding box (5th to 95th percentile per axis) of the Gaussian centres, from evenly spaced samples."""
    with open(ply, "rb") as f:
        n, off, stride = _ply_layout(f)
        step = max(1, n // samples)
        pts = []
        for i in range(0, n, step):
            f.seek(off + i * stride)
            pts.append(struct.unpack("<3f", f.read(12)))
    axes = [sorted(p[a] for p in pts) for a in range(3)]
    return [ax[int(lo * (len(ax) - 1))] for ax in axes], [ax[int(hi * (len(ax) - 1))] for ax in axes]


def _rot(p: list[float]) -> list[float]:
    # PLY coordinates to the viewer's world: it shows the content turned 180 degrees about z
    return [-p[0], -p[1], p[2]]


def initial_camera(scene: str) -> dict[str, Any] | None:
    """Where the viewer starts, in viewer coordinates. `viewer/camera.json` ({position, target, fov} in the PLY's
    coordinates) wins; otherwise the scene origin looking along +z, which is a capture camera for COLMAP and VIO poses,
    when the origin lies inside the scene. None lets the viewer frame the whole scene."""
    try:
        with open(os.path.join(scene, "viewer", "camera.json")) as f:
            c = json.load(f)
        return {"position": _rot(c["position"]), "target": _rot(c["target"]), "fov": float(c.get("fov", 60))}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    lo, hi = position_box(os.path.join(scene, SOURCE))
    if all(lo[a] < 0 < hi[a] for a in range(3)):
        return {"position": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 1.0], "fov": 65.0}
    return None


def settings(meta: dict[str, Any]) -> dict[str, Any]:
    """The viewer's settings document (schema version 2 of supersplat-viewer)."""
    cam = meta.get("camera")
    return {
        "version": 2,
        "tonemapping": "none",
        "highPrecisionRendering": False,
        "background": {"color": [0.1, 0.1, 0.11]},
        "postEffectSettings": {
            "sharpness": {"enabled": False, "amount": 0},
            "bloom": {"enabled": False, "intensity": 0.1, "blurLevel": 2},
            "grading": {"enabled": False, "brightness": 1, "contrast": 1, "saturation": 1, "tint": [1, 1, 1]},
            "vignette": {"enabled": False, "intensity": 0.5, "inner": 0.3, "outer": 0.75, "curvature": 1},
            "fringing": {"enabled": False, "intensity": 0.5},
        },
        "animTracks": [],
        "cameras": [{"initial": cam}] if cam else [],
        "annotations": [],
        "startMode": "default",
    }


# --- conversion -------------------------------------------------------------------------------------------------------


def _podman(*args: str, **kw: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["podman", *args], text=True, capture_output=True, **kw)


def ensure_image() -> None:
    if _podman("image", "exists", IMAGE).returncode == 0:
        return
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "Containerfile"), "w") as f:
            f.write(CONTAINERFILE)
        r = _podman("build", "-q", "-t", IMAGE, d, timeout=1800)
        if r.returncode:
            raise RuntimeError(f"building {IMAGE} failed: {r.stderr.strip()[-400:]}")


def prepare(run: str, cpus: int = 4, force: bool = False, gpu: str = GPU) -> dict[str, Any]:
    """Convert a run's export once (one GPU or none, no network, low CPU priority); returns the viewer metadata."""
    scene = scene_dir(run)
    if not scene:
        raise SystemExit(f"{run}: no finished scene with {SOURCE}")
    out = os.path.join(scene, "viewer")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and (meta := ready(run)):
            return meta
        ensure_image()
        src = _source_id(scene)
        tmp = tempfile.mkdtemp(prefix=".convert-", dir=out)
        try:
            t0 = time.time()
            dev = [] if gpu == "cpu" else ["--device", f"nvidia.com/gpu={gpu}"]
            cmd = ["nice", "-n", "19", "podman", "run", "--rm", "--network", "none", "--cpus", str(cpus), "--memory", "24g", *dev,
                   "-v", f"{scene}:/in:ro", "-v", f"{tmp}:/out", IMAGE,
                   "--no-tty", "-q", "-g", "cpu" if gpu == "cpu" else "0", "--max-workers", str(cpus), f"/in/{SOURCE}", "-N", f"/out/{OUT}"]  # fmt: skip
            r = subprocess.run(cmd, text=True, capture_output=True, timeout=6 * 3600)
            if r.returncode or not os.path.exists(os.path.join(tmp, OUT)):
                raise RuntimeError(f"splat-transform failed ({r.returncode}): {(r.stderr or r.stdout).strip()[-600:]}")
            os.replace(os.path.join(tmp, OUT), os.path.join(out, OUT))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        meta = {
            "run": run,
            "source": src,
            "converter": f"splat-transform {CONVERTER_VERSION}",
            "device": "cpu" if gpu == "cpu" else f"gpu {gpu}",
            "bytes": os.path.getsize(os.path.join(out, OUT)),
            "seconds": round(time.time() - t0),
            "made": time.time(),
            "camera": initial_camera(scene),
        }
        with open(os.path.join(out, META + ".tmp"), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(os.path.join(out, META + ".tmp"), os.path.join(out, META))
        meta["scene"] = scene
        return meta


# --- viewer files -----------------------------------------------------------------------------------------------------


def viewer_dir(store_dir: str | None = None) -> str:
    return os.path.join(store_dir or default_dir(), "vendor", VIEWER_DIR)


def ensure_viewer(store_dir: str | None = None) -> str:
    """The viewer's files, fetched from the npm registry once and checked against the pinned integrity hash."""
    d = viewer_dir(store_dir)
    if all(os.path.exists(os.path.join(d, n)) for n in VIEWER_FILES):
        return d
    with urllib.request.urlopen(VIEWER_TARBALL, timeout=120) as r:
        data = r.read(64 << 20)
    algo, _, want = VIEWER_INTEGRITY.partition("-")
    if base64.b64encode(hashlib.new(algo, data).digest()).decode() != want:
        raise RuntimeError(f"{VIEWER_TARBALL}: integrity mismatch, refusing to use it")
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
        for name in VIEWER_FILES:
            m = t.extractfile(f"package/public/{name}")
            if m is None:
                raise RuntimeError(f"viewer package has no public/{name}")
            with open(os.path.join(tmp, name), "wb") as f:
                shutil.copyfileobj(m, f)
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)
    return d


def page(run: str, meta: dict[str, Any]) -> bytes:
    """The viewer page for /splat/<run>/; every URL in it is relative, so it works behind any path prefix."""
    boot = {
        "contentUrl": f"{OUT}?v={meta['source']['mtime']}",
        "settings": settings(meta),
        "flags": {},
    }
    js = json.dumps(boot).replace("</", "<\\/")
    title = f"{run} · 3DGS"
    scene = scene_dir(run)
    note = ""
    if scene and post_processing(scene) == "ppisp":
        note = '<span class="note" title="PPISP learns an exposure and colour correction per training photo; a free camera has no photo, so the Gaussians are shown as they are. Colours can differ from the photos and from the renders the metrics are computed on.">PPISP per-photo tone/colour not applied</span>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
<meta name="robots" content="noindex, nofollow">
<title>{_esc(title)}</title>
<link rel="stylesheet" href="../../vendor/{VIEWER_DIR}/index.css">
<style>
html,body{{height:100%;margin:0;overflow:hidden;background:#1a1a1c}}
#arena-bar{{position:fixed;top:0;left:0;z-index:1000;display:flex;gap:10px;align-items:center;padding:6px 10px;
  font:13px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:#e6e9ed;background:rgba(0,0,0,.45);border-bottom-right-radius:8px}}
#arena-bar a{{color:#9cc2ff;text-decoration:none}}
#arena-bar .note{{color:#b8bec7;font-size:12px}}
</style>
<script type="application/json" id="boot">{js}</script>
</head>
<body>
<div id="arena-bar"><a href="../../">&#8592; status</a><span>{_esc(run)}</span>{note}</div>
<script type="module">
import {{ createViewer }} from "../../vendor/{VIEWER_DIR}/index.js";
const boot = JSON.parse(document.getElementById("boot").textContent);
const q = new URL(location.href).searchParams;
createViewer({{
  container: document.body,
  settings: boot.settings,
  contentUrl: boot.contentUrl,
  contentFilename: "{OUT}",
  gsafDecoderUrl: "../../vendor/{VIEWER_DIR}/gsaf-decoder.wasm",
  zstdDecoderUrl: "../../vendor/{VIEWER_DIR}/zstd-decoder.wasm",
  noanim: true,
  renderer: q.has("webgl") ? "webgl" : "webgpu",
  budget: q.has("budget") ? Number(q.get("budget")) : undefined,
}});
</script>
</body>
</html>
""".encode()


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def main(argv: list[str], store_dir: str | None) -> int:
    """`arena status splat-view prepare RUN... | --recent DAYS [--max N]` and `arena status splat-view list`."""
    import argparse

    ap = argparse.ArgumentParser(prog="arena status splat-view")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="convert finished runs for the web viewer (CPU only, cached next to the run)")
    p.add_argument("runs", nargs="*")
    p.add_argument("--recent", type=float, help="also every run finished in the last DAYS without a current copy")
    p.add_argument("--max", type=int, default=0, help="convert at most N runs this call (0: no limit)")
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--gpu", default=GPU, help="CDI GPU index for the k-means, or cpu (default $ARENA_SPLAT_GPU or 1)")
    p.add_argument("--force", action="store_true")
    sub.add_parser("list", help="finished runs of the last 30 days and whether their viewer copy is current")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for run in finished_runs(30):
            m = ready(run)
            print(f"{run:32} {'ready ' + format(m['bytes'] / 1e6, '.0f') + ' MB' if m else '-'}")
        return 0
    ensure_viewer(store_dir)
    todo = list(a.runs)
    if a.recent is not None:
        todo += [r for r in finished_runs(a.recent) if r not in todo and not ready(r)]
    rc = 0
    for n, run in enumerate(todo):
        if a.max and n >= a.max:
            break
        try:
            m = prepare(run, cpus=a.cpus, force=a.force, gpu=a.gpu)
            print(f"{run}: {m['bytes'] / 1e6:.0f} MB, {m.get('seconds', 0)} s, camera {'origin' if m.get('camera') else 'framed'}", flush=True)
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
            print(f"{run}: {e}", file=sys.stderr, flush=True)
            rc = 1
    return rc
