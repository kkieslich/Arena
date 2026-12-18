"""3DGS pipeline adapter: reads what the splat pipeline writes today and reports it as records.

Transitional. Once the pipeline reports through `arena status emit` (README.md, "Producing records"), drop it from
the profile. Read-only: training progress comes from the TensorBoard event file, parsed incrementally (the offset is
kept between passes of a long-running `serve`), stage lines from runs/<scene>.log, finished metrics from metrics.json and
runs/exp/results.txt.
"""

from __future__ import annotations

import glob
import json
import os
import re
import struct
import time
from collections.abc import Iterator
from typing import Any

from arena_cli.status import splatview, viser
from arena_cli.status.record import Record, make
from arena_cli.status.samplers import sh, tail_lines

ROOT = os.environ.get("SPLAT_ROOT", "/data/apptainer_cache/kki/splat")
RECENT_S = 12 * 3600.0
STAGE_RECENT_S = 6 * 3600.0
MAX_READ = 32 * 2**20
FAIL = re.compile(r"Traceback|Error:|CUDA out of memory|Killed|Segmentation fault")
WAIT = re.compile(r"trainings? running, waiting|waiting for")
STAGE_ERR = re.compile(r"Traceback|ERROR|Error:|failed|FAILED")
STAGE_DONE = re.compile(r"scene ready|SKIP_TRAIN|done|finished|complete|\] start ", re.IGNORECASE)
RESULT = re.compile(r"^(\S+)\s+psnr:\s*([\d.]+),\s*ssim:\s*([\d.]+),\s*lpips:\s*([\d.]+),?\s*(?:N=(\d+))?")

_events: dict[str, dict[str, Any]] = {}


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b: bytes) -> Iterator[tuple[int, int, Any]]:
    """Top-level protobuf fields (number, wire type, value) of one message."""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v, i = b[i : i + 8], i + 8
        elif wt == 2:
            ln, i = _varint(b, i)
            v, i = b[i : i + ln], i + ln
        elif wt == 5:
            v, i = b[i : i + 4], i + 4
        else:
            return
        yield f, wt, v


def _scalars(summary: bytes, step: int | None, into: dict[str, list[Any]]) -> None:
    for vf, vwt, vv in _fields(summary):
        if vf != 1 or vwt != 2:
            continue
        tag = val = None
        for xf, xwt, xv in _fields(vv):
            if xf == 1 and xwt == 2:
                tag = xv.decode("utf-8", "replace")
            elif xf == 2 and xwt == 5:
                val = struct.unpack("<f", xv)[0]
        if tag and val is not None:
            into[tag] = [step, val]


def scan_events(path: str, st: dict[str, Any]) -> dict[str, Any]:
    """Advance st over the records appended to a TensorBoard event file since st["off"]: first/last wall time, last step, latest scalars."""
    off = int(st.get("off", 0))
    try:
        if os.path.getsize(path) < off:
            st.clear()
            off = 0
        f = open(path, "rb")  # noqa: SIM115 - closed by the with below
    except OSError:
        return st
    scal = st.setdefault("scalars", {})
    read = 0
    with f:
        f.seek(off)
        while read < MAX_READ:
            h = f.read(12)
            if len(h) < 12:
                break
            n = struct.unpack("<Q", h[:8])[0]
            if n > 64 * 2**20:
                break
            d = f.read(n + 4)
            if len(d) < n + 4:
                break
            off += 16 + n
            read += 16 + n
            wall = step = None
            try:
                for fn, wt, v in _fields(d[:n]):
                    if fn == 1 and wt == 1:
                        wall = struct.unpack("<d", v)[0]
                    elif fn == 2 and wt == 0:
                        step = v
                    elif fn == 5 and wt == 2:
                        _scalars(v, step, scal)
            except (IndexError, struct.error):
                continue
            if wall:
                st.setdefault("wall0", wall)
                st["wall"] = wall
            if step is not None and step >= st.get("step", -1):
                st["step"] = step
    st["off"] = off
    return st


def _n_iter(scene: str) -> int | None:
    try:
        with open(os.path.join(scene, "parsed.yaml")) as f:
            for ln in f:
                if ln.startswith("n_iterations:"):
                    return int(ln.split(":")[1])
    except (OSError, ValueError):
        pass
    return None


def _running(ctx: dict[str, Any]) -> set[str]:
    if "containers" not in ctx or time.time() - ctx.get("containers_at", 0) > 20:
        ctx["containers"] = set((sh(["podman", "ps", "--format", "{{.Names}}"], timeout=30) or "").split())
        ctx["containers_at"] = time.time()
    return ctx["containers"]


def view_links(run: str, live: bool = False) -> list[dict[str, str]] | None:
    """Viewer links: live viser of a running training; for a finished run the compressed copy in the browser
    (splatview.py) and the exact render by viser on the GPU, started on demand (viser.py)."""
    if live:
        return [{"label": "View live", "href": f"view/{run}/"}]
    links = [{"label": "View", "href": f"splat/{run}/"}] if splatview.ready(run) else []
    if viser.finished(run):
        links.append({"label": "Exact view (GPU)", "href": f"view/{run}/"})
    return links or None


def _metrics(m: dict[str, Any]) -> dict[str, float]:
    return {k[5:]: round(float(v), 4) for k, v in m.items() if k in ("mean_psnr", "mean_ssim", "mean_lpips")}


def training(ctx: dict[str, Any]) -> list[Record]:
    now = time.time()
    exp = os.path.join(ROOT, "runs", "exp")
    running = _running(ctx)
    recs = []
    for lg in glob.glob(os.path.join(exp, "*.log")):
        name = os.path.basename(lg)[:-4]
        try:
            mt = os.path.getmtime(lg)
        except OSError:
            continue
        live = any(c.startswith("kki_") and c.endswith("_" + name) for c in running)
        if not live and now - mt > RECENT_S:
            continue
        scenes = sorted(glob.glob(os.path.join(exp, name, "scene-*")), key=os.path.getmtime)
        scene = scenes[-1] if scenes else None
        ev = sorted(glob.glob(os.path.join(scene, "events.out.tfevents.*"))) if scene else []
        st = scan_events(ev[-1], _events.setdefault(ev[-1], {})) if ev else {}
        total = _n_iter(scene) if scene else None
        step = st.get("step")
        progress = {"done": step, "total": total, "unit": "step"} if step is not None else None
        dur = st["wall"] - st["wall0"] if st.get("wall0") and st.get("wall") else None
        common: dict[str, Any] = {"progress": progress, "started": st.get("wall0")}
        mfile = os.path.join(scene, "metrics.json") if scene else ""
        if mfile and os.path.exists(mfile):
            try:
                with open(mfile) as f:
                    m = _metrics(json.load(f))
            except (OSError, ValueError):
                m = {}
            recs.append(make("splat.train", name, "done", metrics=m, finished=os.path.getmtime(mfile), duration_s=dur, links=view_links(name), **common))
        elif live:
            rate = step / dur if step and dur and dur > 30 else None
            eta = (total - step) / rate if rate and total and step is not None else None
            psnr = next((v[1] for k, v in sorted(st.get("scalars", {}).items()) if "psnr" in k.lower()), None)
            quiet = st.get("wall") and now - st["wall"] > 600
            recs.append(
                make(
                    "splat.train",
                    name,
                    "running",
                    links=view_links(name, live=viser.TRAIN_PREFIX + name in running),
                    rate=rate,
                    eta_s=eta,
                    metrics={"train_psnr": round(psnr, 3)} if psnr is not None else None,
                    summary=f"no new step for {int((now - st['wall']) / 60)} min" if quiet else None,
                    **common,
                )
            )
        else:
            tl = tail_lines(lg, 30)
            err = next((x for x in reversed(tl) if FAIL.search(x)), None)
            recs.append(make("splat.train", name, "failed" if err else "stopped", log=[err] if err else None, finished=mt, **common))
    return recs


def _short(line: str) -> str:
    return line.replace(ROOT + "/", "…/").replace(ROOT, "…")


def stages(ctx: dict[str, Any]) -> list[Record]:
    now = time.time()
    recs = []
    for lg in glob.glob(os.path.join(ROOT, "runs", "*.log")):
        try:
            mt = os.path.getmtime(lg)
        except OSError:
            continue
        if now - mt > STAGE_RECENT_S or lg.endswith("_build.log"):
            continue
        lines: list[str] = []
        for ln in tail_lines(lg, 40):
            if lines and WAIT.search(ln) and WAIT.search(lines[-1]):
                lines[-1] = ln
            else:
                lines.append(ln)
        last = [_short(x) for x in lines[-5:]]
        tail = last[-1] if last else ""
        if STAGE_ERR.search(" ".join(last[-2:])):
            state = "failed"
        elif WAIT.search(tail):
            state = "queued"
        elif now - mt < 300:
            state = "running"
        elif STAGE_DONE.search(tail):
            state = "done"
        else:
            state = "warn"
        recs.append(make("splat.stage", os.path.basename(lg)[:-4], state, stage=tail[:120], log=last, last_output=mt, ttl_s=600))
    return recs


def results(ctx: dict[str, Any]) -> list[Record]:
    path = os.path.join(ROOT, "runs", "exp", "results.txt")
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    recs = []
    for ln in reversed(lines):
        m = RESULT.match(ln.strip())
        if not m:
            continue
        name, p, s, lp, n = m.groups()
        recs.append(make("splat.result", name, "done", metrics={"psnr": float(p), "ssim": float(s), "lpips": float(lp)}, fields={"gaussians": f"{int(n) / 1e6:.1f} M"} if n else None, order=len(recs), links=view_links(name)))
        if len(recs) >= 10:
            break
    return recs
