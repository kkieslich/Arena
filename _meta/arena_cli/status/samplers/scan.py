"""Scan side (the machine that receives ScanCapture streams): tracking server, final-poses watcher, uploads.

Transitional like the splat adapter: once the tracking server and the watcher report through `arena status emit`, these
samplers go. Cheap: one `docker inspect`, one `systemctl --user show`, directory stats only.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from typing import Any

from arena_cli.status.record import Record, make
from arena_cli.status.samplers import sh, tail_lines

VIO = os.environ.get("ARENA_SCAN_ROOT", os.path.expanduser("~/Dokumente/Research/Arena/splat_capture/vio_ios"))
SERVER = os.environ.get("ARENA_SCAN_SERVER", "kki_kkvio_server")
WATCHER = os.environ.get("ARENA_SCAN_WATCHER", "kki-auto-final")


def _newest(d: str) -> float | None:
    best = 0.0
    try:
        with os.scandir(d) as it:
            for e in it:
                try:
                    best = max(best, e.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    pass
    except OSError:
        pass
    return best or None


def server(ctx: dict[str, Any]) -> list[Record]:
    out = sh(["docker", "inspect", "-f", "{{.State.Status}}|{{.State.StartedAt}}", SERVER])
    fields: dict[str, Any] = {}
    started = None
    if out is None:
        state = "down"
    else:
        status, since = out.strip().split("|", 1)
        state = "up" if status == "running" else "down"
        try:
            started = datetime.strptime(since[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC).timestamp()
        except ValueError:
            pass
    live = os.path.join(VIO, "runs", "live")
    try:
        sessions = sorted(e.name for e in os.scandir(live) if e.is_dir() and e.name[:8].isdigit())
    except OSError:
        sessions = []
    last_data = None
    if sessions:
        last_data = _newest(os.path.join(live, sessions[-1]))
        fields["last session"] = sessions[-1]
        fields["sessions today"] = sum(s.startswith(datetime.now().strftime("%Y%m%d")) for s in sessions)
    streaming = last_data is not None and time.time() - last_data < 90
    if streaming and state == "up":
        state = "running"
    return [make("scan.server", SERVER, state, started=started, last_output=last_data, summary="streaming now" if streaming else None, fields=fields)]


def watcher(ctx: dict[str, Any]) -> list[Record]:
    out = sh(["systemctl", "--user", "show", WATCHER, "-p", "ActiveState,SubState,MemoryCurrent"]) or ""
    p = dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)
    log = os.path.join(VIO, "runs", "auto_final.log")
    lines = [ln.replace(VIO, "…/vio_ios").replace("/src/runs/", "…/runs/") for ln in tail_lines(log, 8)]
    try:
        last = os.path.getmtime(log)
    except OSError:
        last = None
    fields = {"systemd": f"{p.get('ActiveState', '?')} ({p.get('SubState', '?')})"}
    if p.get("MemoryCurrent", "").isdigit():
        fields["memory"] = f"{int(p['MemoryCurrent']) / 2**20:.0f} MB"
    return [make("scan.watcher", WATCHER, "up" if p.get("ActiveState") == "active" else "down", log=lines, last_output=last, fields=fields)]


def uploads(ctx: dict[str, Any]) -> list[Record]:
    """Newest scans; complete = info.json and poses_final.jsonl present."""
    now = time.time()
    d = os.path.join(VIO, "runs", "scans")
    items = []
    try:
        items = [(e.stat().st_mtime, e.name, e.path) for e in os.scandir(d) if e.is_dir() and not e.name.startswith(".")]
    except OSError:
        pass
    recs = []
    for mt, name, path in sorted(items, reverse=True)[:8]:
        has_info = os.path.exists(os.path.join(path, "info.json"))
        has_final = os.path.exists(os.path.join(path, "poses_final.jsonl"))
        size, newest = 0, mt
        try:
            with os.scandir(path) as it:
                for f in it:
                    if f.is_file(follow_symlinks=False):
                        st = f.stat()
                        size += st.st_size
                        newest = max(newest, st.st_mtime)
        except OSError:
            pass
        fields: dict[str, Any] = {"size": f"{size / 2**30:.1f} GB"}
        if has_info:
            try:
                with open(os.path.join(path, "info.json")) as f:
                    dur = json.load(f).get("duration_s")
                if isinstance(dur, int | float):
                    fields["scan length"] = f"{dur:.0f} s"
            except (OSError, ValueError):
                pass
        if has_info and has_final:
            state, stage = "done", "final poses written"
        elif has_info:
            state, stage = "running", "uploaded, final poses pending"
        elif now - newest < 120:
            state, stage = "running", "uploading"
        else:
            state, stage = "warn", "incomplete: no info.json"
        recs.append(make("scan.upload", name, state, stage=stage, last_output=newest, fields=fields, ttl_s=900))
    return recs
