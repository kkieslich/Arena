"""Machine samplers: load, memory, disk, GPUs and the user's own podman containers."""

from __future__ import annotations

import json
import os
import shutil
import time
from typing import Any

from arena_cli.status.record import Record, host_name, make
from arena_cli.status.samplers import sh

DISK_PATH = os.environ.get("ARENA_STATUS_DISK", "/data" if os.path.isdir("/data") else os.path.expanduser("~"))


def _meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                k, v = ln.split(":", 1)
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def health(ctx: dict[str, Any]) -> list[Record]:
    fields: dict[str, str] = {}
    warn = False
    try:
        with open("/proc/loadavg") as f:
            l1, l5 = f.read().split()[:2]
        fields["load"] = f"{l1} / {l5} on {os.cpu_count()} cores"
    except OSError:
        pass
    mi = _meminfo()
    bar = None
    if mi:
        tot, av = mi.get("MemTotal", 1), mi.get("MemAvailable", 0)
        warn |= av < 0.12 * tot
        bar = 1 - av / tot
        fields["memory"] = f"{(tot - av) / 2**30:.1f} / {tot / 2**30:.0f} GB used, {av / 2**30:.1f} GB free"
        if mi.get("SwapTotal"):
            fields["swap"] = f"{(mi['SwapTotal'] - mi.get('SwapFree', 0)) / 2**30:.1f} / {mi['SwapTotal'] / 2**30:.0f} GB"
    try:
        du = shutil.disk_usage(DISK_PATH)
        warn |= du.used / du.total > 0.9
        fields["disk"] = f"{du.free / 2**30:.0f} GB free ({du.used / du.total:.0%} used)"
    except OSError:
        pass
    summary = fields.get("memory", "").split(",")[-1].strip()
    return [make("host", host_name(), "warn" if warn else "ok", summary=summary, bar=bar, fields=fields, ttl_s=300)]


def gpus(ctx: dict[str, Any]) -> list[Record]:
    out = sh(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"])
    if out is None:
        return []
    recs = []
    note = os.environ.get("ARENA_STATUS_GPU_NOTE")
    for ln in out.strip().splitlines():
        idx, name, mu, mt, ut, tc = (x.strip() for x in ln.split(","))
        busy = float(ut) > 5
        recs.append(
            make(
                "gpu",
                f"{host_name()} GPU {idx}",
                "running" if busy else "ok",
                summary=f"{float(ut):.0f}% · {float(mu) / 1024:.0f}/{float(mt) / 1024:.0f} GB · {tc}°C",
                bar=float(mu) / float(mt),
                fields={"model": name},
                note=note,
            )
        )
    return recs


def containers(ctx: dict[str, Any]) -> list[Record]:
    """Running containers of this user (rootless podman sees only its own)."""
    out = sh(["podman", "ps", "--format", "json"], timeout=30)
    if out is None:
        return []
    recs = []
    names = set()
    for c in json.loads(out or "[]"):
        name = (c.get("Names") or ["?"])[0]
        names.add(name)
        recs.append(make("container", name, "running", started=c.get("StartedAt"), fields={"image": (c.get("Image") or "").split("/")[-1]}))
    ctx["containers"] = names
    ctx["containers_at"] = time.time()
    return recs
