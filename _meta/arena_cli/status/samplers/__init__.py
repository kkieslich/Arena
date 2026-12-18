"""Built-in samplers: read-only probes for what does not report by itself yet.

A sampler is `fn(ctx) -> list[Record]`; `run_profile` stores each sampler's records as its own source, so a sampler that
stops reporting something removes it. A profile is the sampler list of one host kind.
"""

from __future__ import annotations

import os
import subprocess
import time
import traceback
from collections.abc import Callable
from typing import Any

from arena_cli.status.record import Record, Store, make

Sampler = Callable[[dict[str, Any]], list[Record]]


def sh(argv: list[str], timeout: float = 15.0) -> str | None:
    """stdout of argv, or None when it fails or is missing."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def tail_lines(path: str, n: int = 8, max_bytes: int = 65536) -> list[str]:
    """Last n non-empty lines; carriage-return progress bars count as lines."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    lines = [ln.rstrip() for ln in data.replace("\r", "\n").split("\n")]
    return [ln[:240] for ln in lines if ln.strip()][-n:]


def profiles() -> dict[str, list[Sampler]]:
    from arena_cli.status.samplers import arena_hub, host, scan, splat

    return {
        "dell": [host.health, host.gpus, host.containers, splat.training, splat.stages, splat.results, arena_hub.targets],
        "laptop": [scan.server, scan.watcher, scan.uploads, host.health],
        "host": [host.health, host.gpus],
    }


def sample(profile: str, ctx: dict[str, Any] | None = None) -> dict[str, list[Record]]:
    """Records per source for one pass of `profile`; a failing sampler yields one failed record instead."""
    ctx = {"profile": profile} if ctx is None else ctx
    ctx.setdefault("profile", profile)
    out: dict[str, list[Record]] = {}
    for fn in profiles()[profile]:
        source = f"sampler.{fn.__module__.rsplit('.', 1)[-1]}.{fn.__name__}"
        t0 = time.time()
        try:
            out[source] = fn(ctx)
        except Exception as e:  # noqa: BLE001 - one broken probe must not hide the others
            out[source] = [make("status.sampler", source, "failed", summary=f"{type(e).__name__}: {e}", log=traceback.format_exc().splitlines()[-4:])]
        ctx.setdefault("timings", {})[source] = round(time.time() - t0, 3)
    return out


def run_profile(profile: str, store: Store, host: str | None = None, ctx: dict[str, Any] | None = None) -> int:
    n = 0
    for source, recs in sample(profile, ctx).items():
        n += store.replace(recs, source, host)
    return n
