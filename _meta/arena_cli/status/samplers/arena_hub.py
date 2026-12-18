"""Arena runs as the `arena web` hub sees them.

Reads only GET /hub/targets, which the hub caches; never /t/<target>/..., because that can start a dashboard process in
a container.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from arena_cli.status.record import Record, make

HUB = os.environ.get("ARENA_HUB_URL", "http://127.0.0.1:8760")


def targets(ctx: dict[str, Any]) -> list[Record]:
    try:
        with urllib.request.urlopen(HUB + "/hub/targets", timeout=8) as r:
            d = json.load(r)
    except (OSError, ValueError) as e:
        return [make("arena.hub", "arena web", "down", summary=type(e).__name__)]
    recs = []
    for t in d.get("targets", []):
        dash = t.get("dashboard") or {}
        runtime = t.get("runtime")
        recs.append(
            make(
                "arena.target",
                str(t.get("name") or t.get("id")),
                "running" if runtime else "ok",
                summary="runtime up" if runtime else f"dashboard {dash.get('state', '?')}",
                fields={"kind": t.get("kind"), "container": t.get("container")},
                log=[str(dash["error"])[:200]] if dash.get("error") else None,
            )
        )
    errors = [str(e)[:200] for e in d.get("errors") or []]
    recs.append(make("arena.hub", "arena web", "warn" if errors else "up", summary=f"{len(recs)} targets", log=errors or None, fields={"busy": ", ".join(map(str, d.get("busy") or [])) or None}))
    return recs
