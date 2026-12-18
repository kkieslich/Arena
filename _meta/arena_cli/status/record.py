"""Status records and the store they live in.

A record is one thing worth watching: a run, a pipeline stage, a training, a scan, a service, a GPU, a host. Producers
write records; `arena status serve` reads them. The store is a directory, so any process on the host can produce:

    <store>/records/<host>/<source>/<kind>~<name>.json

A source owns its directory. `replace` swaps a source's whole set (samplers, remote batches), `put` upserts single
records (`arena status emit`). Field reference: README.md next to this file.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from collections.abc import Iterable, Mapping
from typing import Any

SCHEMA = 1
STATES = ("queued", "running", "done", "failed", "stopped", "up", "down", "ok", "warn")
LIVE_STATES = ("queued", "running", "up")
DEFAULT_TTL_S = 180.0
KEEP_FINISHED_S = 72 * 3600.0
KEEP_STALE_S = 24 * 3600.0
_SAFE = re.compile(r"[^A-Za-z0-9._@+-]+")

Record = dict[str, Any]


def default_dir() -> str:
    return os.environ.get("ARENA_STATUS_DIR") or os.path.join(os.path.expanduser("~"), ".local", "state", "arena", "status")


def host_name() -> str:
    return os.environ.get("ARENA_STATUS_HOST") or socket.gethostname().split(".")[0]


def safe(part: str) -> str:
    return _SAFE.sub("_", part).strip("_")[:120] or "_"


def make(kind: str, name: str, state: str, **fields: Any) -> Record:
    """A record with id, timestamps and schema version set; `fields` are the optional keys of README.md."""
    if state not in STATES:
        raise ValueError(f"state must be one of {', '.join(STATES)}, not {state!r}")
    now = time.time()
    rec: Record = {"v": SCHEMA, "id": f"{kind}/{name}", "kind": kind, "name": name, "state": state, "updated": now}
    rec.update({k: v for k, v in fields.items() if v is not None and v != {} and v != []})
    return rec


def validate(rec: object) -> Record:
    if not isinstance(rec, dict):
        raise ValueError("record must be an object")
    for key in ("kind", "name", "state"):
        if not isinstance(rec.get(key), str) or not rec[key]:
            raise ValueError(f"record needs a non-empty string {key!r}")
    if rec["state"] not in STATES:
        raise ValueError(f"unknown state {rec['state']!r}")
    out: Record = dict(rec)
    out.setdefault("v", SCHEMA)
    out.setdefault("id", f"{rec['kind']}/{rec['name']}")
    out.setdefault("updated", time.time())
    return out


def is_sampler(rec: Mapping[str, Any]) -> bool:
    """Whether a built-in sampler made the record (source `sampler.*`, or `<remote>.sampler.*` after ingest)."""
    return "sampler" in str(rec.get("source", "")).split(".")


class Store:
    def __init__(self, root: str | None = None) -> None:
        self.root = os.path.join(root or default_dir(), "records")

    def _dir(self, host: str, source: str) -> str:
        return os.path.join(self.root, safe(host), safe(source))

    def _write(self, d: str, rec: Record) -> str:
        os.makedirs(d, exist_ok=True)
        fn = f"{safe(rec['kind'])}~{safe(rec['name'])}.json"
        tmp = os.path.join(d, f".{fn}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        os.replace(tmp, os.path.join(d, fn))
        return fn

    def put(self, rec: Mapping[str, Any], source: str = "emit", host: str | None = None) -> Record:
        r = validate(dict(rec))
        r.setdefault("host", host or host_name())
        r["source"] = source
        self._write(self._dir(r["host"], source), r)
        return r

    def replace(self, records: Iterable[Mapping[str, Any]], source: str, host: str | None = None) -> int:
        """Make `records` the complete set of `source` on `host`; records the source no longer reports are removed."""
        h = host or host_name()
        d = self._dir(h, source)
        keep = set()
        n = 0
        for rec in records:
            r = validate(dict(rec))
            r["host"] = h
            r["source"] = source
            keep.add(self._write(d, r))
            n += 1
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.endswith(".json") and fn not in keep:
                    os.unlink(os.path.join(d, fn))
        return n

    def load(self, now: float | None = None) -> list[Record]:
        """All records, each with `stale` set when a live state outlived its ttl."""
        now = time.time() if now is None else now
        out: list[Record] = []
        if not os.path.isdir(self.root):
            return out
        for dirpath, _dirs, files in os.walk(self.root):
            for fn in files:
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(dirpath, fn)) as f:
                        rec = json.load(f)
                except (OSError, ValueError):
                    continue
                age = now - float(rec.get("updated", 0))
                rec["stale"] = rec.get("state") in LIVE_STATES and age > float(rec.get("ttl_s", DEFAULT_TTL_S))
                out.append(rec)
        return out

    def merged(self, now: float | None = None) -> list[Record]:
        """load(), one record per (host, id): a producer's own report wins over a sampler's for the same thing, and
        the sampler only fills keys the producer left out (e.g. step progress read from a log while the job reports
        its states). This lets a job adopt `emit` step by step while its adapter still runs."""
        groups: dict[tuple[str, str], list[Record]] = {}
        for rec in self.load(now):
            groups.setdefault((rec.get("host", ""), rec["id"]), []).append(rec)
        out = []
        for recs in groups.values():
            recs.sort(key=lambda r: (not is_sampler(r), float(r.get("updated", 0))), reverse=True)
            top = dict(recs[0])
            for other in recs[1:]:
                for k, v in other.items():
                    top.setdefault(k, v)
            if len(recs) > 1:
                top["sources"] = [r.get("source") for r in recs]
            out.append(top)
        return out

    def prune(self, now: float | None = None) -> int:
        """Drop finished records after KEEP_FINISHED_S and stale live ones after KEEP_STALE_S."""
        now = time.time() if now is None else now
        n = 0
        for rec in self.load(now):
            age = now - float(rec.get("updated", 0))
            old = age > KEEP_STALE_S if rec["state"] in LIVE_STATES else age > KEEP_FINISHED_S
            if old:
                path = os.path.join(self._dir(rec.get("host", ""), rec.get("source", "")), f"{safe(rec['kind'])}~{safe(rec['name'])}.json")
                try:
                    os.unlink(path)
                    n += 1
                except OSError:
                    pass
        return n
