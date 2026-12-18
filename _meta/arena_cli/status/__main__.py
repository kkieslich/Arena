"""`arena status` command line; also runs as `python3 -m arena_cli.status` without a workspace."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from arena_cli.status.record import STATES, Store, host_name, make, validate
from arena_cli.status.samplers import profiles, sample

USAGE = """arena status serve  [--listen unix:PATH|127.0.0.1:PORT] [--profile P] [--interval S] [--auth-file F | --no-auth]
arena status emit   KIND NAME STATE [--stage S] [--progress DONE/TOTAL[:UNIT]] [--rate R] [--eta S] [--metric K=V]...
                    [--field K=V]... [--parent ID] [--summary TEXT] [--log-file F [--log-lines N]] [--ttl S] [--started TS]
arena status sample --profile P            print one sampling pass as JSON
arena status ingest [--source S] [--host H] < batch.json
arena status push   --profile P --ssh HOST --remote CMD     sample here, ingest there
arena status list                          records in the store
arena status splat-view prepare RUN... | --recent DAYS [--max N]   compressed copies for the 3DGS web viewer
arena status splat-view list"""


def _kv(items: list[str], numeric: bool) -> dict[str, object]:
    out: dict[str, object] = {}
    for it in items:
        k, _, v = it.partition("=")
        if not k or not _:
            raise SystemExit(f"expected KEY=VALUE, got {it!r}")
        out[k] = float(v) if numeric else v
    return out


def _progress(s: str | None) -> dict[str, object] | None:
    if not s:
        return None
    frac, _, unit = s.partition(":")
    done, _, total = frac.partition("/")
    return {"done": float(done), "total": float(total) if total else None, "unit": unit or None}


def _batch(profile: str) -> list[dict[str, object]]:
    return [{"source": src, "records": recs} for src, recs in sample(profile).items()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="arena status", usage=USAGE)
    ap.add_argument("--store", default=None, help="store directory (default $ARENA_STATUS_DIR or ~/.local/state/arena/status)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--listen", default="127.0.0.1:8770")
    s.add_argument("--profile", choices=sorted(profiles()))
    s.add_argument("--interval", type=float, default=30.0)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--auth-file")
    g.add_argument("--no-auth", action="store_true")
    e = sub.add_parser("emit")
    e.add_argument("kind")
    e.add_argument("name")
    e.add_argument("state", choices=STATES)
    e.add_argument("--stage")
    e.add_argument("--progress")
    e.add_argument("--rate", type=float)
    e.add_argument("--eta", type=float)
    e.add_argument("--metric", action="append", default=[])
    e.add_argument("--field", action="append", default=[])
    e.add_argument("--parent")
    e.add_argument("--summary")
    e.add_argument("--log-file")
    e.add_argument("--log-lines", type=int, default=5)
    e.add_argument("--ttl", type=float)
    e.add_argument("--started", type=float)
    sp = sub.add_parser("sample")
    sp.add_argument("--profile", required=True, choices=sorted(profiles()))
    i = sub.add_parser("ingest")
    i.add_argument("--source", default="remote")
    i.add_argument("--host")
    p = sub.add_parser("push")
    p.add_argument("--profile", required=True, choices=sorted(profiles()))
    p.add_argument("--ssh", required=True)
    p.add_argument("--remote", required=True, help="command on the ssh host that runs `arena status ingest`")
    sub.add_parser("list")
    sv = sub.add_parser("splat-view", add_help=False)
    sv.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    store = Store(a.store)

    if a.cmd == "serve":
        from arena_cli.status import splatview
        from arena_cli.status.serve import Auth, serve

        serve(a.listen, store, Auth(None if a.no_auth else a.auth_file), a.profile, a.interval, splatview.viewer_dir(a.store))
    elif a.cmd == "emit":
        log = None
        if a.log_file:
            from arena_cli.status.samplers import tail_lines

            log = tail_lines(a.log_file, a.log_lines)
        rec = make(
            a.kind,
            a.name,
            a.state,
            stage=a.stage,
            progress=_progress(a.progress),
            rate=a.rate,
            eta_s=a.eta,
            metrics=_kv(a.metric, True),
            fields=_kv(a.field, False),
            parent=a.parent,
            summary=a.summary,
            log=log,
            ttl_s=a.ttl,
            started=a.started,
        )
        store.put(rec)
    elif a.cmd == "sample":
        json.dump(_batch(a.profile), sys.stdout, indent=1)
        print()
    elif a.cmd == "ingest":
        raw = sys.stdin.buffer.read(4 << 20)
        data = json.loads(raw)
        host = a.host or data.get("host")
        if not host:
            raise SystemExit("ingest needs --host or a host in the batch")
        for part in data["batches"]:
            recs = [validate(r) for r in part["records"]]
            store.replace(recs, f"{a.source}.{part['source']}", host)
    elif a.cmd == "push":
        body = json.dumps({"host": host_name(), "sent": time.time(), "batches": _batch(a.profile)}, separators=(",", ":")).encode()
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", a.ssh, a.remote]
        try:
            r = subprocess.run(ssh, input=body, capture_output=True, timeout=40)
        except subprocess.TimeoutExpired:
            print(f"arena status push: {a.ssh} did not answer, skipped", file=sys.stderr)
            return 0
        if r.returncode == 255:
            # the serving host is away (switched off, network down): drop this pass; the next one sends fresh state
            print(f"arena status push: {a.ssh} unreachable, skipped: {r.stderr.decode('utf-8', 'replace').strip()[-160:]}", file=sys.stderr)
            return 0
        if r.returncode:
            sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        return r.returncode
    elif a.cmd == "splat-view":
        from arena_cli.status import splatview

        return splatview.main(a.rest, a.store)
    elif a.cmd == "list":
        now = time.time()
        for r in sorted(store.load(now), key=lambda r: (r.get("host", ""), r["kind"], r["name"])):
            stale = " STALE" if r.get("stale") else ""
            print(f"{r.get('host', '?'):8} {r['kind']:14} {r['state']:8}{stale:6} {int(now - r.get('updated', now)):5}s  {r['name']}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
