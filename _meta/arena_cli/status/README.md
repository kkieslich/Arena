# arena status

One place where Arena runs, pipelines (3DGS, scan app) and machines report what they are doing, plus a phone page that
shows it. Producers report **records** into a per-host **store**. `arena status serve` samples its host, reads the store
and serves the page and `GET /api/status`, behind HTTP basic auth.

```
producers                                 store (per host)                       serve
arena status emit / emit() ─────────────▶ <store>/records/<host>/<source>/ ───▶  page + /api/status
built-in samplers (serve --profile) ────▶   <kind>~<name>.json                   (basic auth, unix socket)
other host: arena status push ─ssh─▶ ingest ─▶
```

`<store>` is `$ARENA_STATUS_DIR`, default `~/.local/state/arena/status`.

## Producing records
A record says what one thing is doing. Report it whenever it changes, and at least once per `ttl_s` (default 180 s)
while it is live; a live record that misses its ttl shows as STALE.

From a shell (any language, any script):

```bash
arena status emit splat.train office9_30k running --progress 9000/30000:step --rate 12.7 --stage train --parent scan/rawscan_2026-12-17_17-54-36
arena status emit splat.train office9_30k done --metric psnr=27.45 --metric ssim=0.787 --metric lpips=0.545
arena status emit splat.stage office9 failed --stage colmap --log-file runs/office9.log --log-lines 5
```

Outside an Arena workspace, use `PYTHONPATH=<Arena>/_meta python3 -m arena_cli.status emit ...`.

From Python:

```python
from arena_cli.status import emit
emit("splat.train", "office9_30k", "running", progress={"done": 9000, "total": 30000, "unit": "step"}, rate=12.7)
```

Or write `<store>/records/<host>/<source>/<kind>~<name>.json` atomically (temp file + rename) yourself.

### Fields
| Key | Type | Meaning |
|---|---|---|
| `kind` | str, required | job type, dotted: `arena.run`, `splat.stage`, `splat.train`, `scan.upload`, ... The page groups by prefix. |
| `name` | str, required | unique within the kind |
| `state` | str, required | `queued`, `running`, `done`, `failed`, `stopped` (jobs); `up`, `down` (services); `ok`, `warn` (anything else) |
| `stage` | str | current step, e.g. `colmap`, `train`, `final poses` |
| `progress` | `{done, total, unit}` | drives the progress bar |
| `rate`, `eta_s` | number | units per second, seconds left |
| `metrics` | `{str: number}` | results (`psnr`, `ssim`, `lpips`, `success`, ...) |
| `fields` | `{str: str}` | extra label/value pairs shown under the row |
| `summary` | str | replaces the computed value text |
| `log` | `[str]` | last lines, shown collapsed (open when failed) |
| `parent` | str | id (`<kind>/<name>`) of what this came from: a training's scene, a scene's scan |
| `started`, `finished`, `last_output` | unix time | elapsed, finished-ago, last-output-ago |
| `ttl_s` | number | how long a live state stays fresh without a new report |
| `bar`, `note`, `group`, `order` | | display: bar 0..1 without progress, small print, group override, order within a group |

`v`, `id`, `updated`, `host` and `source` are set by the store.

### Kinds in use
| Kind | Name | States | Reported by |
|---|---|---|---|
| `arena.hub`, `arena.target` | hub, target name | `up`/`warn`/`down`, `running`/`ok` | sampler (hub `GET /hub/targets`) |
| `splat.stage` | scene | `queued` → `running` (`stage` = step) → `done` / `failed` | pipeline (`sc_full.sh`); adapter until then |
| `splat.train` | run | `queued` → `running` (`progress` in steps, `rate`, `eta_s`, `metrics.train_psnr`) → `done` (`metrics` psnr/ssim/lpips) / `failed` / `stopped` | trainer launcher; adapter (TensorBoard events) until then |
| `splat.result` | run | `done` | adapter (`results.txt`) until `splat.train` carries the metrics |
| `scan.server`, `scan.watcher` | service | `up` / `running` (streaming) / `down` | samplers on the scan host |
| `scan.upload` | recording | `running` (`stage`: uploading, final poses pending) → `done` / `warn` | sampler; the watcher once it emits |
| `host`, `gpu`, `container` | machine, GPU, container | `ok`/`warn`, `running`/`ok`, `running` | samplers |

Use `parent` to chain them: `splat.train/<run>` → `splat.stage/<scene>` → `scan.upload/<recording>`.

### A new job type
Pick a `kind` and emit from the job itself, at its state changes and from its progress loop. Nothing in this package
or the page changes. Add a row to `GROUPS` in page.html only if the kind should get its own group heading.

### Sources and replacement
`emit` upserts one record (source `emit`). A sampler or a remote batch owns a source and replaces its whole set each
pass, so things it stops reporting disappear. Finished records are dropped after 72 h, stale live ones after 24 h.

When a producer and a sampler report the same `<kind>/<name>`, the page shows the producer's record and the sampler
only fills keys it left out. So a job can adopt `emit` for its states while an adapter still supplies, say, step progress.

## Built-in samplers
For things that do not report by themselves yet (`serve --profile`, `sample`, `push`):

| Profile | Samplers |
|---|---|
| `dell` | machine health, GPUs, own podman containers, 3DGS adapter (training from TensorBoard events, stage logs, `results.txt`), `arena web` hub targets |
| `laptop` | scan tracking server, final-poses watcher, uploads, machine health |
| `host` | machine health, GPUs |

The 3DGS and scan samplers are adapters until those pipelines emit records themselves.

## Serving
```bash
python3 -m arena_cli.status serve --listen unix:$HOME/.local/state/arena/run/status.sock --profile dell --auth-file ~/.config/arena/status.auth
```

- `--auth-file` holds `user:bcrypt-hash` lines (the format Caddy's `basic_auth` uses; needs the `bcrypt` module). Every request is checked, so the service never answers without credentials, whatever forwards to it.
- A unix socket is created with mode 600.
- To reach it from outside the network, forward a port to the socket (for example `ssh -R`) and put TLS in front. The forwarding host holds no data and no page.

### When the serving host is away
- The page keeps the last good snapshot in the browser. When `/api/status` stops answering, it keeps showing that snapshot, dimmed, under an "offline since" banner, and retries every 30 s.
- A proxy in front can serve a static page on 502/503/504 that reads the same snapshot (`localStorage["arena-status-last"]`, `{at, data}`), so a reload during the outage still shows when contact was lost.
- `push` drops a pass when the serving host is unreachable (exit 0, one line on stderr). Nothing queues up; the next pass sends fresh state.

Remote hosts push their samples to the serving host:

```bash
python3 -m arena_cli.status push --profile laptop --ssh dell --remote 'PYTHONPATH=<Arena>/_meta python3 -m arena_cli.status ingest --source laptop'
```
