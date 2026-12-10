# `arena_cli`

Workspace CLI (`arena <verb>`) for simulation runtime control, builds, forks, evaluation, and the unified web hub ([`cli.py`](cli.py), [`web.py`](web.py)).

## `arena web`: Targets & Data Roots

`arena web` aggregates local Docker/Podman containers, ephemeral SSH targets, and direct `arena evaluation serve` URLs into one hub (`http://127.0.0.1:8760` by default):

```bash
arena web \
  --ssh gpu-host:/path/to/arena_ws \
  --ssh campaign=user@gpu-host:/path/to/arena_ws#data=/srv/campaigns/study_a \
  --container extra=local_container#data=/srv/campaigns/local_study \
  --url lab=http://10.0.0.5:8765
```

### Standard Run Layout vs. `#data=BENCHMARKS_ROOT`

- **Standard run layout (recommended):** keep benchmark runs under `<ws>/data/benchmarks/<run_id>` (`$ARENA_DATA_DIR/benchmarks/<run_id>`) and record campaign or experiment intent in run metadata via `--meta purpose=...` on `arena evaluation benchmark`. All runs then appear automatically under a single host target and can be filtered by metadata in the web hub.
- **Explicit benchmarks roots (`#data=BENCHMARKS_ROOT`):** when a study or campaign stores run folders directly under `<BENCHMARKS_ROOT>/<run_id>` outside `<ws>/data/benchmarks`, append `#data=BENCHMARKS_ROOT` to `--ssh [NAME=]HOST[:WS_OR_CONTAINER][#data=BENCHMARKS_ROOT]` (or `--container [NAME=]CONTAINER[#data=BENCHMARKS_ROOT]`). `#data=` avoids any ambiguity with `user@host` SSH destinations and passes `BENCHMARKS_ROOT` directly as the benchmarks root (`ARENA_BENCHMARKS_ROOT` / `serve --data-root`) without appending `/benchmarks`. If `BENCHMARKS_ROOT` is not mounted inside a running remote dev container, `arena web` automatically falls back to an ephemeral container bind-mounting `-v BENCHMARKS_ROOT:BENCHMARKS_ROOT` (and never execs into running simulation lane containers).
- **Multiple benchmarks roots on one host:** pass multiple named `--ssh` (or `--container`) flags with distinct `NAME=` prefixes, e.g. `--ssh host_main=gpu:/srv/arena_ws --ssh host_study=gpu:/srv/arena_ws#data=/srv/campaigns/study_a`.
