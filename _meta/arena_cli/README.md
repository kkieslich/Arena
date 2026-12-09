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

### Standard Run Layout vs. `#data=DATA_ROOT`

- **Standard run layout (recommended):** keep benchmark runs under the workspace data directory (`<ws>/data`, served from `$ARENA_DATA_DIR/benchmarks/<run_id>` — colloquially `<ws>/data/<run_id>`) and record campaign or experiment intent in run metadata via `--meta purpose=...` on `arena evaluation benchmark`. All runs then appear automatically under a single host target and can be filtered by metadata in the web hub.
- **External study/campaign roots (`#data=DATA_ROOT`):** when a study or campaign stores its data root outside `<ws>/data`, append `#data=DATA_ROOT` to `--ssh [NAME=]HOST[:WS_OR_CONTAINER][#data=DATA_ROOT]` (or `--container [NAME=]CONTAINER[#data=DATA_ROOT]`). `#data=` avoids any ambiguity with `user@host` SSH destinations and exports `ARENA_DATA_DIR=DATA_ROOT` into container `exec`, bare-metal ROS 2 workspaces, and venv Python fallback dashboards.
- **Multiple data roots on one host:** pass multiple named `--ssh` (or `--container`) flags with distinct `NAME=` prefixes, e.g. `--ssh host_main=gpu:/srv/arena_ws --ssh host_study=gpu:/srv/arena_ws#data=/srv/study_data`.
