"""Crowd-only runs of layouts, without ROS: `python3 -m arena_runtime.env.crowd_run <requests.json> --out DIR [--jobs N]`.

A request names a world, its crowd scenario, a seed and the spots robots stand at; its answer is a `CrowdRun`
(`<out>/<request id>.npz`). Runs are deterministic: a request's answer is the same whichever process runs it, and beside
what else. Each run takes one process and one thread; `--jobs` runs that many at a time.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import attrs

#: The engine settings of INFRA's suites (`flowedit.infra.LAUNCH` and the site's crowd side)
ENGINE: Mapping[str, object] = {"zone_route_choice": True, "global_planner.lane_side": "left"}
SAMPLE_S = 0.2
#: One thread per process: runs side by side are faster than a run over several cores
ONE_THREAD = {name: "1" for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


@attrs.frozen
class CrowdRequest:
    """One crowd-only run: `seconds` of it are counted, after `warmup_s`."""

    world: str
    scenario: str
    seed: int
    parked: tuple[str, ...] = attrs.field(default=(), converter=tuple)
    warmup_s: float = 300.0
    seconds: float = 900.0
    engine: dict[str, Any] = attrs.field(factory=lambda: dict(ENGINE))

    @property
    def id(self) -> str:
        digest = hashlib.sha256(json.dumps(attrs.asdict(self), sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.world}__s{self.seed}__{digest}"


async def run(request: CrowdRequest) -> Any:  # noqa: ANN401 - a CrowdRun (imported in the process that runs one)
    """Run one request in this process."""
    from arena_simulation_setup.generative.flowedit.crowd_runs import CrowdRecorder
    from arena_simulation_setup.generative.flowedit.forecast.maps import FlowGrid

    from arena_runtime.env.crowd_host import crowd_host

    clock = time.perf_counter
    t0 = clock()
    host = await crowd_host(request.world, request.engine)
    t_load = clock() - t0
    await host.begin(request.scenario, request.seed, parked=request.parked)
    t_setup = clock() - t0
    grid = FlowGrid.from_polygons([(corner.x, corner.y) for corner in zone.polygon] for level in host.world.all_levels for zone in level.zones)
    recorder = CrowdRecorder(grid, warmup_s=request.warmup_s, seconds=request.seconds)
    engine, dt = host.engine, host.dt
    pool, every = engine._pool, max(1, round(SAMPLE_S / dt))
    here: set[int] = set()
    present = 0
    ticks = round((request.warmup_s + request.seconds) / dt)
    for k in range(1, ticks + 1):
        host.tick()
        t = k * dt
        ids = pool.agent_ids[: pool.n].tolist()
        for walker in here.difference(ids):
            recorder.ended(walker, t)
        for walker in ids:
            if walker not in here:
                lifetime = engine._despawn_monitor.lifetime(walker)
                if lifetime is None:
                    raise RuntimeError(f"walker {walker} comes from no source")
                recorder.spawned(walker, key=f"{lifetime.source_name}#{lifetime.source_seq}", sink=lifetime.target_sink_name, agent_type=engine._agents[walker].params.name, arrived=lifetime.arrival_tick * dt, t=t)
        here = set(ids)
        present = max(present, len(ids))
        if k % every == 0:
            recorder.sample(t, every * dt, ids, pool.pos[: pool.n], pool.vel[: pool.n])
    wall = clock() - t0
    cost = {"load_s": round(t_load, 1), "setup_s": round(t_setup, 1), "wall_s": round(wall, 1), "cpu_s": round(time.process_time(), 1), "peak": present}
    return recorder.run({"request": attrs.asdict(request), **cost})


def _run_one(doc: Mapping[str, Any], out: Path) -> None:
    request = CrowdRequest(**doc)
    asyncio.run(run(request)).save(out / f"{request.id}.npz")
    sys.stdout.flush()
    os._exit(0)  # the answer is on disk: nothing waits for the engine's planner threads


def run_all(requests: Sequence[CrowdRequest], out: Path, *, jobs: int = 1) -> dict[str, Path]:
    """Run the requests that have no answer in `out` yet, `jobs` at a time, each in a process of its own. The answers by
    request id; a run that failed raises once all are done, its log beside the answers."""
    out.mkdir(parents=True, exist_ok=True)
    answers = {request.id: out / f"{request.id}.npz" for request in requests}
    waiting = list({request.id: request for request in requests if not answers[request.id].is_file()}.values())
    running: dict[subprocess.Popen[bytes], CrowdRequest] = {}
    failed: list[str] = []
    # the processes do not find each other: an env of their own, on no network
    env = os.environ | ONE_THREAD | {"ROS_AUTOMATIC_DISCOVERY_RANGE": "OFF"}
    while waiting or running:
        while waiting and len(running) < jobs:
            request = waiting.pop(0)
            with (out / f"{request.id}.log").open("wb") as log:
                running[subprocess.Popen([sys.executable, "-m", "arena_runtime.env.crowd_run", "-", "--out", str(out)], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, env=env)] = request
            process = next(reversed(running))
            assert process.stdin is not None
            process.stdin.write(json.dumps(attrs.asdict(request)).encode())
            process.stdin.close()
        for process in [p for p in running if p.poll() is not None]:
            request = running.pop(process)
            if not answers[request.id].is_file():
                failed.append(request.id)
        time.sleep(0.2)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(requests)} crowd runs failed, see {out}/<id>.log: {failed}")
    return answers


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("requests", help="JSON file with a list of requests, - = one request on stdin, run in this process")
    parser.add_argument("--out", type=Path, required=True, help="directory the answers go to")
    parser.add_argument("--jobs", type=int, default=1, help="runs at a time")
    args = parser.parse_args(argv)
    if args.requests == "-":
        _run_one(json.load(sys.stdin), args.out)
    requests = [CrowdRequest(**doc) for doc in json.loads(Path(args.requests).read_text())]
    answers = run_all(requests, args.out, jobs=args.jobs)
    for request in requests:
        print(answers[request.id])


if __name__ == "__main__":
    main()
