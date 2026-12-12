"""Step B of the layout search: how the crowd walks in each layout of a shortlist, simulated (`Simulated`) or forecast
(`Forecast`).

Both answer the search's one call with one `CrowdResponse` per candidate: the density map of each walker group.

- **Simulated** runs every candidate's crowd alone (`arena_runtime.env.crowd_run`), at every seed, in parallel processes.
  It also says how many seconds an hour each group loses on its way against the site as it stands: runs of two layouts
  at one seed have the same walkers, so a delay is measured walker by walker.
- **Forecast** predicts the change of the simulated site-as-is map with the flow forecaster (`forecast.streams`). It
  screens many candidates; the simulation judges.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs
import numpy as np

from .crowd_corpus import parked_at, write_world
from .crowd_runs import CrowdRun, delay, groups_of, pooled
from .optimize import CrowdResponse

if TYPE_CHECKING:
    from .edit import Site
    from .forecast.model import Params
    from .optimize import LayoutCandidate

#: Seeds and time of a simulated answer: see plans/infra_stepb.md for the precision they buy
SEEDS = (1, 2)
WARMUP_S, SECONDS = 300.0, 900.0


@attrs.define(eq=False)
class Simulated:
    """Step B by simulation, for layouts of `site` under the crowd `scenario`, which keeps to `side` (the site config's
    `crowd_side`); `answers` keeps the runs, so a layout asked about twice runs once."""

    site: Site
    scenario: str
    answers: Path
    jobs: int = 1
    seeds: Sequence[int] = SEEDS
    warmup_s: float = WARMUP_S
    seconds: float = SECONDS
    side: str = "left"

    def __call__(self, candidates: Sequence[LayoutCandidate]) -> list[CrowdResponse]:
        worlds = [{"world": self._world(self.site), "parked": []}, *({"world": self._world(c.site), "parked": parked_at(c.layout)} for c in candidates)]
        reference, *rest = self._run(worlds)
        groups = groups_of(_scenario_doc(self.site, self.scenario))
        return [response(reference, found, groups) for found in rest]

    def _world(self, site: Site) -> str:
        """`site`'s world, named by what it holds, so that a name never stands for two worlds among the answers."""
        fresh = write_world(site, f"{self.site.base}__stepb_{uuid.uuid4().hex}", self.site.root / "scenarios" / self.scenario)
        content = b"".join(path.read_bytes() for path in (fresh / "world.yaml", fresh / "scenarios" / self.scenario / "scenario.yaml"))
        path = fresh.with_name(f"{self.site.base}__stepb_{hashlib.sha256(content).hexdigest()[:8]}")
        if path.exists():
            shutil.rmtree(fresh)
        else:
            fresh.rename(path)
        return path.name

    def _run(self, worlds: Sequence[Mapping[str, Any]]) -> list[list[CrowdRun]]:
        """Each world's runs, one per seed."""
        self.answers.mkdir(parents=True, exist_ok=True)
        engine = {"zone_route_choice": True, "global_planner.lane_side": self.side}
        asked = [{**world, "scenario": self.scenario, "seed": seed, "warmup_s": self.warmup_s, "seconds": self.seconds, "engine": engine} for world in worlds for seed in self.seeds]
        listed = self.answers / f"requests_{hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:8]}.json"
        listed.write_text(json.dumps(asked))
        done = subprocess.run([sys.executable, "-m", "arena_runtime.env.crowd_run", str(listed), "--out", str(self.answers), "--jobs", str(self.jobs)], check=True, stdout=subprocess.PIPE, text=True)
        paths = [Path(line) for line in done.stdout.splitlines() if line.endswith(".npz")]
        runs = [CrowdRun.load(path) for path in paths]
        n = len(self.seeds)
        return [runs[k : k + n] for k in range(0, len(runs), n)]


def _scenario_doc(site: Site, scenario: str) -> dict[str, Any]:
    import yaml

    return yaml.safe_load((site.root / "scenarios" / scenario / "scenario.yaml").read_text())


def response(reference: Sequence[CrowdRun], layout: Sequence[CrowdRun], groups: Sequence[str]) -> CrowdResponse:
    """What a layout's runs say of `groups` against the site as it stands, run by run of one seed."""
    per_seed = [delay(a, b) for a, b in zip(reference, layout, strict=True)]
    lost = {g: float(np.mean(shares)) * 3600.0 for g in groups if (shares := [d[g].share for d in per_seed if d[g].pairs])}
    return CrowdResponse(pooled(layout).occupancies(groups), lost)


@attrs.define(eq=False)
class Forecast:
    """Step B by forecast, for layouts of `site` under the crowd `scenario`: the mean of `networks`' forecast change
    (`forecast.net`), anchored on the simulated site as it stands (`base`). It says where the walkers are and leaves how
    long they take to the search's own trips."""

    site: Site
    scenario: str
    base: Sequence[CrowdRun]
    networks: Sequence[Any]
    params: Params

    def __call__(self, candidates: Sequence[LayoutCandidate]) -> list[CrowdResponse]:
        from .forecast.layout_cv import changed, networks
        from .forecast.streams import Place, StreamRasters, closed_at

        scenario = _scenario_doc(self.site, self.scenario)
        groups = groups_of(scenario)
        grid = self.base[0].grid
        places = {"site": Place(self.site, scenario, grid)}
        places |= {str(k): Place(c.site, scenario, grid, closed_at(c.site, parked_at(c.layout))) for k, c in enumerate(candidates)}
        rasters = StreamRasters(places, self.base[0].seconds)
        arm = changed(networks(rasters, self.networks), lambda world: rasters.shortest(world, self.params))
        run = pooled(self.base)
        return [CrowdResponse(attrs.evolve(run, flow=arm("site", str(k), run.flow)).occupancies(groups)) for k in range(len(candidates))]


__all__ = ["SECONDS", "SEEDS", "WARMUP_S", "Forecast", "Simulated", "response"]
