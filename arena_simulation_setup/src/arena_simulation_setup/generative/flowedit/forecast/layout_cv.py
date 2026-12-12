"""Forecasters of layouts' crowds side by side, each building held out in turn: which puts a building's layouts in the
order the crowd simulation does (`ranking`), and by how much each misses the simulated change.

`python3 -m arena_simulation_setup.generative.flowedit.forecast.layout_cv score WORLDS RUNS ...` reads corpus worlds
(`crowd_corpus`: buildings and their `<building>__layout_<n>`) and their simulated runs (`arena_runtime.env.crowd_run`
answers), and writes every arm's measures. Every forecast is of a change, anchored on the building's simulated map; none
sees a run of the layout it is scored on. `inputs` and `train` make the networks, each with one building held out.

Arms: `no change`, `blocked cells moved` (what stood where an object now is goes to the nearest free cells), `shortest
paths` (the forecaster's path model), `one seed` (the layout's own simulation at one seed, scored on the others: the
noise's ceiling), and with networks `frozen` (FLOWEDIT's) and one arm per directory of networks `train` wrote.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import attrs
import numpy as np
import yaml

from ..crowd_corpus import RECORD, SCENARIO
from ..crowd_runs import GROUPS, CrowdRun, pooled
from ..search import Occupancy
from . import learn, ranking
from .evaluate import anchored
from .model import Params
from .streams import Place, StreamRasters, open_place

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

    from .raster import Raster

LAYOUT = "__layout_"


@attrs.define(eq=False)
class Corpus:
    """Simulated layouts: each world's runs by seed, and its place."""

    runs: dict[str, dict[int, CrowdRun]]
    places: dict[str, Place]
    parked: dict[str, BaseGeometry | None]

    @classmethod
    def load(cls, worlds: Path, answers: Path) -> Corpus:
        import shapely

        runs: dict[str, dict[int, CrowdRun]] = {}
        for path in sorted(answers.glob("*.npz")):
            run = CrowdRun.load(path)
            request = run.meta["request"]
            runs.setdefault(request["world"], {})[int(request["seed"])] = run
        places, parked = {}, {}
        for world, seeds in runs.items():
            record = yaml.safe_load((worlds / world / RECORD).read_text())
            places[world] = open_place(worlds / world, SCENARIO, next(iter(seeds.values())).grid, record.get("parked") or ())
            parked[world] = shapely.union_all(list(places[world].closed)) if places[world].closed else None
        return cls(runs, places, parked)

    @property
    def duration(self) -> float:
        """The seconds a run counts."""
        return next(iter(next(iter(self.runs.values())).values())).seconds

    @property
    def buildings(self) -> dict[str, list[str]]:
        """The simulated layouts of each building whose base was simulated too, and did not jam as it stands (a jam is the
        building's, whatever the layout)."""
        out: dict[str, list[str]] = {}
        for world in sorted(self.runs):
            building, layout, _ = world.partition(LAYOUT)
            if layout and building in self.runs and not any(run.jammed for run in self.runs[building].values()):
                out.setdefault(building, []).append(world)
        return out

    def flow(self, world: str, seeds: Sequence[int] | None = None) -> np.ndarray:
        """(group, row, column, bin) pedestrian-seconds per run of `world`, over its seeds."""
        chosen = [run for seed, run in self.runs[world].items() if seeds is None or seed in seeds]
        return pooled(chosen).flow / len(chosen)

    def maps(self, world: str, flow: np.ndarray) -> dict[str, Occupancy]:
        run = next(iter(self.runs[world].values()))
        return attrs.evolve(run, flow=flow).occupancies()

    def score(self, world: str, flow: np.ndarray, base_flow: np.ndarray) -> float:
        building = world.partition(LAYOUT)[0]
        return ranking.layout_score(self.maps(world, flow), self.maps(building, base_flow), self.parked[world])


#: A forecast of a layout's (group, row, column, bin) pedestrian-seconds from its building's
Arm = Callable[[str, str, np.ndarray], np.ndarray]


def no_change(building: str, world: str, base: np.ndarray) -> np.ndarray:
    del building, world
    return base


def blocked_moved(rasters: StreamRasters) -> Arm:
    """The base map with what lies on floor the layout blocks moved to the nearest cells still free."""
    from scipy import ndimage

    def arm(building: str, world: str, base: np.ndarray) -> np.ndarray:
        out = base.copy()
        for g, group in enumerate(GROUPS):
            free = [rasters.scene(StreamRasters.key(name, group)).free for name in (building, world)]
            ny, nx = base.shape[1:3]
            before, after = (f.reshape(ny, -1, nx, f.shape[1] // nx).any(axis=(1, 3)) for f in free)
            gone = before & ~after
            if not gone.any():
                continue
            nearest = cast("np.ndarray", ndimage.distance_transform_edt(~after, return_distances=False, return_indices=True))
            i, j = np.nonzero(gone)
            np.add.at(out[g], (nearest[0][i, j], nearest[1][i, j]), base[g][i, j])
            out[g][i, j] = 0.0
        return out

    return arm


def changed(forecast: Callable[[str], np.ndarray], path: Callable[[str], np.ndarray]) -> Arm:
    """The base map with the change `forecast` (of a world-and-group key) sees, anchored on it. Where the walkers are is
    the forecast's, how many are on the way the path model's (`path`): a network learns a map's shape, and its sum over
    the map is no measure of a trip that takes a few percent longer."""

    def arm(building: str, world: str, base: np.ndarray) -> np.ndarray:
        out = np.zeros_like(base)
        for g, group in enumerate(GROUPS):
            then, now = StreamRasters.key(building, group), StreamRasters.key(world, group)
            here = anchored(base[g], forecast(now), forecast(then))
            on_the_way = path(then).sum()
            if here.sum() > 0.0 and on_the_way > 0.0:
                out[g] = here * (base[g].sum() / here.sum()) * (path(now).sum() / on_the_way)
        return out

    return arm


def samples(corpus: Corpus, worlds: Sequence[str]) -> list[learn.Sample]:
    """Every run of `worlds`, per walker group, as the network trains on them."""
    return [learn.Sample(StreamRasters.key(world, group), seed, np.moveaxis(run.flow[g], -1, 0).astype(np.float32)) for world in worlds for seed, run in corpus.runs[world].items() for g, group in enumerate(GROUPS) if run.flow[g].any()]


def networks(rasters: StreamRasters, models: Sequence[Any]) -> Callable[[str], np.ndarray]:
    """The mean forecast of `models`."""
    cache: dict[str, np.ndarray] = {}

    def forecast(world: str) -> np.ndarray:
        if world not in cache:
            cache[world] = np.mean([learn.predict(m, rasters(world, m.demand, m.demand_model)) for m in models], axis=0)
        return cache[world]

    return forecast


def measure(corpus: Corpus, arm: Arm, buildings: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """An arm's measures over `buildings`: its scores per layout, their agreement with the simulation's, and the share of
    the true change it explains per group."""
    truth: dict[str, list[float]] = {}
    scores: dict[str, list[float]] = {}
    explained: dict[str, list[float]] = {g: [] for g in GROUPS}
    for building, worlds in buildings.items():
        base = corpus.flow(building)
        for world in worlds:
            true, forecast = corpus.flow(world), arm(building, world, base)
            truth.setdefault(building, []).append(corpus.score(world, true, base))
            scores.setdefault(building, []).append(corpus.score(world, forecast, base))
            for g, group in enumerate(GROUPS):
                explained[group].append(ranking.change_explained(base[g].sum(-1), true[g].sum(-1), forecast[g].sum(-1)))
    found = ranking.agreement(truth, scores)
    return {"agreement": attrs.asdict(found) | {"concordance": found.concordance}, "explained": {g: float(np.nanmean(v)) for g, v in explained.items()}, "truth": truth, "scores": scores}


def ceiling(corpus: Corpus, buildings: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """The measures of one seed's simulation against another's: what the seeds' noise leaves to forecast."""
    seeds = sorted(set.intersection(*(set(corpus.runs[w]) for b, ws in buildings.items() for w in (b, *ws))))
    if len(seeds) < 2:
        return {}
    half = len(seeds) // 2
    one, rest = seeds[:half], seeds[half:]
    other = Corpus({w: {s: r for s, r in runs.items() if s in rest} for w, runs in corpus.runs.items()}, corpus.places, corpus.parked)

    def arm(building: str, world: str, base: np.ndarray) -> np.ndarray:
        # the first seeds' change, on the other seeds' base
        return np.maximum(0.0, base + corpus.flow(world, one) - corpus.flow(building, one))

    return measure(other, arm, buildings)


def compare(corpus: Corpus, duration: float, *, params: Params, networks_of: Mapping[str, Mapping[str, Sequence[Any]]]) -> dict[str, Any]:
    """Every arm's measures. `networks_of`: arm name -> building -> the networks that forecast it there (the building held
    out of their training)."""
    buildings = corpus.buildings
    rasters = StreamRasters(corpus.places, duration)

    @functools.cache
    def path(world: str) -> np.ndarray:
        return rasters.shortest(world, params)

    out = {
        "no change": measure(corpus, no_change, buildings),
        "blocked cells moved": measure(corpus, blocked_moved(rasters), buildings),
        "shortest paths": measure(corpus, changed(path, path), buildings),
        "one seed": ceiling(corpus, buildings),
    }
    for name, models in networks_of.items():
        arms = {building: changed(networks(rasters, models[building]), path) for building in buildings}
        out[name] = measure(corpus, lambda building, world, base, arms=arms: arms[building](building, world, base), buildings)
    return out


@attrs.define
class Inputs:
    """What a network trains on, off the machine that holds the worlds: each world-and-group's raster and its runs."""

    params: Params
    rasters: dict[str, Raster]
    samples: list[learn.Sample]

    @classmethod
    def of(cls, corpus: Corpus, duration: float, params: Params) -> Inputs:
        found = samples(corpus, [w for b, ws in corpus.buildings.items() for w in (b, *ws)])
        rasters = StreamRasters(corpus.places, duration)
        return cls(params, {w: rasters(w, True, params) for w in sorted({s.world for s in found})}, found)

    def train(self, building: str, *, steps: int, seed: int = 0, start: Any = None, device: str | None = None) -> tuple[Any, dict[str, Any]]:  # noqa: ANN401 - net.Forecaster
        """The network trained with `building` held out."""
        found = [s for s in self.samples if s.world.partition("|")[0].partition(LAYOUT)[0] != building]
        return learn.train(lambda world, *_: self.rasters[world], found, steps=steps, seed=seed, demand_model=self.params, start=start, device=device)  # type: ignore[arg-type]

    @property
    def buildings(self) -> list[str]:
        return sorted({w.partition("|")[0].partition(LAYOUT)[0] for w in self.rasters})


def _params(path: Path) -> Params:
    doc = yaml.safe_load(path.read_text())
    return Params.load(doc.get("params", doc))


def _cmd_inputs(args: argparse.Namespace) -> None:
    corpus = Corpus.load(args.worlds, args.runs)
    args.out.write_bytes(pickle.dumps(Inputs.of(corpus, corpus.duration, _params(args.params))))


def _cmd_train(args: argparse.Namespace) -> None:
    inputs: Inputs = pickle.loads(args.inputs.read_bytes())  # noqa: S301 - written by `inputs`
    start = None if args.start is None else learn.load(args.start)[0]
    args.out.mkdir(parents=True, exist_ok=True)
    for building in args.held or inputs.buildings:
        model, summary = inputs.train(building, steps=args.steps, seed=args.seed, start=start)
        learn.save(args.out / f"{building}__{args.seed}.pt", model, {"held_out": building, **summary})
        print(building, summary, flush=True)


def _cmd_score(args: argparse.Namespace) -> None:
    corpus = Corpus.load(args.worlds, args.runs)
    networks_of: dict[str, dict[str, list[Any]]] = {}
    if args.frozen:
        models = [learn.load(path)[0] for path in args.frozen]
        networks_of["frozen"] = dict.fromkeys(corpus.buildings, models)
    for folder in args.trained:
        networks_of[folder.name] = {b: [learn.load(p)[0] for p in sorted(folder.glob(f"{b}__*.pt"))] for b in corpus.buildings}
    report = compare(corpus, corpus.duration, params=_params(args.params), networks_of=networks_of)
    args.out.write_text(json.dumps(report, indent=1))
    for name, found in report.items():
        if found:
            a = found["agreement"]
            print(f"{name:20s} pairs {a['concordant']:g}/{a['pairs']}, spearman {a['spearman']:.2f}, top-1 {a['top1']:.2f}, regret {a['regret']:.1f}; explained " + ", ".join(f"{g} {v:.2f}" for g, v in found["explained"].items()))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = parser.add_subparsers(dest="verb", required=True)
    inputs = verbs.add_parser("inputs", help="write what the networks train on as one file, for a machine with a GPU")
    score = verbs.add_parser("score", help="score every arm")
    for p in (inputs, score):
        p.add_argument("worlds", type=Path, help="the corpus worlds' root")
        p.add_argument("runs", type=Path, help="the directory of their runs (crowd_run answers)")
        p.add_argument("--params", type=Path, required=True, help="the path model's params (params.yaml)")
        p.add_argument("--out", type=Path, required=True)
    inputs.set_defaults(run=_cmd_inputs)
    score.add_argument("--frozen", type=Path, nargs="*", default=[], help="FLOWEDIT's network files, their forecasts averaged")
    score.add_argument("--trained", type=Path, nargs="*", default=[], help="directories `train` wrote, an arm each")
    score.set_defaults(run=_cmd_score)
    train = verbs.add_parser("train", help="train one network per building, with that building held out")
    train.add_argument("inputs", type=Path, help="the file `inputs` wrote")
    train.add_argument("--out", type=Path, required=True, help="directory the networks go to")
    train.add_argument("--steps", type=int, default=learn.STEPS)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--start", type=Path, default=None, help="a network to go on from")
    train.add_argument("--held", nargs="*", default=None, help="hold out these buildings only")
    train.set_defaults(run=_cmd_train)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
