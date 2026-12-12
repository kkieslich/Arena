"""How a crowd walks a layout: what one crowd-only run of it is recorded as, and how two layouts' runs compare.

A run (`arena_runtime.env.crowd_run`) is sampled into a `CrowdRun`: a flow map per walker group (pedestrian-seconds per
cell and heading, `forecast.maps`), every walker's trip, and the walkers that got stuck. Runs of two layouts at one seed have the same walkers: a
source's arrivals, their speeds and their sinks depend on the seed alone, so walker `<source>#<k>` of one run is that of
the other and their trip times subtract pairwise (`delay`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import attrs
import numpy as np

from .forecast.maps import STANDING, STANDING_MPS, FlowGrid, heading_bin
from .search import Occupancy

#: A walker that stays within this radius of a point for this long is stuck (the Gate 1 health check's measure)
STUCK_M, STUCK_S = 1.5, 120.0
JAM_WALKERS = 3
#: The HumanSim agent types of each walker group; any other type is an adult
GROUP_TYPES: Mapping[str, tuple[str, ...]] = {
    "adult": (),
    "wheelchair": ("wheelchair_manual", "wheelchair_electric"),
    "long_cane": ("blind_white_cane", "blind_rolling_cane"),
}
GROUPS = tuple(GROUP_TYPES)
GRID_FIELDS = ("x0", "y0", "nx", "ny", "cell")
#: A trip's columns: group index, arrival (the walker enters its source's queue), spawn, end [s], metres walked
TRIP_FIELDS = ("group", "arrived", "spawned", "ended", "walked")


def group_index(agent_type: str) -> int:
    """The index in `GROUPS` of a HumanSim agent type, by its name or its file."""
    name = Path(agent_type).stem if "/" in agent_type or agent_type.endswith(".yaml") else agent_type
    return next((i for i, types in enumerate(GROUP_TYPES.values()) if name in types), 0)


def groups_of(scenario: Mapping[str, Any]) -> list[str]:
    """The walker groups the sources of an arena-scenario/2 document let in."""
    kinds = [(region.get("config") or {}).get("agent", {}).get("agent_type", "") for region in (scenario.get("regions") or {}).values() if region.get("type") == "source"]
    found = {GROUPS[group_index(str(kind))] for kind in kinds}
    return [g for g in GROUPS if g in found]


def stuck_at(track: Sequence[tuple[float, float, float]]) -> tuple[float, float, float] | None:
    """When and where a walker's track (t, x, y) first stayed within STUCK_M of a point for STUCK_S, None if it never did."""
    if len(track) < 2 or track[-1][0] - track[0][0] < STUCK_S:
        return None
    j = 0
    for t, x, y in track:
        while math.hypot(x - track[j][1], y - track[j][2]) > STUCK_M:
            j += 1
        if t - track[j][0] >= STUCK_S:
            return track[j]
    return None


@attrs.frozen(eq=False)
class CrowdRun:
    """One crowd-only run of a layout, counted over [warmup_s, warmup_s + seconds]."""

    grid: FlowGrid
    seconds: float
    warmup_s: float
    flow: np.ndarray = attrs.field(repr=False)
    """Pedestrian-seconds, (group, row, column, bin)."""
    trips: dict[str, np.ndarray] = attrs.field(repr=False)
    """`key` (`<source>#<k>`), `sink` and TRIP_FIELDS, one entry per walker of the run, `ended` nan for one still there."""
    stuck: list[dict[str, Any]] = attrs.Factory(list)
    meta: dict[str, Any] = attrs.Factory(dict)

    @property
    def density(self) -> np.ndarray:
        """Mean walkers per m^2, (group, row, column)."""
        return self.flow.sum(axis=-1) / (self.seconds * self.grid.cell**2)

    def occupancies(self, groups: Iterable[str] | None = None) -> dict[str, Occupancy]:
        """The density map of each group that walked (of each of `groups`, if given), as the layout search takes it."""
        maps = {g: Occupancy(self.grid.x0, self.grid.y0, self.grid.cell, d) for g, d in zip(GROUPS, self.density, strict=True)}
        return {g: maps[g] for g in (groups if groups is not None else (g for g, m in maps.items() if m.density.any()))}

    @property
    def jammed(self) -> bool:
        """Whether more walkers got stuck than a crowd that flows leaves: over 1 %, and over JAM_WALKERS (Gate 1's check)."""
        return len(self.stuck) > max(JAM_WALKERS, 0.01 * len(self.trips["key"]))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        head = {"grid": {k: getattr(self.grid, k) for k in GRID_FIELDS}, "seconds": self.seconds, "warmup_s": self.warmup_s, "stuck": self.stuck, "meta": self.meta}
        part = path.with_suffix(".part.npz")
        arrays: dict[str, Any] = {"head": np.array(json.dumps(head)), "flow": self.flow.astype(np.float32)} | {f"trip_{k}": v for k, v in self.trips.items()}
        np.savez_compressed(part, **arrays)
        part.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> CrowdRun:
        with np.load(path, allow_pickle=False) as z:
            head = json.loads(str(z["head"]))
            return cls(FlowGrid(**head["grid"]), head["seconds"], head["warmup_s"], z["flow"].astype(float), {k.removeprefix("trip_"): z[k] for k in z.files if k.startswith("trip_")}, head["stuck"], head["meta"])


class CrowdRecorder:
    """Samples a running crowd into a `CrowdRun`."""

    def __init__(self, grid: FlowGrid, *, warmup_s: float, seconds: float) -> None:
        self.grid = grid
        self.warmup_s = warmup_s
        self.seconds = seconds
        self._flow = np.zeros((len(GROUPS), *grid.shape))
        self._key: dict[int, str] = {}
        self._sink: dict[int, str] = {}
        self._group: dict[int, int] = {}
        self._arrived: dict[int, float] = {}
        self._spawned: dict[int, float] = {}
        self._ended: dict[int, float] = {}
        self._walked: dict[int, float] = {}
        self._last: dict[int, tuple[float, float]] = {}
        self._track: dict[int, list[tuple[float, float, float]]] = {}

    def spawned(self, walker: int, *, key: str, sink: str, agent_type: str, arrived: float, t: float) -> None:
        self._key[walker], self._sink[walker], self._group[walker] = key, sink, group_index(agent_type)
        self._arrived[walker], self._spawned[walker], self._walked[walker] = arrived, t, 0.0

    def ended(self, walker: int, t: float) -> None:
        self._ended[walker] = t
        self._last.pop(walker, None)

    def sample(self, t: float, dt: float, walkers: Sequence[int], xy: np.ndarray, velocity: np.ndarray) -> None:
        """The walkers at `t`, standing for the last `dt` seconds."""
        if not len(walkers):
            return
        for walker, (x, y) in zip(walkers, xy.tolist(), strict=True):
            last = self._last.get(walker)
            if last is not None:
                self._walked[walker] += math.hypot(x - last[0], y - last[1])
            self._last[walker] = (x, y)
            track = self._track.setdefault(walker, [])
            if not track or t - track[-1][0] >= 1.0:
                track.append((t, x, y))
        if not self.warmup_s < t <= self.warmup_s + self.seconds + 1e-9:
            return
        i, j, inside = self.grid.index(xy[:, 0], xy[:, 1])
        group = np.array([self._group[walker] for walker in walkers])
        bins = np.where(np.hypot(velocity[:, 0], velocity[:, 1]) < STANDING_MPS, STANDING, heading_bin(np.arctan2(velocity[:, 1], velocity[:, 0])))
        np.add.at(self._flow, (group[inside], i[inside], j[inside], bins[inside]), dt)

    def run(self, meta: Mapping[str, Any] | None = None) -> CrowdRun:
        walkers = list(self._key)
        columns = {"group": self._group, "arrived": self._arrived, "spawned": self._spawned, "ended": self._ended, "walked": self._walked}
        trips = {name: np.array([values.get(w, math.nan) for w in walkers], dtype=float) for name, values in columns.items()}
        trips["key"], trips["sink"] = (np.array([values[w] for w in walkers], dtype=np.str_) for values in (self._key, self._sink))
        stuck = []
        for walker in walkers:
            if (at := stuck_at(self._track.get(walker, []))) is not None:
                stuck.append({"key": self._key[walker], "group": GROUPS[self._group[walker]], "t": round(at[0], 1), "x": round(at[1], 2), "y": round(at[2], 2)})
        return CrowdRun(self.grid, self.seconds, self.warmup_s, self._flow, trips, stuck, dict(meta or {}))


@attrs.frozen
class Delay:
    """How much longer one group's trips take in a layout than in the reference, over the walkers that finished both."""

    pairs: int
    reference_s: float
    """Their mean trip in the reference."""
    extra_s: float
    """Their mean extra trip time."""
    lost: int
    """Walkers that finished in the reference and not in the layout."""
    gained: int

    @property
    def share(self) -> float:
        """The paper's C_g: extra over reference travel time."""
        return self.extra_s / self.reference_s if self.reference_s > 0.0 else math.nan


def delay(reference: CrowdRun, layout: CrowdRun, *, sources: Iterable[str] | None = None) -> dict[str, Delay]:
    """The delay of each group and of `all`, over the walkers that entered after the warm-up (of `sources` only, if given).

    A trip starts when the walker arrives at its source, so time spent waiting for room to enter counts."""
    if (reference.seconds, reference.warmup_s) != (layout.seconds, layout.warmup_s):
        raise ValueError("the runs cover different times")
    keep = None if sources is None else set(sources)
    a, b = reference.trips, layout.trips
    where = {key: i for i, key in enumerate(b["key"].tolist())}
    rows: dict[str, list[tuple[float, float]]] = {g: [] for g in (*GROUPS, "all")}
    lost = dict.fromkeys(rows, 0)
    gained = dict.fromkeys(rows, 0)
    for i, key in enumerate(a["key"].tolist()):
        if a["arrived"][i] < reference.warmup_s or (keep is not None and key.rpartition("#")[0] not in keep):
            continue
        j = where.get(key)
        group = GROUPS[int(a["group"][i])]
        before = float(a["ended"][i] - a["arrived"][i])
        after = float(b["ended"][j] - b["arrived"][j]) if j is not None else math.nan
        for g in (group, "all"):
            if math.isfinite(before) and math.isfinite(after):
                rows[g].append((before, after))
            elif math.isfinite(before):
                lost[g] += 1
            elif math.isfinite(after):
                gained[g] += 1
    out = {}
    for g, pairs in rows.items():
        t = np.array(pairs, dtype=float).reshape(-1, 2)
        out[g] = Delay(len(t), float(t[:, 0].mean()) if len(t) else math.nan, float((t[:, 1] - t[:, 0]).mean()) if len(t) else math.nan, lost[g], gained[g])
    return out


def pooled(runs: Sequence[CrowdRun]) -> CrowdRun:
    """Runs of one layout at several seeds as one: their maps averaged over the time they cover. Trips stay per run (the
    walkers of two seeds are different people), so a pooled run has none."""
    first = runs[0]
    if any(r.grid != first.grid for r in runs):
        raise ValueError("the runs are on different grids")
    none = {name: np.zeros(0) for name in TRIP_FIELDS} | {name: np.zeros(0, dtype=np.str_) for name in ("key", "sink")}
    return CrowdRun(first.grid, sum(r.seconds for r in runs), first.warmup_s, np.sum([r.flow for r in runs], axis=0), none, [s for r in runs for s in r.stuck], {"runs": len(runs)})
