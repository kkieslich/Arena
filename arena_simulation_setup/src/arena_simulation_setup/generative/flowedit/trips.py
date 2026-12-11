"""What a layout costs a walker group on its own trips: the time its members lose between the site's entrances because
of what stands on the floor, against the building empty of everything a layout places (its movable objects and its
stations).

`Floor` is the floor one group walks on in the empty building: the cells of the NAV@r raster (walls, doors, what cannot
move) a body of the group's radius fits on, and the site's stairs and escalators for the groups that climb. `Trips` are
the group's walks over it, weighed by the crowd's flows. A layout blocks cells; `Trips.walk` gives every trip's seconds
past them, from scratch or from the walk before a change, walking only the trips the changed cells can touch. The
shortest walk runs along the grid's moves and is pulled taut, so a detour counts as long as it is."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import attrs

from . import demand as DE
from . import walkway as WK

if TYPE_CHECKING:
    import numpy as np
    from shapely.geometry.base import BaseGeometry

    from arena_simulation_setup.metrics.navr_filter import NavrBase

Point = tuple[float, float]

#: The floor's cell size [m]: a passage a body fits through with this much to spare is always found
CELL_M = 0.2
#: How far a group's body reaches from its middle [m]: HumanSim's agent radii (types adult, wheelchair_manual and
#: blind_white_cane); `all`, a crowd recorded as one group, as the adults
BODY_M: Mapping[str, float] = {"adult": 0.25, "wheelchair": 0.325, "long_cane": 0.25, "all": 0.25}
#: A trip's end snaps to the group's floor within this, else the group does not make that trip [m]
END_SNAP_M = 1.5
#: Two sums of grid steps closer than this are equal [s]
_EQUAL_S = 2e-3


def group_flows(scenario: Mapping[str, Any], groups: Sequence[str]) -> dict[str, WK.WalkerDemand]:
    """Per group of `groups`, the demand of the crowd `scenario`'s sources of its agent type (`infra.GROUPS`; a type of no
    group walks with the adults); a group no source names takes the whole crowd's."""
    from .infra import GROUPS

    types = {agent_type: group for group, agent_type, _ in GROUPS}
    regions = scenario.get("regions") or {}

    def group_of(region: Mapping[str, Any]) -> str:
        agent = (region.get("config") or {}).get("agent") or {}
        return types.get(str(agent.get("agent_type", "")).rsplit("/", 1)[-1].removesuffix(".yaml"), GROUPS[0][0])

    out = {}
    for group in groups:
        mine = {name: r for name, r in regions.items() if r.get("type") != "source" or group_of(r) == group}
        demand = WK.WalkerDemand.from_scenario({**scenario, "regions": mine})
        out[group] = demand if demand.flows else WK.WalkerDemand.from_scenario(scenario)
    return out


def all_pairs(ends: Sequence[Point]) -> WK.WalkerDemand:
    """A demand of one walker each way between every two of `ends`, for a site without a crowd."""
    import shapely

    regions = tuple((f"end_{i}", tuple((float(x), float(y)) for x, y in shapely.Point(p).buffer(0.1, quad_segs=1).exterior.coords)[:-1]) for i, p in enumerate(ends))
    flows = tuple(WK.Flow(a, b, 1.0) for a, _ in regions for b, _ in regions if a != b)
    return WK.WalkerDemand(regions, flows)


@attrs.frozen(eq=False)
class Floor:
    """The floor one group walks on in the empty building (see the module doc)."""

    group: str
    speed_mps: float
    x0: float
    y0: float
    ids: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    centres: np.ndarray
    neighbours: np.ndarray
    link_from: np.ndarray
    link_to: np.ndarray
    link_s: np.ndarray
    tree: Any

    @classmethod
    def of(cls, base: NavrBase, walks: DE.Walks, group: str, speed_mps: float | None = None) -> Floor:
        """`group`'s floor on `base` (the empty building's) with the links of `walks`."""
        import numpy as np
        from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]  # star-imported from a compiled module pyright cannot read

        from arena_simulation_setup.metrics.navr_filter import _clearance

        from . import route_kernels as kernels

        speed = DE.WALK_SPEED_MPS.get(group, DE.WALK_SPEED_MPS["adult"]) if speed_mps is None else speed_mps
        k = max(1, round(CELL_M / base.resolution))
        clear = _clearance(~base.occupied, base.resolution)[k // 2 :: k, k // 2 :: k]
        free = clear >= BODY_M[group]
        ids = np.full(free.shape, -1, dtype=np.int32)
        rows, cols = np.nonzero(free)
        if not len(rows):
            raise ValueError(f"no floor the group {group!r} fits on")
        ids[rows, cols] = np.arange(len(rows), dtype=np.int32)
        ox, oy = base.origin
        height = base.occupied.shape[0]
        centres = np.column_stack([ox + (cols * k + k // 2 + 0.5) * base.resolution, oy + (height - (rows * k + k // 2) - 0.5) * base.resolution])
        tree = cKDTree(centres)
        climbs = group not in DE.STEP_FREE
        links = [(int(tree.query(walks.floor.centres[e.head])[1]), int(tree.query(walks.floor.centres[e.tail])[1]), e.seconds(speed)) for e in walks.links if climbs or e.kind not in DE.STEP_KINDS]
        heads, tails, seconds = zip(*links, strict=True) if links else ((), (), ())
        rows, cols = rows.astype(np.int64), cols.astype(np.int64)
        cell = k * base.resolution
        return cls(
            group,
            speed,
            float(centres[:, 0].min()) - cell / 2.0,
            float(centres[:, 1].min()) - cell / 2.0,
            ids,
            rows,
            cols,
            centres,
            kernels.neighbours(ids, rows, cols),
            np.array(heads, dtype=np.int64),
            np.array(tails, dtype=np.int64),
            np.array(seconds, dtype=float),
            tree,
        )

    @property
    def cells(self) -> int:
        return len(self.centres)

    def cell(self, point: Point, snap_m: float = END_SNAP_M) -> int | None:
        """The floor cell nearest to `point`, None further than `snap_m`."""
        off, i = self.tree.query(point)
        return int(i) if off <= snap_m else None

    def covered(self, geometry: BaseGeometry) -> np.ndarray:
        """The cells a body of the group cannot stand on where `geometry` stands."""
        import numpy as np
        import shapely

        reach = BODY_M[self.group]
        x0, y0, x1, y1 = geometry.bounds
        near = np.flatnonzero((self.centres[:, 0] > x0 - reach) & (self.centres[:, 0] < x1 + reach) & (self.centres[:, 1] > y0 - reach) & (self.centres[:, 1] < y1 + reach))
        return near[shapely.dwithin(shapely.points(self.centres[near]), geometry, reach - 1e-9)]


@attrs.frozen(eq=False)
class Walked:
    """The trips of a group past what a layout blocks: per cell how many things cover it, and per trip its seconds along
    the grid and pulled taut."""

    blocked: np.ndarray
    grid_s: np.ndarray
    taut_s: np.ndarray


class Trips:
    """One group's trips between the ends of `demand` on `floor`: `starts` and `goals` (cells) with their share of the
    group's trips (`weight`, sums to 1), and the empty floor's seconds from every start and to every goal. `dropped` is
    the share of the demand the group's floor has no walk for (a wheelchair at a stair's head)."""

    def __init__(self, floor: Floor, demand: WK.WalkerDemand) -> None:
        import numpy as np
        import shapely

        self.floor = floor
        ends: dict[str, int | None] = {}
        for name, ring in demand.regions:
            p = shapely.Polygon(ring).representative_point()
            ends[name] = floor.cell((float(p.x), float(p.y)))
        rates: dict[tuple[int, int], float] = {}
        total = 0.0
        for flow in demand.flows:
            a, b = ends.get(flow.source), ends.get(flow.sink)
            total += flow.rate
            if a is not None and b is not None and a != b:
                rates[(a, b)] = rates.get((a, b), 0.0) + flow.rate
        starts, goals = sorted({a for a, _ in rates}), sorted({b for _, b in rates})
        n = floor.cells
        self._step_s = CELL_M * np.hypot(*_moves().T) / floor.speed_mps
        self._cell_s = CELL_M / floor.speed_mps
        self._work = (np.empty(n), np.zeros(n, dtype=np.int64), np.empty(n, dtype=np.int64), np.empty(17 * n), np.empty(17 * n, dtype=np.int64), np.empty(n, dtype=np.int64))
        self._epoch = 0
        none = np.zeros(n, dtype=np.int16)
        self.from_start = np.stack([self._field(s, none, forward=True) for s in starts]) if starts else np.zeros((0, n), dtype=np.float32)
        self.to_goal = np.stack([self._field(g, none, forward=False) for g in goals]) if goals else np.zeros((0, n), dtype=np.float32)
        row_s, row_g = {c: i for i, c in enumerate(starts)}, {c: i for i, c in enumerate(goals)}
        kept = [(a, b, q) for (a, b), q in sorted(rates.items()) if math.isfinite(self.from_start[row_s[a], b])]
        if not kept:
            raise ValueError(f"the group {floor.group!r} has no trip it can walk on the empty floor")
        rate = np.array([q for _, _, q in kept])
        self.starts = np.array([a for a, _, _ in kept], dtype=np.int64)
        self.goals = np.array([b for _, b, _ in kept], dtype=np.int64)
        self.start_row = np.array([row_s[a] for a, _, _ in kept], dtype=np.int64)
        self.goal_row = np.array([row_g[b] for _, b, _ in kept], dtype=np.int64)
        self.weight = rate / rate.sum()
        self.dropped = 1.0 - float(rate.sum()) / total if total > 0 else 0.0
        self.empty = self._walk(none, np.arange(len(kept)), np.full(len(kept), math.inf), np.full(len(kept), math.inf))
        #: The mean seconds of a trip on the empty floor
        self.mean_s = float(self.weight @ self.empty.taut_s)

    def _links(self, forward: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import numpy as np

        f = self.floor
        heads, tails = (f.link_from, f.link_to) if forward else (f.link_to, f.link_from)
        has = np.zeros(f.cells, dtype=np.bool_)
        has[heads] = True
        return heads, tails, f.link_s, has

    def _field(self, cell: int, blocked: np.ndarray, *, forward: bool) -> np.ndarray:
        import numpy as np

        from . import route_kernels as kernels

        best, seen, parent, key, item, _ = self._work
        self._epoch += 1
        kernels.search(self.floor.neighbours, self._step_s, blocked, *self._links(forward), cell, -1, best, best, seen, parent, self._epoch, key, item)
        return np.where(seen == self._epoch, best, np.inf).astype(np.float32)

    def _walk(self, blocked: np.ndarray, todo: np.ndarray, grid_s: np.ndarray, taut_s: np.ndarray) -> Walked:
        from . import route_kernels as kernels

        f = self.floor
        self._epoch = kernels.walk_pairs(f.neighbours, self._step_s, self._cell_s, f.ids, f.rows, f.cols, blocked, *self._links(True), self.starts, self.goals, self.goal_row, self.to_goal, todo, grid_s, taut_s, self._work, self._epoch)
        return Walked(blocked, grid_s, taut_s)

    def moved(self, before: Walked, freed: Sequence[np.ndarray], taken: Sequence[np.ndarray]) -> Walked:
        """The trips after the cells of `freed` (one array a thing) are given up and those of `taken` covered."""
        import numpy as np

        from . import route_kernels as kernels

        blocked = before.blocked.copy()
        for cells in freed:
            blocked[cells] -= 1
        for cells in taken:
            blocked[cells] += 1
        changed = np.unique(np.concatenate([*freed, *taken])) if freed or taken else np.empty(0, dtype=np.int64)
        changed = changed[(blocked[changed] > 0) != (before.blocked[changed] > 0)]
        if not len(changed):
            return Walked(blocked, before.grid_s, before.taut_s)
        todo = kernels.touched(self.from_start, self.to_goal, self.start_row, self.goal_row, before.grid_s, changed, _EQUAL_S)
        if not len(todo):
            return Walked(blocked, before.grid_s, before.taut_s)
        return self._walk(blocked, todo, before.grid_s.copy(), before.taut_s.copy())

    def walk(self, things: Sequence[np.ndarray]) -> Walked:
        """The trips past `things`, the cells each covers."""
        return self.moved(self.empty, (), things)

    def lost_s_h(self, walked: Walked) -> float:
        """The seconds a member loses per hour of walking, against the empty floor: a trip with no way left loses all of
        its time."""
        import numpy as np

        lost = np.where(np.isfinite(walked.taut_s), np.maximum(walked.taut_s - self.empty.taut_s, 0.0), self.mean_s)
        return 3600.0 * float(self.weight @ lost) / self.mean_s

    def cut_off(self, walked: Walked) -> float:
        """The share of the trips with no way left."""
        import numpy as np

        return float(self.weight @ ~np.isfinite(walked.taut_s))

    def detour_s(self, stop: int) -> np.ndarray:
        """Per trip, the seconds a stop at the cell `stop` adds to it, on the empty floor."""
        import numpy as np

        return np.maximum(self.from_start[self.start_row, stop] + self.to_goal[self.goal_row, stop] - self.empty.grid_s, 0.0)


def _moves() -> np.ndarray:
    from .route_kernels import MOVES

    return MOVES


__all__ = ["BODY_M", "CELL_M", "Floor", "Trips", "Walked", "all_pairs", "group_flows"]
