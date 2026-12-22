"""What a layout costs a walker group on its own trips: the time its members lose between the site's entrances because
of what stands on the floor, against the building empty of everything a layout places (its movable objects and its
stations).

`Floor` is the floor one group walks on in the empty building: the cells of the NAV@r raster (walls, doors, what cannot
move) a body of the group's radius fits on, and the site's stairs and escalators for the groups that climb. `Trips` are
the group's walks over it, weighed by the crowd's flows. A layout blocks cells; `Trips.walk` gives every trip's seconds
past them, from scratch or from the walk before a change, walking only the trips the changed cells can touch. The
shortest walk runs along the grid's moves and is pulled taut, so a detour counts as long as it is.

**The way a trip takes** is the way HumanSim's planner routes it (`NavMeshPlanner`). A walker plans with its radius plus
the planner's clearance margin from walls and boxes (`plan_m`: `use_points.route_clearance`, which is
`NavMeshPlanner.clearance_for` with HumanSim's default `global_planner.clearance_margin`; a wheelchair user 0.6 m, so a
way 1.2 m wide, adults and long-cane users 0.5 m). The cells that keep that from every wall and from everything a
layout places are the *planning floor*. A trip whose ends lie within `END_SNAP_M` of the planning floor, joined there,
runs on it (`Walked.planned`). Any other falls back to the shortest way its body fits (HumanSim's inflation router,
which picks a way by length, blind to its width). So a layout that opens a way of the planning width moves a trip off
a narrow aisle, and one that closes it sends the trip down the aisle, as in the simulator.

**Stretches taken by turns.** Where a fallback way runs off the planning floor (an aisle, a door, a corridor or a gap
between chairs narrower than the planning width), walkers meeting there cannot pass: HumanSim lets one end of such a
stretch go at a time (`NavMeshPlanner._take_turns`), and one that comes to it while someone coming the other way is
inside holds before it until the stretch is clear. Two such runs of a way with less room between them than a walker
needs to wait in are one stretch: HumanSim's `TURN_HOLD` and how far the body reaches behind its middle (`turn_room_m`,
`NavMeshPlanner._turn_way`). A chain of pinches between office chairs is one stretch, as long as the chain. Opposing walkers come at a rate lambda, each in the stretch for tau = L / v. At the low
loads of such stretches it is busy with one of them a share lambda tau of the time, and a walker that finds it busy
waits out the rest of that one's passage, tau / 2 on average: a wait of lambda tau^2 / 2 = (lambda / v^2) L^2 / 2, summed
over the opposing walkers by their own speeds. The opposing walkers are the crowd's trips, every group's (`crowd`),
walked on the site as it is, that cross the stretch against the walker; without a crowd (`all_pairs`) no one waits. A
wait adds to the trip's seconds, not to its choice of way: HumanSim's fallback does not weigh it either.

**Reachability at the planning width.** `Trips.unplanned` is the share of a group's trips with no planning way: on
office_1, the wheelchair users' trips into the east block and the west desks in every layout. The optimizer ranks layouts
by it first (`optimize`)."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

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
#: A trip's end snaps to the group's floor within this, else the group does not make that trip [m]; and to the
#: planning floor within this along the floor, else the trip has no planning way
END_SNAP_M = 1.5
#: Two sums of grid steps closer than this are equal [s]
_EQUAL_S = 2e-3


@functools.cache
def turn_room_m(group: str) -> float:
    """How far apart two narrow runs of a way are one stretch for `group`, below it [m]: HumanSim's `TURN_HOLD` and how
    far the body reaches behind its middle, half the footprint of the group's agent type (a wheelchair's 1.1 m), its
    radius where that is more (`NavMeshPlanner._turn_way`, `_half_length`)."""
    from arena_humansim.core.agents import BUILTIN_AGENTS
    from arena_humansim.global_planner.navmesh import TURN_HOLD

    from .infra import GROUPS

    agent = BUILTIN_AGENTS.get({g: kind for g, kind, _ in GROUPS}.get(group, GROUPS[0][1]))
    length = float(agent.locomotion.footprint_length.mean) if agent is not None else 0.0
    return float(TURN_HOLD) + max(BODY_M[group], length / 2.0)


@functools.cache
def plan_m(group: str) -> float:
    """How far from walls and boxes HumanSim routes a member of `group` where a way keeps it [m]: its radius plus the
    planner's clearance margin, rounded up to the planner's step (`use_points.route_clearance`)."""
    from arena_simulation_setup.metrics.use_points import route_clearance

    return float(route_clearance(BODY_M[group]))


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
    """The floor one group walks on in the empty building (see the module doc): per cell whether it keeps the group's
    planning clearance (`roomy`)."""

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
    roomy: np.ndarray
    plan_m: float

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
        planning = plan_m(group)
        roomy = clear[rows, cols] >= planning - 1e-9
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
            roomy,
            planning,
        )

    @property
    def cells(self) -> int:
        return len(self.centres)

    def cell(self, point: Point, snap_m: float = END_SNAP_M) -> int | None:
        """The floor cell nearest to `point`, None further than `snap_m`."""
        off, i = self.tree.query(point)
        return int(i) if off <= snap_m else None

    def covered(self, geometry: BaseGeometry) -> Cover:
        """The cells where `geometry` stands that a body of the group cannot stand on, and those it takes from the
        planning floor."""
        import numpy as np
        import shapely

        body, reach = BODY_M[self.group], self.plan_m
        x0, y0, x1, y1 = geometry.bounds
        near = np.flatnonzero((self.centres[:, 0] > x0 - reach) & (self.centres[:, 0] < x1 + reach) & (self.centres[:, 1] > y0 - reach) & (self.centres[:, 1] < y1 + reach))
        off = shapely.distance(shapely.points(self.centres[near]), geometry)
        return Cover(near[off <= body - 1e-9], near[off <= reach - 1e-9])


@attrs.frozen(eq=False)
class Cover:
    """What a thing takes from a group's floor: the cells a body cannot stand on (`body`), and the cells it takes from
    the planning floor (`near`, `body` among them)."""

    body: np.ndarray
    near: np.ndarray


@attrs.frozen(eq=False)
class Walked:
    """The trips of a group past what a layout places: per cell how many things cover it and how many take it from the
    planning floor; per trip its seconds along the grid and pulled taut with its waits, and whether it has a planning
    way."""

    blocked: np.ndarray
    near: np.ndarray
    grid_s: np.ndarray
    taut_s: np.ndarray
    planned: np.ndarray


class Trips:
    """One group's trips between the ends of `demand` on `floor`: `starts` and `goals` (cells) with their share of the
    group's trips (`weight`, sums to 1) and their walkers per second (`rate`), and the empty floor's seconds from every
    start and to every goal along its body's floor, the least any way of the trip can take. `dropped` is the share of
    the demand the group's floor has no walk for (a wheelchair at a stair's head)."""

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
        self._snap_s = END_SNAP_M / floor.speed_mps
        self._room_m = turn_room_m(floor.group)
        self._work = (np.empty(n), np.zeros(n, dtype=np.int64), np.empty(n, dtype=np.int64), np.empty(17 * n), np.empty(17 * n, dtype=np.int64), np.empty(n, dtype=np.int64))
        self._epoch, self._stamp = 0, 0
        self._none = np.zeros(n, dtype=np.int16)
        self._crowd = _crowd_arrays(n, [], [])
        self.from_start = np.stack([self._field(s, forward=True) for s in starts]) if starts else np.zeros((0, n), dtype=np.float32)
        self.to_goal = np.stack([self._field(g, forward=False) for g in goals]) if goals else np.zeros((0, n), dtype=np.float32)
        row_s, row_g = {c: i for i, c in enumerate(starts)}, {c: i for i, c in enumerate(goals)}
        kept = [(a, b, q) for (a, b), q in sorted(rates.items()) if math.isfinite(self.from_start[row_s[a], b])]
        if not kept:
            raise ValueError(f"the group {floor.group!r} has no trip it can walk on the empty floor")
        rate = np.array([q for _, _, q in kept])
        self.starts = np.array([a for a, _, _ in kept], dtype=np.int64)
        self.goals = np.array([b for _, b, _ in kept], dtype=np.int64)
        self.start_row = np.array([row_s[a] for a, _, _ in kept], dtype=np.int64)
        self.goal_row = np.array([row_g[b] for _, b, _ in kept], dtype=np.int64)
        self.rate = rate
        self.weight = rate / rate.sum()
        self.dropped = 1.0 - float(rate.sum()) / total if total > 0 else 0.0
        #: Per trip end, the floor cells within `END_SNAP_M` of it: where its planning way may begin
        self._around = {int(c): np.asarray(floor.tree.query_ball_point(floor.centres[c], END_SNAP_M), dtype=np.int64) for c in {*self.starts.tolist(), *self.goals.tolist()}}
        self._walk_empty()

    def _walk_empty(self) -> None:
        import numpy as np

        none, trips = self._none, len(self.starts)
        self.empty = self._walk(none, none, np.arange(trips), np.full(trips, math.inf), np.full(trips, math.inf), np.zeros(trips, dtype=np.bool_))
        #: The mean seconds of a trip on the empty floor
        self.mean_s = float(self.weight @ self.empty.taut_s)

    def _links(self, forward: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import numpy as np

        f = self.floor
        heads, tails = (f.link_from, f.link_to) if forward else (f.link_to, f.link_from)
        has = np.zeros(f.cells, dtype=np.bool_)
        has[heads] = True
        return heads, tails, f.link_s, has

    def _field(self, cell: int, *, forward: bool) -> np.ndarray:
        import numpy as np

        from . import route_kernels as kernels

        best, seen, parent, key, item, _ = self._work
        self._epoch += 1
        kernels.search(self.floor.neighbours, self._step_s, self._none, *self._links(forward), cell, -1, best, best, seen, parent, self._epoch, key, item, 0.0)
        return np.where(seen == self._epoch, best, np.inf).astype(np.float32)

    def _closed(self, blocked: np.ndarray, near: np.ndarray) -> np.ndarray:
        """Per cell whether it is off the planning floor."""
        return ((blocked > 0) | (near > 0) | ~self.floor.roomy).astype("uint8")

    def _walk(self, blocked: np.ndarray, near: np.ndarray, todo: np.ndarray, grid_s: np.ndarray, taut_s: np.ndarray, planned: np.ndarray) -> Walked:
        from . import route_kernels as kernels

        f = self.floor
        closed = self._closed(blocked, near)
        self._epoch, self._stamp = kernels.walk_pairs(
            f.neighbours,
            self._step_s,
            self._cell_s,
            CELL_M,
            self._room_m,
            f.ids,
            f.rows,
            f.cols,
            blocked,
            closed,
            # off the planning floor where a body stands
            (closed > 0) & (blocked == 0),
            *self._links(True),
            self.starts,
            self.goals,
            self.goal_row,
            self.to_goal,
            self._snap_s,
            self._crowd,
            todo,
            grid_s,
            taut_s,
            planned,
            self._work,
            self._epoch,
            self._stamp,
        )
        return Walked(blocked, near, grid_s, taut_s, planned)

    def ways(self, walked: Walked | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per trip, the rows and columns of the cells of its way past what `walked` places (the empty floor without),
        from its start."""
        from . import route_kernels as kernels

        f = self.floor
        blocked, near = (self._none, self._none) if walked is None else (walked.blocked, walked.near)
        closed = self._closed(blocked, near)
        out = []
        for p in range(len(self.starts)):
            n, self._epoch = kernels.way_of(f.neighbours, self._step_s, blocked, closed, *self._links(True), int(self.starts[p]), int(self.goals[p]), self.to_goal[self.goal_row[p]], self._snap_s, self._work, self._epoch)
            cells = self._work[5][:n][::-1]
            out.append((f.rows[cells], f.cols[cells]))
        return out

    def meet(self, ways: Sequence[tuple[np.ndarray, np.ndarray]], a: Sequence[float]) -> None:
        """The crowd the trips meet: its `ways` (rows and columns of their cells, from their starts, on this floor's
        grid) and per way its walkers per second over their speed squared (`a`); the empty floor walked anew."""
        self._crowd = _crowd_arrays(self.floor.cells, [self.floor.ids[r, c] for r, c in ways], list(a), ways)
        self._walk_empty()

    def moved(self, before: Walked, freed: Sequence[Cover], taken: Sequence[Cover]) -> Walked:
        """The trips after the cells of `freed` (one cover a thing) are given up and those of `taken` covered."""
        import numpy as np

        from . import route_kernels as kernels

        if not freed and not taken:
            return before
        blocked, near = before.blocked.copy(), before.near.copy()
        for c in freed:
            blocked[c.body] -= 1
            near[c.near] -= 1
        for c in taken:
            blocked[c.body] += 1
            near[c.near] += 1
        cells = np.unique(np.concatenate([c.near for c in (*freed, *taken)]))
        was = (before.blocked[cells] > 0, (before.blocked[cells] > 0) | (before.near[cells] > 0) | ~self.floor.roomy[cells])
        now = (blocked[cells] > 0, (blocked[cells] > 0) | (near[cells] > 0) | ~self.floor.roomy[cells])
        changed = cells[(was[0] != now[0]) | (was[1] != now[1])]
        if not len(changed):
            return Walked(blocked, near, before.grid_s, before.taut_s, before.planned)
        todo = kernels.touched(self.from_start, self.to_goal, self.start_row, self.goal_row, before.grid_s, changed, _EQUAL_S)
        if np.any(was[1] & ~now[1]):
            # a planning way may open for a trip that had none, however much longer than its way now
            todo = np.union1d(todo, self._may_join(self._closed(blocked, near), before.planned))
        return self._walk(blocked, near, todo, before.grid_s.copy(), before.taut_s.copy(), before.planned.copy())

    def _may_join(self, closed: np.ndarray, planned: np.ndarray) -> np.ndarray:
        """The trips without a planning way whose ends lie within `END_SNAP_M` of one piece of the planning floor."""
        import numpy as np
        from scipy import ndimage

        f = self.floor
        roomy = closed == 0
        grid = np.zeros(f.ids.shape, dtype=np.bool_)
        grid[f.rows[roomy], f.cols[roomy]] = True
        labels, count = cast("tuple[np.ndarray, int]", ndimage.label(grid))
        piece = np.where(roomy, labels[f.rows, f.cols], 0)
        # the links join the pieces they lead between
        root = np.arange(count + 1)

        def find(x: int) -> int:
            while root[x] != x:
                root[x] = root[root[x]]
                x = int(root[x])
            return x

        for a, b in zip(f.link_from.tolist(), f.link_to.tolist(), strict=True):
            if piece[a] and piece[b]:
                root[find(int(piece[a]))] = find(int(piece[b]))
        piece = np.array([find(int(x)) for x in range(count + 1)])[piece]
        out = [p for p in np.flatnonzero(~planned).tolist() if np.intersect1d(piece[self._around[int(self.starts[p])]], piece[self._around[int(self.goals[p])]]).max(initial=0) > 0]
        return np.asarray(out, dtype=np.int64)

    def walk(self, things: Sequence[Cover]) -> Walked:
        """The trips past `things`, what each covers."""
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

    def unplanned(self, walked: Walked) -> float:
        """The share of the trips without a planning way: those that take a narrow one, or none."""
        return float(self.weight @ ~walked.planned)

    def detour_s(self, stop: int) -> np.ndarray:
        """Per trip, the seconds a stop at the cell `stop` adds to it, on the empty floor."""
        import numpy as np

        return np.maximum(self.from_start[self.start_row, stop] + self.to_goal[self.goal_row, stop] - self.empty.grid_s, 0.0)


def crowd(trips: Sequence[Trips], walked: Sequence[Walked]) -> None:
    """Each group's trips of `trips` meet the crowd of them all where they take turns: every trip's way past what
    `walked` places (per group; the site as it is, whose aisles a layout keeps or narrows: the empty floor has none), at
    its walkers per second and its group's speed (see the module doc). Walks made before are of the trips without it."""
    ways, a = [], []
    for t, w in zip(trips, walked, strict=True):
        for way, rate in zip(t.ways(w), t.rate.tolist(), strict=True):
            ways.append(way)
            a.append(rate / t.floor.speed_mps**2)
    shapes = {t.floor.ids.shape for t in trips}
    if len(shapes) > 1:
        raise ValueError(f"the groups' floors lie on different grids: {sorted(shapes)}")
    for t in trips:
        t.meet(ways, a)


def _crowd_arrays(cells: int, on_floor: Sequence[np.ndarray], a: Sequence[float], ways: Sequence[tuple[np.ndarray, np.ndarray]] = ()) -> tuple[np.ndarray, ...]:
    """The crowd as `route_kernels.walk_pairs` takes it: per floor cell the ways through it and where along them
    (`on_floor`: per way its cells on this floor, -1 off it), each way's cells and its `a`, and the marks."""
    import numpy as np

    lengths = [len(c) for c in on_floor]
    q_ptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    flat = np.concatenate(on_floor).astype(np.int64) if on_floor else np.zeros(0, dtype=np.int64)
    way = np.repeat(np.arange(len(on_floor), dtype=np.int64), lengths)
    pos = np.arange(len(flat), dtype=np.int64) - q_ptr[way] if len(flat) else np.zeros(0, dtype=np.int64)
    on = flat >= 0
    order = np.argsort(flat[on], kind="stable")
    cf_cell, cf_path, cf_pos = flat[on][order], way[on][order], pos[on][order]
    cf_ptr = np.searchsorted(cf_cell, np.arange(cells + 1)).astype(np.int64)
    q_rows = np.concatenate([r for r, _ in ways]).astype(np.int64) if ways else np.zeros(0, dtype=np.int64)
    q_cols = np.concatenate([c for _, c in ways]).astype(np.int64) if ways else np.zeros(0, dtype=np.int64)
    n = len(on_floor)
    return (cf_ptr, cf_path, cf_pos, q_ptr, q_rows, q_cols, np.asarray(a, dtype=float), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64))


def _moves() -> np.ndarray:
    from .route_kernels import MOVES

    return MOVES


__all__ = ["BODY_M", "CELL_M", "Cover", "Floor", "Trips", "Walked", "all_pairs", "crowd", "group_flows", "plan_m", "turn_room_m"]
