"""Furniture that is used together, and the floor its users need: what an office planner asks of a layout besides what
the walking crowd needs (`clearance`, `walkway`).

**Groups** (`grouped`). Objects that are one piece of furniture to their users move as one:

- a seat and the table it stands at: the nearest table within `SEAT_M`;
- tables pushed together into one top: they overlap, or touch along a whole long side (a meeting table's modules, two
  desks back to back, not the desks of a row end to end);
- an object standing mostly inside another's floor (a box under a shelf) or on another (a stack of boxes);
- the posts of a queue line that touch.

Such a group takes its members' convex hull and goes where its largest member goes. Where one of it cannot move (a
built-in counter), none of it moves. So a layout never takes a chair from its desk or a module out of a meeting table.

**Use floor** (`ClassifiedObject.use_local`). The floor people need to use an object, which no wall, door or other object
may take, whatever pose the object gets:

- at each seat of a table `SEAT_DEPTH_M` deep from the table's edge, `DESK_WIDTH_M` wide at a desk and
  `SEAT_WIDTH_M` at any other table. At a desk that is the movement area of ASR A1.2 (5.1.1: at least 1.50 m2; 5.1.2:
  at least 1.00 m deep and wide; 5.1.5: no other object and no traffic route on it);
- in front of a cabinet `STORE_DEPTH_M`, to pull a drawer and stand before it (our choice).

**Usable seats** (`usable_seats`, `lost_seats`). A layout takes no workplace and no meeting seat away. Every seat of a
table that someone reaches from an exit today they still reach: past gaps of `ROUTE_M` (ASR A2.3:2022 Table 1 row 8, the
way to a personal workplace), and a wheelchair user past gaps of `WHEELCHAIR_M` (2010 ADA 403.5.1, as `walkway`) with a
circle of `TURN_M` to turn in beside the seat, the loose seats there pushed aside (ASR V3a.2 annex A1.2: 1.50 x 1.50 m
at a workplace). What the site as it is does not give, a layout need not give.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import attrs

from . import place
from .clearance import JOIN_M

if TYPE_CHECKING:
    import numpy as np
    import shapely
    import shapely.affinity
    from shapely.geometry.base import BaseGeometry

    from .edit import Site
    from .movable import ClassifiedObject

Point = tuple[float, float]

#: A seat this close to a table stands at it: a chair pushed back by someone who got up (our choice) [m]
SEAT_M = 0.6
#: Two tables are one top where they touch along this share of the shorter one's long side
TOP_SHARE = 0.75
#: An object is part of another that holds at least this share of its floor
INSIDE_SHARE = 0.5
#: ... and stands on one that stands this much lower [m]
STACK_M = 0.05
#: The floor a seat's user needs, from the table's edge on, and its width at a desk and at any other table [m]
SEAT_DEPTH_M, DESK_WIDTH_M, SEAT_WIDTH_M = 1.0, 1.5, 0.6
#: The floor before a cabinet: a drawer's pull and a person [m]
STORE_DEPTH_M = 1.0
#: Widths of the way to a seat, on foot and in a wheelchair, and the circle a wheelchair turns in beside it [m]
ROUTE_M, WHEELCHAIR_M, TURN_M = 0.6, 0.9, 1.5
#: A seat is reached where a body on the way comes this close to where its user's floor ends (a chair pushed back stands
#: there); the turning circle's middle lies within this [m]
REACH_M, TURN_REACH_M = 0.5, 1.5

SEAT_KINDS = frozenset({"chair", "stool", "sofa", "bench"})
TABLE_KINDS = frozenset({"table", "desk", "counter"})
STORE_KINDS = frozenset({"cabinet"})
QUEUE_KINDS = frozenset({"barrier"})
#: Demand classes of objects whose asset names no kind
SEAT_CLASSES, TABLE_CLASSES, WORK_CLASSES = frozenset({"chair", "gathering_area"}), frozenset({"desk", "counter"}), frozenset({"desk"})
#: What runs on mains power, so that what carries it needs an outlet
PLUGGED_WORDS = frozenset({"monitor", "printer", "laptop", "computer", "display", "screen"})


def _kinds(c: ClassifiedObject) -> set[str]:
    return {t.partition("::")[2] for t in c.tags if t.startswith("kind::")}


def is_seat(c: ClassifiedObject) -> bool:
    kinds = _kinds(c)
    return bool(kinds & SEAT_KINDS) if kinds else c.demand_class in SEAT_CLASSES


def is_table(c: ClassifiedObject) -> bool:
    kinds = _kinds(c)
    return bool(kinds & TABLE_KINDS) or (not kinds and c.demand_class in TABLE_CLASSES)


def is_store(c: ClassifiedObject) -> bool:
    return bool(_kinds(c) & STORE_KINDS)


def is_desk(c: ClassifiedObject) -> bool:
    """Whether people work at table `c`."""
    return c.demand_class in WORK_CLASSES


def _on_floor(c: ClassifiedObject) -> bool:
    from .movable import MAX_FLOOR_Z_M, MIN_FLOOR_Z_M

    return c.footprint is not None and c.support_parent is None and MIN_FLOOR_Z_M <= c.z_rel <= MAX_FLOOR_Z_M


def seats_at(objects: Sequence[ClassifiedObject]) -> dict[str, str]:
    """The seats that stand at a table, each with its nearest one, by name."""
    out = {}
    for level in {c.level for c in objects}:
        here = [c for c in objects if c.level == level and _on_floor(c)]
        tables = [c for c in here if is_table(c)]
        for seat in here:
            if not is_seat(seat) or is_table(seat) or not tables:
                continue
            gap, name = min((seat.footprint.distance(t.footprint), t.name) for t in tables)  # type: ignore[union-attr, arg-type]
            if gap <= SEAT_M:
                out[seat.name] = name
    return out


def _sides(polygon: shapely.Polygon) -> list[tuple[Point, Point]]:
    """The sides of `polygon`'s smallest rectangle, its corners counterclockwise."""
    import shapely

    corners = [(float(x), float(y)) for x, y in shapely.get_coordinates(shapely.geometry.polygon.orient(polygon.minimum_rotated_rectangle))]  # type: ignore[arg-type]
    return list(zip(corners, corners[1:], strict=False))


def _one_top(a: shapely.Polygon, b: shapely.Polygon) -> bool:
    """Whether two tables make one top: they overlap, or touch along a long side."""
    if a.distance(b) > JOIN_M:
        return False
    if a.intersection(b).area > 0.05 * min(a.area, b.area):
        return True
    long_side = min(max(math.dist(p, q) for p, q in _sides(f)) for f in (a, b))
    return a.exterior.intersection(b.buffer(JOIN_M, join_style="mitre")).length - 4.0 * JOIN_M >= TOP_SHARE * long_side


def groups(objects: Sequence[ClassifiedObject]) -> list[list[str]]:
    """The names of the objects that are one piece of furniture, two or more each."""
    import shapely

    root = {c.name: c.name for c in objects if _on_floor(c)}

    def find(name: str) -> str:
        while root[name] != name:
            root[name] = name = root[root[name]]
        return name

    for seat, table in seats_at(objects).items():
        root[find(seat)] = find(table)
    for level in sorted({c.level for c in objects}):
        here = [c for c in objects if c.level == level and _on_floor(c)]
        if not here:
            continue
        tree = shapely.STRtree([c.footprint.buffer(JOIN_M) for c in here])  # type: ignore[union-attr]
        for i, j in tree.query([c.footprint for c in here], predicate="intersects").T.tolist():
            a, b = here[i], here[j]
            assert a.footprint is not None and b.footprint is not None
            if i == j:
                continue
            holds = is_table(b) or is_seat(b) or is_store(b) or "shelf" in _kinds(b)
            inside = holds and a.footprint.area < b.footprint.area and a.footprint.intersection(b.footprint).area >= INSIDE_SHARE * a.footprint.area
            on = a.z_rel > b.z_rel + STACK_M and a.footprint.intersection(b.footprint).area >= INSIDE_SHARE * a.footprint.area
            if inside or on or (i < j and ((is_table(a) and is_table(b) and _one_top(a.footprint, b.footprint)) or (_kinds(a) & _kinds(b) & QUEUE_KINDS))):
                root[find(a.name)] = find(b.name)
    found: dict[str, list[str]] = {}
    for name in root:
        found.setdefault(find(name), []).append(name)
    return [members for members in found.values() if len(members) > 1]


def _use_floor(seat: ClassifiedObject, table: ClassifiedObject) -> tuple[shapely.Polygon, Point]:
    """The floor the user of `seat` needs at `table`, and where they come to it."""
    import shapely

    assert seat.footprint is not None and table.footprint is not None
    centre = seat.footprint.centroid
    # the table's side the seat stands at: the one it lies furthest out of
    best: tuple[float, Point, Point, Point] | None = None
    for p, q in _sides(table.footprint):
        length = math.dist(p, q)
        along, out = ((q[0] - p[0]) / length, (q[1] - p[1]) / length), ((q[1] - p[1]) / length, -(q[0] - p[0]) / length)
        off = (centre.x - p[0]) * out[0] + (centre.y - p[1]) * out[1]
        if best is None or off > best[0]:
            at = min(max((centre.x - p[0]) * along[0] + (centre.y - p[1]) * along[1], 0.0), length)
            best = (off, (p[0] + at * along[0], p[1] + at * along[1]), along, out)
    assert best is not None
    _, foot, along, out = best
    half = (DESK_WIDTH_M if is_desk(table) else SEAT_WIDTH_M) / 2.0
    end = (foot[0] + SEAT_DEPTH_M * out[0], foot[1] + SEAT_DEPTH_M * out[1])
    corners = [(x + s * half * along[0], y + s * half * along[1]) for (x, y), s in ((foot, -1), (foot, 1), (end, 1), (end, -1))]
    return shapely.Polygon(corners), end


def _store_floor(c: ClassifiedObject) -> tuple[shapely.Polygon, Point]:
    """The floor before cabinet `c`, and where its user stands."""
    import shapely
    import shapely.affinity

    assert c.local_footprint is not None
    turned = shapely.affinity.rotate(c.local_footprint, -c.front_angle, origin=(0, 0), use_radians=True)
    _, y0, x1, y1 = turned.bounds
    floor = shapely.affinity.rotate(shapely.box(x1, y0, x1 + STORE_DEPTH_M, y1), c.front_angle, origin=(0, 0), use_radians=True)
    end = placed_point((x1 + STORE_DEPTH_M, (y0 + y1) / 2.0), 0.0, 0.0, c.front_angle)
    return place._placed(floor, c.x, c.y, c.yaw), placed_point(end, c.x, c.y, c.yaw)


def _point(at: Point) -> shapely.Point:
    import shapely

    return shapely.Point(at)


def _xy(point: BaseGeometry) -> Point:
    return (float(point.centroid.x), float(point.centroid.y))


def placed_point(at: Point, x: float, y: float, yaw: float) -> Point:
    """Point `at` of an object's frame where the object stands at (`x`, `y`, `yaw`)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * at[0] - s * at[1], y + s * at[0] + c * at[1])


def _local(geometry: BaseGeometry, c: ClassifiedObject) -> BaseGeometry:
    """`geometry` in the frame of `c`."""
    import shapely.affinity

    return shapely.affinity.rotate(shapely.affinity.translate(geometry, -c.x, -c.y), -c.yaw, origin=(0, 0), use_radians=True)


def _plugged(c: ClassifiedObject) -> bool:
    from . import prefill

    return bool(set(prefill.name_words(c.model)) & PLUGGED_WORDS)


def grouped(objects: Sequence[ClassifiedObject]) -> list[ClassifiedObject]:
    """`objects` with each group's largest member standing for it, the others carried along (`rigid_children`), and with
    the floor each one's users need (`use_local`, `use_at`)."""
    import shapely

    from .movable import MovableCategory

    out = {c.name: c for c in objects}
    at = seats_at(objects)
    for c in objects:
        if c.is_movable and not c.powered and any(k in out and _plugged(out[k]) for k in c.rigid_children):
            out[c.name] = attrs.evolve(c, powered=True)
    for names in groups(objects):
        members = [out[n] for n in names]
        stays = next((c for c in members if not c.is_movable), None)
        if stays is not None:
            for c in members:
                if c.is_movable:
                    out[c.name] = attrs.evolve(c, category=MovableCategory.FIXED_ARCHITECTURE, why=f"stands_with:{stays.name}")
            continue
        leader = max(members, key=lambda c: (c.footprint.area, is_table(c), c.name))  # type: ignore[union-attr]
        hull = shapely.convex_hull(shapely.union_all([c.footprint for c in members]))
        used = [_use_floor(c, out[at[c.name]]) for c in members if c.name in at]
        more: dict[str, object] = {}
        if used:
            more = {"use_local": _local(shapely.union_all([f for f, _ in used]), leader), "use_at": _xy(_local(shapely.Point(used[0][1]), leader))}
            # people sit on one side: that is its front
            turns = [math.atan2(y - leader.y, x - leader.x) - leader.yaw for _, (x, y) in used]
            mean = math.atan2(sum(map(math.sin, turns)), sum(map(math.cos, turns)))
            if all(abs(math.remainder(t - mean, math.tau)) < math.pi / 3.0 for t in turns):
                more["front_angle"] = math.remainder(round(mean / (math.pi / 2.0)) * (math.pi / 2.0), math.tau)
        carried = tuple(n for c in members for n in (c.name, *c.rigid_children) if n != leader.name)
        out[leader.name] = attrs.evolve(leader, single=leader, footprint=hull, local_footprint=_local(hull, leader), rigid_children=carried, powered=any(c.powered for c in members), **more)
        for c in members:
            if c.name != leader.name:
                out[c.name] = attrs.evolve(c, category=MovableCategory.FIXED_ARCHITECTURE, support_parent=leader.name, why=f"part_of:{leader.name}", single=c)
    for c in list(out.values()):
        if c.is_movable and c.use_local is None and is_store(c):
            floor, end = _store_floor(c)
            out[c.name] = attrs.evolve(c, use_local=_local(floor, c), use_at=_xy(_local(shapely.Point(end), c)))
    return list(out.values())


# --- usable seats -------------------------------------------------------------------------------------------------------


@attrs.frozen
class Seat:
    """A seat at a table: its room, and who reaches it from an exit."""

    name: str
    room: str
    walker: bool
    wheelchair: bool


@attrs.frozen
class SeatPlace:
    """Where the user of a seat at a table comes to it: `x`, `y` in the seat's own frame."""

    name: str
    room: str
    x: float
    y: float


def seat_places(objects: Sequence[ClassifiedObject]) -> list[SeatPlace]:
    """The seats at the tables of a site as it is (`movable.classify_site`)."""
    bare = {c.name: c if c.single is None else c.single for c in objects}
    out = []
    for seat, table in sorted(seats_at(list(bare.values())).items()):
        c = bare[seat]
        x, y = _xy(_local(_point(_use_floor(c, bare[table])[1]), c))
        out.append(SeatPlace(seat, c.home_zone or "", x, y))
    return out


def usable_seats(site: Site, level_id: str, seats: Sequence[SeatPlace]) -> dict[str, Seat]:
    """Who reaches each of `seats` from the exits of a level (from its doors where it has none), with the seats and
    everything else where `site` has them now."""
    from .edit import world_object
    from .read import read_graph

    level = site.world.levels[level_id]
    outside = set(read_graph(site.graph).exterior_doors())
    doors = [d for d in level.doors if d.name in outside] or level.doors
    exits = [((d.start.x + d.end.x) / 2.0, (d.start.y + d.end.y) / 2.0) for d in doors]
    floor, bare = _Floor(site, level_id), _Floor(site, level_id, without=frozenset(s.name for s in seats))
    walk, wheel = floor.reached(exits, ROUTE_M / 2.0), floor.reached(exits, WHEELCHAIR_M / 2.0)
    turn = bare.clear >= TURN_M / 2.0
    out = {}
    for seat in seats:
        found = world_object(site.world, seat.name)
        if found is None:
            continue
        pose = found[0].objects[found[1]].pose
        end = placed_point((seat.x, seat.y), pose.position.x, pose.position.y, pose.orientation.to_yaw())
        out[seat.name] = Seat(seat.name, seat.room, floor.near(walk, end, ROUTE_M / 2.0 + REACH_M), floor.near(wheel, end, WHEELCHAIR_M / 2.0 + REACH_M) and floor.near(turn, end, TURN_REACH_M))
    return out


def lost_seats(before: Mapping[str, Seat], after: Mapping[str, Seat]) -> list[str]:
    """What a layout takes from the seats of the site as it is (`before`): the seats nobody reaches any more, and the
    rooms where a wheelchair user reaches fewer."""
    problems = [f"{name} in {seat.room}: no way {ROUTE_M:g} m wide to it" for name, seat in sorted(before.items()) if seat.walker and not (name in after and after[name].walker)]
    had, has = (Counter(s.room for s in seats.values() if s.wheelchair) for seats in (before, after))
    return problems + [f"{room}: a wheelchair user reaches {has[room]} seats, {n} before" for room, n in sorted(had.items()) if has[room] < n]


class _Floor:
    """A level's floor with everything on it, as NAV@r reads it: how far each cell is from what stands there."""

    def __init__(self, site: Site, level_id: str, without: frozenset[str] = frozenset()) -> None:
        from arena_simulation_setup.metrics.nav_at_r import RESOLUTION, clearance_of, occupancy
        from arena_simulation_setup.tree.World import WorldView, world_assets

        level = site.world.levels[level_id]
        with world_assets(WorldView(site.root), site.world):
            found = occupancy(attrs.evolve(level, objects=[o for o in level.objects if o.name not in without]))
        self.cell, self.origin, self.rows = RESOLUTION, found.origin, found.grid.shape[0]
        self.clear: np.ndarray = clearance_of(found.grid, RESOLUTION)

    def _disc(self, at: Point, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """The cells whose centres lie within `radius` of `at` (row 0 is the raster's top)."""
        import numpy as np

        k = math.ceil(radius / self.cell)
        i0, j0 = self.rows - 1 - math.floor((at[1] - self.origin[1]) / self.cell), math.floor((at[0] - self.origin[0]) / self.cell)
        di, dj = np.mgrid[-k : k + 1, -k : k + 1]
        inside = np.hypot(di, dj) * self.cell <= radius
        i, j = i0 + di[inside], j0 + dj[inside]
        ok = (i >= 0) & (i < self.clear.shape[0]) & (j >= 0) & (j < self.clear.shape[1])
        return i[ok], j[ok]

    def reached(self, exits: Sequence[Point], radius: float) -> np.ndarray:
        """The floor a body of `radius` reaches from the exits."""
        import numpy as np

        from arena_simulation_setup.metrics.nav_at_r import components

        free = self.clear >= radius
        labels = components(free, free)[0]
        mine = {int(v) for at in exits for v in np.unique(labels[self._disc(at, 1.0)])} - {0}
        return np.isin(labels, list(mine))

    def near(self, cells: np.ndarray, at: Point, radius: float) -> bool:
        return bool(cells[self._disc(at, radius)].any())


__all__ = ["Seat", "SeatPlace", "grouped", "groups", "lost_seats", "placed_point", "seat_places", "seats_at", "usable_seats"]
