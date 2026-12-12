"""A room's desks in new rows: the ways to lay the desk units of a room (`furnishing`: desks back to back with their
chairs) out again, all of them, so the room keeps its workplaces.

A row stands along one of the room's two directions, its units side by side as desks are today, and is one piece of
furniture (`as_row`): what the rules say of a gap between two objects they say of two rows, not of the desks of one.
Every free width is one the rules ask for: against a wall, `ONE_WAY_M` or `TWO_WAY_M` (`arrangements`); no two users'
floors overlap (ASR A1.2, 5.1.5). `relaid` keeps the arrangements that hold every rule. The crowd's places among the
desks, where its walkers come from and go to, make way for them (`give_way`). What else stands in the room is for the
search to find a place for (`optimize.Building`, with the desks `locked`)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import attrs

from . import furnishing, place
from . import generate as gen
from .walkway import ONE_WAY_M, TWO_WAY_M

if TYPE_CHECKING:
    import shapely
    from shapely.geometry.base import BaseGeometry

    from .edit import Site
    from .movable import ClassifiedObject, ObjectRelocation
    from .walkway import WalkerDemand

Point = tuple[float, float]

#: The free width between two rows, and at the ends of one
BETWEEN_M = (ONE_WAY_M + gen.WALL_SLACK_M, TWO_WAY_M + gen.WALL_SLACK_M)
BESIDE_M = (gen.WALL_GAP_M, *BETWEEN_M)
#: A row that meets something goes on this much past it at least
CELL_M = place.RESOLUTION_M
#: A place of the crowd that makes way looks for free floor on this grid
PLACE_STEP_M = 0.25


@attrs.frozen
class Slot:
    """Where a unit goes: its pose, and the row it is part of."""

    x: float
    y: float
    yaw: float
    row: int


@attrs.frozen
class _Unit:
    """A unit seen along its row: the turn of its frame that lays its desks' long sides along it, its length there, its
    depth, and the middle of both in its own frame, turned."""

    turn: float
    length: float
    depth: float
    middle: Point

    @classmethod
    def of(cls, unit: ClassifiedObject) -> _Unit:
        import shapely
        import shapely.affinity

        desk = (unit.single or unit).local_footprint
        assert desk is not None and unit.local_footprint is not None
        p, q = max(furnishing._sides(desk), key=lambda side: math.dist(*side))
        turn = -math.atan2(q[1] - p[1], q[0] - p[0])
        floor = unit.local_footprint if unit.use_local is None else shapely.union_all([unit.local_footprint, unit.use_local])
        x0, y0, x1, y1 = shapely.affinity.rotate(floor, turn, origin=(0, 0), use_radians=True).bounds
        # the rows line up by their furniture, whoever's floor reaches further
        _, f0, _, f1 = shapely.affinity.rotate(unit.local_footprint, turn, origin=(0, 0), use_radians=True).bounds
        middle = ((x0 + x1) / 2.0, (f0 + f1) / 2.0)
        return cls(turn, x1 - x0, 2.0 * max(y1 - middle[1], middle[1] - y0), middle)

    def at(self, u: float, v: float, angle: float) -> tuple[float, float, float]:
        """The pose with its middle at (u, v) of the frame turned by `angle`."""
        return (*furnishing.placed_point((u - self.middle[0], v - self.middle[1]), 0.0, 0.0, angle), math.remainder(angle + self.turn, math.tau))


def rooms(objects: Sequence[ClassifiedObject]) -> dict[str, list[int]]:
    """The rooms with two or more desk units that move, each with their indices."""
    found: dict[str, list[int]] = {}
    for i, c in enumerate(objects):
        if c.is_movable and furnishing.is_desk(c):
            found.setdefault(c.home_zone or "", []).append(i)
    return {room: members for room, members in found.items() if len(members) > 1}


def arrangements(room: shapely.Polygon, units: Sequence[ClassifiedObject], blocked: BaseGeometry) -> Iterator[tuple[Slot, ...]]:
    """The ways to lay `units` out in rows in `room` off the floor that is `blocked`, a slot per unit, no two alike."""
    import shapely
    import shapely.affinity

    shapes = [_Unit.of(c) for c in units]
    first = units[0].yaw - shapes[0].turn
    seen: set[tuple[tuple[float, float, float], ...]] = set()
    for angle in (first, first + math.pi / 2.0):
        # the room, the units and the free floor along the rows
        here = shapely.affinity.rotate(room, -angle, origin=(0, 0), use_radians=True)
        taken = shapely.affinity.rotate(blocked, -angle, origin=(0, 0), use_radians=True)
        shapely.prepare(here)
        shapely.prepare(taken)
        # the units as they stand along a row today, or the deep ones first
        today = sorted(range(len(units)), key=lambda i: math.cos(angle) * units[i].x + math.sin(angle) * units[i].y)
        orders = (today, sorted(today, key=lambda i: -round(shapes[i].depth, 1)))
        most = int((here.bounds[2] - here.bounds[0]) / min(u.length for u in shapes)) + 1
        for order, across, lengthways, beside, between, end in itertools.product(orders, (1, -1), (1, -1), BESIDE_M, BETWEEN_M, BESIDE_M):
            for block, aisle in ((most, 0.0), *itertools.product(range(1, most), BETWEEN_M)):
                slots = _fill(here, taken, [(i, shapes[i]) for i in order], angle, (across, lengthways), beside, between, end, block, aisle)
                if slots is None:
                    continue
                key = tuple((round(s.x, 2), round(s.y, 2), round(s.yaw, 2)) for s in slots)
                if key not in seen:
                    seen.add(key)
                    yield slots


def _fill(room: shapely.Polygon, taken: BaseGeometry, units: Sequence[tuple[int, _Unit]], angle: float, sides: tuple[int, int], beside: float, between: float, end: float, block: int, aisle: float) -> tuple[Slot, ...] | None:
    """Rows filled one after the other from the room's `sides`: `beside` a wall, `between` two rows, `end` at a row's
    start, an `aisle` after every `block` units. None where not all find a place."""
    import shapely

    x0, y0, x1, y1 = room.bounds
    out: dict[int, Slot] = {}
    left = list(units)
    row, line = 0, beside
    while left:
        depth = max(unit.depth for _, unit in left)
        if line + depth > y1 - y0:
            return None
        v = y0 + line + depth / 2.0 if sides[0] > 0 else y1 - line - depth / 2.0
        along, placed = end, 0
        while (k := next((k for k, (_, unit) in enumerate(left) if along + unit.length <= x1 - x0), None)) is not None:
            i, unit = left[k]
            u = x0 + along + unit.length / 2.0 if sides[1] > 0 else x1 - along - unit.length / 2.0
            floor = shapely.box(u - unit.length / 2.0, v - unit.depth / 2.0, u + unit.length / 2.0, v + unit.depth / 2.0)
            if room.covers(floor) and not place._overlaps(floor, taken):
                out[i] = Slot(*unit.at(u, v, angle), row)
                left.pop(k)
                placed += 1
                along += unit.length
                if placed % block == 0:
                    along += aisle
                    row += aisle > 0.0
            else:
                # what stands there ends the row; the next starts past it
                hit = floor.intersection(taken).union(floor.difference(room)).bounds
                along = max(along + CELL_M, hit[2] - x0 if sides[1] > 0 else x1 - hit[0])
                row += 1
        row += 1
        line += depth + between
    return tuple(out[i] for i in range(len(units)))


def as_row(members: Sequence[tuple[ClassifiedObject, float, float, float]]) -> tuple[ClassifiedObject, tuple[float, float, float]]:
    """The units of a row, each at its pose (x, y, yaw), as one object, and its pose."""
    import shapely
    import shapely.affinity

    leader, x, y, yaw = members[0]

    def own(g: BaseGeometry) -> BaseGeometry:
        return shapely.affinity.rotate(shapely.affinity.translate(g, -x, -y), -yaw, origin=(0, 0), use_radians=True)

    hull = shapely.convex_hull(shapely.union_all([place._placed(c.local_footprint, *pose) for c, *pose in members]))  # type: ignore[arg-type]
    used = [(c, pose) for c, *pose in members if c.use_local is not None]
    use_at = None
    if used:
        c, pose = used[0]
        assert c.use_at is not None
        use_at = furnishing._xy(own(shapely.Point(furnishing.placed_point(c.use_at, *pose))))
    use = own(shapely.union_all([place._placed(c.use_local, *pose) for c, pose in used])) if used else None  # type: ignore[arg-type]
    names = tuple(n for c, *_ in members for n in (c.name, *c.rigid_children) if n != leader.name)
    row = attrs.evolve(leader, footprint=hull, local_footprint=own(hull), use_local=use, use_at=use_at, rigid_children=names, powered=any(c.powered for c, *_ in members))
    return row, (x, y, yaw)


@attrs.frozen(eq=False)
class Relaid:
    """A site with the desks of a room in new rows: the site as it was (`before`) and as it is (`site`), the desks'
    `moves`, and the crowd's `places` that had to move, by the name of their region: as little as the desks let them."""

    before: Site
    site: Site
    moves: tuple[ObjectRelocation, ...]
    places: Mapping[str, shapely.Polygon]

    def crowd(self, walkers: WalkerDemand | None) -> WalkerDemand | None:
        """The crowd's demand with its places where they are here."""
        if walkers is None:
            return None
        return attrs.evolve(walkers, regions=tuple((name, _corners(self.places[name]) if name in self.places else polygon) for name, polygon in walkers.regions))

    def scenario(self, doc: Mapping[str, Any]) -> dict[str, Any]:
        """The crowd's scenario with its places where they are here."""
        regions = {name: {**r, "polygon": [{"x": x, "y": y} for x, y in _corners(self.places[name])]} if name in self.places else r for name, r in (doc.get("regions") or {}).items()}
        return {**doc, "regions": regions}

    def keep_out(self, polygons: Sequence[BaseGeometry], walkers: WalkerDemand | None) -> list[BaseGeometry]:
        """`polygons`, the floor no element may take, with the crowd's places where they are here."""
        import shapely

        moved = {name: shapely.Polygon(p) for name, p in (walkers.regions if walkers is not None else ()) if name in self.places}
        stays = [k for k in polygons if not any(k.equals_exact(p, 1e-6) for p in moved.values())]
        return [*stays, *self.places.values()]


def _corners(polygon: shapely.Polygon) -> tuple[Point, ...]:
    return tuple((float(x), float(y)) for x, y in polygon.exterior.coords[:-1])


def give_way(places: Mapping[str, shapely.Polygon], room: shapely.Polygon, taken: BaseGeometry) -> dict[str, shapely.Polygon] | None:
    """Where the crowd's `places` in `room` go that lie on the floor `taken`: each to the nearest free place. None where
    one finds none."""
    import numpy as np
    import shapely
    import shapely.affinity

    from .infra import ENTRANCE_WALL_M

    bad = taken.buffer(ENTRANCE_WALL_M)
    inner = room.buffer(-ENTRANCE_WALL_M)
    shapely.prepare(bad)
    shapely.prepare(inner)
    x0, y0, x1, y1 = room.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, PLACE_STEP_M), np.arange(y0, y1, PLACE_STEP_M))
    out = {}
    for name, place_ in places.items():
        if not room.contains(place_.centroid) or not place_.intersects(bad):
            continue
        c = place_.centroid
        near = np.argsort(np.hypot(xs - c.x, ys - c.y), axis=None, kind="stable")
        there = (shapely.affinity.translate(place_, float(xs.flat[k]) - c.x, float(ys.flat[k]) - c.y) for k in near)
        found = next((p for p in there if inner.covers(p) and not p.intersects(bad)), None)
        if found is None:
            return None
        out[name] = found
    return out


def relaid(site: Site, level_id: str, objects: Sequence[ClassifiedObject], *, facts: place.SiteFacts | None = None, keep_out: Sequence[BaseGeometry] = (), tries: int = 200, seed: int = 0, jobs: int = 1) -> Iterator[Relaid]:
    """The sites with the desks of one room in new rows that hold every rule with no other of the movable `objects` in
    place, of `tries` arrangements of each room drawn at random."""
    import numpy as np
    import shapely

    from . import clearance, walkway
    from . import movable as MV
    from .edit import EditType, apply_all
    from .processes import spread

    gone = sorted({n for c in objects if c.is_movable for n in (c.name, *c.rigid_children)})
    cleared = apply_all(site, [(EditType.REMOVE, f"obj:{n}", {}) for n in gone])
    ctx = place._context(cleared, level_id, place._layout_objects(cleared))
    walkers = facts.walkers if facts is not None else None
    for room, members in rooms(objects).items():
        units, shape = [objects[i] for i in members], ctx.shapes[room]
        elsewhere = [k for k in keep_out if not shape.contains(k.centroid)]
        blocked = shapely.union_all([ctx.walls, ctx.doors, ctx.obstacle_union, place.circulation_routes(cleared, level_id, facts), *elsewhere])
        places = {name: shapely.Polygon(p) for name, p in walkers.regions} if walkers is not None else {}

        def check(slots: Sequence[Slot], units: Sequence[ClassifiedObject] = units, shape: shapely.Polygon = shape, places: Mapping[str, shapely.Polygon] = places) -> dict[str, shapely.Polygon] | None:
            """The crowd's places that move for `slots`; None where those break a rule."""
            furniture = shapely.union_all([place._placed(c.local_footprint, s.x, s.y, s.yaw) for c, s in zip(units, slots, strict=True)])  # type: ignore[arg-type]
            found = give_way(places, shape, furniture)
            if found is None:
                return None
            new = Relaid(site, site, (), found)
            mine = attrs.evolve(facts, walkers=new.crowd(walkers)) if facts is not None else None
            env = MV._build_movable_level_env(cleared, level_id, facts=mine, band_m=MV.SHORELINE_BAND_M)
            pieces = []
            for row in sorted({s.row for s in slots}):
                whole, at = as_row([(c, s.x, s.y, s.yaw) for c, s in zip(units, slots, strict=True) if s.row == row])
                (spot,) = MV.candidate_relocations(cleared, whole, facts=mine, keep_out=new.keep_out(keep_out, walkers), poses=[at], level_env=env)
                if not spot.valid:
                    return None
                pieces.append(clearance.Piece(f"row_{row}", spot.footprint))
            if clearance.gaps(pieces, env.base_obs, mine.base_flow if mine is not None else None):
                return None
            if env.w_floor is not None and env.w_routes is not None and walkway.narrowings(env.w_floor, env.w_routes, [walkway.Occupied(p.name, p.geometry) for p in pieces], []):
                return None
            return found

        ways = list(arrangements(shape, units, blocked))
        drawn = [ways[int(k)] for k in np.random.default_rng(seed).permutation(len(ways))[:tries]]
        for slots, moved in zip(drawn, spread(check, drawn, jobs), strict=True):
            if moved is not None:
                yield _laid_out(site, level_id, units, slots, moved)


def _laid_out(site: Site, level_id: str, units: Sequence[ClassifiedObject], slots: Sequence[Slot], places: Mapping[str, shapely.Polygon]) -> Relaid:
    """`site` with its desk `units` at `slots`."""
    from . import movable as MV

    level = site.world.levels[level_id]
    moves = []
    for c, s in zip(units, slots, strict=True):
        assert c.footprint is not None and c.local_footprint is not None
        moves.append(
            MV.ObjectRelocation(
                name=c.name,
                model=c.model,
                category=c.category,
                level=c.level,
                zone=c.home_zone or "",
                from_x=c.x,
                from_y=c.y,
                from_yaw=c.yaw,
                to_x=s.x,
                to_y=s.y,
                to_yaw=s.yaw,
                z=level.floor_z_at(s.x, s.y) + c.z_rel,
                old_footprint=c.footprint,
                new_footprint=place._placed(c.local_footprint, s.x, s.y, s.yaw),
                shoreline_before_s_h=0.0,
                shoreline_after_s_h=0.0,
                child_relocations=MV._build_child_relocations(site, c, s.x, s.y, s.yaw),
                demand_class=c.demand_class,
            )
        )
    return Relaid(site, MV.apply_relocations(site, moves), tuple(moves), places)


__all__ = ["BESIDE_M", "BETWEEN_M", "Relaid", "Slot", "arrangements", "as_row", "give_way", "relaid", "rooms"]
