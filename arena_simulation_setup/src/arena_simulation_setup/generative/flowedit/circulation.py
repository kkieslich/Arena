"""The circulation routes of a building: the ways from every door, opening and entrance of a room to every other, which
nothing that can stand elsewhere may stand in (ISO 21542: circulation routes free of obstacles over their whole width;
ASR A1.8 and A2.3: traffic and escape routes kept clear).

They come from the building alone, its rooms (zones), walls, doors, stairs and lifts, not from where a crowd walks. A
room with two or more openings is passed through: between every two of them a route runs the shortest way that keeps
`WIDTH_M` off the walls where the room is wide enough, in the middle where it is not, and is `WIDTH_M` wide, two
wheelchairs passing. A room with one opening has none."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .walkway import ONE_WAY_M, TWO_WAY_M, _graph

if TYPE_CHECKING:
    import shapely
    from shapely.geometry.base import BaseGeometry

    from arena_simulation_setup.tree.World.model import Level

Point = tuple[float, float]

#: How wide a route is
WIDTH_M = TWO_WAY_M
#: The grid the routes run on, and how near the walls its cells lie
CELL_M, BODY_M = 0.2, 0.25
#: A door, an entrance or a stair opens into the rooms within this of it
REACH_M = 0.5


def openings(level: Level, room: shapely.Polygon, others: BaseGeometry, walls: BaseGeometry, entrances: Sequence[Point] = ()) -> list[Point]:
    """Where `room` opens: its doors, the stairs, lifts and `entrances` at it, and the middle of every stretch of its
    edge without a wall, at least `ONE_WAY_M` wide, to the `others` (the level's other rooms)."""
    import shapely

    doors = [shapely.LineString([(d.start.x, d.start.y), (d.end.x, d.end.y)]) for d in level.doors]
    climbs = [shapely.Point(x.position.x, x.position.y).buffer(max(x.size) / 2.0) for x in (*level.stairs, *level.elevators)]
    marks = [*doors, *climbs, *(shapely.Point(p) for p in entrances)]
    found = [x.centroid for x in marks if x.centroid.distance(room) <= REACH_M]
    edge = room.exterior.intersection(others.buffer(CELL_M)).difference(shapely.union_all([walls, *(d.buffer(REACH_M) for d in doors)]))
    parts = shapely.get_parts(shapely.line_merge(edge) if edge.geom_type == "MultiLineString" else edge)
    found += [p.interpolate(0.5, normalized=True) for p in parts if p.length >= ONE_WAY_M]
    return [(float(p.x), float(p.y)) for p in found]


def _ways(room: shapely.Polygon, ends: Sequence[Point], walls: BaseGeometry) -> list[shapely.LineString]:
    """The routes between every two of `ends` in `room` (see the module doc)."""
    import numpy as np
    import scipy.sparse
    import scipy.sparse.csgraph
    import shapely
    from scipy.spatial import KDTree

    x0, y0, x1, y1 = room.bounds
    xs, ys = np.meshgrid(np.arange(x0 + CELL_M / 2.0, x1, CELL_M), np.arange(y0 + CELL_M / 2.0, y1, CELL_M))
    points = shapely.points(xs, ys)
    off = np.asarray(shapely.distance(points, walls), dtype=float)
    shapely.prepare(room)
    floor = np.asarray(shapely.covers(room, points) & (off >= BODY_M), dtype=bool)
    if not floor.any():
        return []
    graph, _ = _graph(floor, CELL_M)
    # a step costs more the nearer it runs to a wall
    cost = WIDTH_M / np.minimum(off[floor], WIDTH_M)
    steps = graph.tocoo()
    graph = scipy.sparse.csr_matrix((steps.data * (cost[steps.row] + cost[steps.col]) / 2.0, (steps.row, steps.col)), shape=graph.shape)
    cells = np.column_stack([xs[floor], ys[floor]])
    nodes = np.atleast_1d(np.asarray(KDTree(cells).query(np.asarray(ends))[1], dtype=int))
    before = np.asarray(scipy.sparse.csgraph.dijkstra(graph, indices=nodes, return_predecessors=True)[1])
    out = []
    for a, b in itertools.combinations(range(len(ends)), 2):
        at, path = int(nodes[b]), [ends[b]]
        while at >= 0:
            path.append((float(cells[at][0]), float(cells[at][1])))
            at = int(before[a][at])
        if math.dist(path[-1], cells[nodes[a]]) < CELL_M / 2.0:
            out.append(shapely.LineString([*path, ends[a]]).simplify(CELL_M / 2.0))
    return out


def routes(level: Level, entrances: Sequence[Point] = ()) -> BaseGeometry:
    """The floor of `level`'s circulation routes; empty without any."""
    import shapely

    rooms = [z.shape().buffer(0) for z in level.zones if len(z.polygon) >= 3]
    lines = [shapely.LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in level.all_walls]
    # no wall at all: nothing to keep off
    walls = shapely.union_all(lines) if lines else shapely.union_all([r.exterior for r in rooms])
    shapely.prepare(walls)
    thick = walls.buffer(CELL_M)
    out = []
    for i, room in enumerate(rooms):
        others = shapely.union_all([r for k, r in enumerate(rooms) if k != i])
        parts = [room] if room.geom_type == "Polygon" else list(shapely.get_parts(room))
        for part in parts:
            ends = openings(level, part, others, thick, entrances)
            if len(ends) >= 2:
                floor = part.difference(walls)
                out += [way.buffer(WIDTH_M / 2.0).intersection(floor) for way in _ways(part, ends, walls)]
    return shapely.union_all(out) if out else shapely.Polygon()


__all__ = ["WIDTH_M", "openings", "routes"]
