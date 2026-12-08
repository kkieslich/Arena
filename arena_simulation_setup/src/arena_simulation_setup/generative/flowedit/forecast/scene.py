"""A site as the forecaster reads it: the base world's flow grid, the edited world's free space, the people and the demand.

It mirrors the [reader](../read.py) without writing a scenario or running PEDS:
- **people** come from the unedited base world, its graph and crowd settings, through populate's `crowd` and the reader's
  `_people` (start point, idle stops, speed), drawn at `crowd_seeds` and weighted 1 / their number: the expected crowd,
  not the crowd of any recorded run. The default seeds lie far from the split's seeds, so a forecast never sees the
  people of the runs it is scored on.
- **demand** comes from the edited graph through the reader's `plan_needs`: each need, the objects that serve it, its
  dwell, and each object's pose, capacity and formation. People use an object from its front: its annotated `face`, else
  behind its yaw, as the runtime queues it.
- **free space** is the edited world's occupancy grid as the reader samples it (walls, world objects, the graph's modelled
  objects stamped), at `NAV_SUB` cells per flow cell and side, a cell free when some point of it keeps `CLEAR_M` from
  everything. A locked door (`gated true`) is closed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .maps import FlowGrid
from .model import ConnectorLink, Demand, Need, Person, Scene

if TYPE_CHECKING:
    import numpy as np

    from ..edit import Site
    from ..read import Floor, Graph

#: crowd seeds of the expected crowd: 16 draws, none of them a split's seed
CROWD_SEEDS = tuple(range(1000, 1016))
#: nav cells per flow cell and side (0.25 m)
NAV_SUB = 2
#: clearance a walking person keeps (m): HumanSim's navmesh inflation radius
CLEAR_M = 0.38
#: samples per nav cell side when testing its clearance
_PROBES = 5
#: half-width of a locked door's closed band (m)
_DOOR_BAND_M = 0.3
#: where people stand to use an object without a formation, and their queue spacing (m): the fountain's line
FRONT_M = 0.8
STEP_M = 1.0


def base_people(base: Site, settings: Mapping[str, Any], crowd_seeds: Sequence[int] = CROWD_SEEDS) -> list[Person]:
    """The people of the unedited `base` site at every crowd seed, as the reader draws them (`read._base`, `read._people`)."""
    from ...scenario import populate as P
    from .. import read as R

    graph = R.read_graph(base.graph)
    floor = R._floor(base.root, base.world, graph)
    robot = R._robot(floor, settings)
    homes = R._homes(floor, robot)
    people = []
    for seed in crowd_seeds:
        crowd = P.crowd(
            floor.zones,
            overrides=dict(graph.purposes),
            homes=homes,
            forbidden=P.robot_zones(robot or {}),
            seed=seed,
            world=base.base,
            count=settings["count"],
            scale=float(settings["scale"]),
            tag="flowedit",
        )
        humans, types = R._people(R.Base(base.base, floor, graph, homes, crowd), settings, {}, seed)
        for human in humans:
            steps = types[human["agent"]["agent_type"]]["sequences"]["idle"]["steps"].values()
            stops = tuple((float(s["target_pose"]["x"]), float(s["target_pose"]["y"])) for s in steps)
            pose = human["pose"]
            start = (float(pose[0]), float(pose[1])) if not isinstance(pose, str) else (stops[0] if stops else None)
            if start is None:
                continue
            people.append(Person(start=start, stops=stops, speed=float(human["agent"]["desired_velocity"]), weight=1.0 / len(crowd_seeds)))
    return people


def _free(grid: FlowGrid, floor: Floor) -> np.ndarray:
    """Nav cells of `grid` (NAV_SUB per cell and side, row 0 at y0) where some probe point keeps CLEAR_M from walls and objects."""
    import numpy as np

    res = grid.cell / NAV_SUB
    xs, ys = grid.centres(NAV_SUB)
    occ = floor.grid
    if occ is None:
        return grid.in_rooms(xs, ys)
    dist = occ.dist
    rows, cols = dist.shape
    best = np.zeros(xs.shape)
    offsets = (np.arange(_PROBES) - (_PROBES - 1) / 2) * (res / _PROBES)
    for dx in offsets:
        for dy in offsets:
            lx, ly = xs + dx - floor.origin[0], ys + dy - floor.origin[1]
            r = rows - 1 - np.floor((ly - occ.oy) / occ.res).astype(np.int64)
            c = np.floor((lx - occ.ox) / occ.res).astype(np.int64)
            inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
            best = np.maximum(best, np.where(inside, dist[np.clip(r, 0, rows - 1), np.clip(c, 0, cols - 1)], 0.0))
    return best >= CLEAR_M


def _has_connectors(site: Site) -> bool:
    return any(ref.startswith(("stair:", "elevator:")) for ref in site.graph.entities)


def _close_locked(free: np.ndarray, grid: FlowGrid, site: Site, floor: Floor, notes: list[str]) -> np.ndarray:
    """`free` with every locked door and gated vertical connector closed across its span or footprint."""
    import shapely

    from .. import read as R

    locked_doors = {str(f.subject).partition(":")[2] for f in site.graph.facts if f.verb == "gated" and f.object is True and str(f.subject).startswith("door:")}
    gated_connectors = {str(f.subject) for f in site.graph.facts if f.verb == "gated" and f.object is True and str(f.subject).startswith(("stair:", "elevator:"))}
    if not locked_doors and not gated_connectors and not _has_connectors(site):
        return free
    xs, ys = grid.centres(NAV_SUB)
    level = floor.compacted if floor.compacted is not None else site.world.levels.get(floor.level_id)
    for door in level.doors if level is not None else []:
        if door.name in locked_doors:
            band = shapely.LineString([(door.start.x + floor.origin[0], door.start.y + floor.origin[1]), (door.end.x + floor.origin[0], door.end.y + floor.origin[1])]).buffer(_DOOR_BAND_M)
            free = free & ~shapely.contains_xy(band, xs, ys)
            notes.append(f"door:{door.name}: locked, closed to everyone")
    if _has_connectors(site):
        partners: dict[str, set[str]] = {}
        for f in site.graph.facts:
            if f.verb == "connects_floor":
                partners.setdefault(f.subject, set()).add(str(f.object))
                partners.setdefault(str(f.object), set()).add(f.subject)
        for z in R.connector_zones(site):
            name = str(z["name"])
            ref = f"elevator:{name}" if f"elevator:{name}" in site.graph.entities else f"stair:{name}"
            shut = ref in gated_connectors or bool(partners.get(ref, set()) & gated_connectors) or (not z.get("open", True) and z.get("kind") != "escalator")
            if not shut:
                continue
            pts = [(float(p["x"]), float(p["y"])) for p in z.get("footprint") or []]
            if len(pts) >= 3:
                shape = shapely.Polygon(pts).buffer(0.1)
            else:
                ex, ey = float(z["entry"]["x"]), float(z["entry"]["y"])
                shape = shapely.Point(ex, ey).buffer(_DOOR_BAND_M)
            free = free & ~shapely.contains_xy(shape, xs, ys)
            notes.append(f"{ref}: gated, closed to everyone")
    return free


def _connector_links(site: Site, grid: FlowGrid) -> tuple[ConnectorLink, ...]:
    """Open directed vertical-connector rides of `site` for shortest-path forecasting, empty when `site` has none."""
    if not _has_connectors(site):
        return ()
    import shapely

    from .. import read as R
    from ..links import floor_links
    from ..walkway import LINK_SPEED_MPS, LINK_STEP_M, STAIR_SPEED_MPS

    czones = R.connector_zones(site)
    if not czones:
        return ()
    stairs = [z for z in czones if z.get("kind") in ("stairs", "escalator")]
    others = [z for z in czones if z.get("kind") not in ("stairs", "escalator")]
    composed_stairs = floor_links(stairs, lambda p: bool(grid.in_rooms(p[0], p[1])) or (grid.rooms is not None and float(shapely.distance(grid.rooms, shapely.Point(p))) <= 1.5)) if stairs else []
    zones = [*others, *composed_stairs]
    by_name = {str(z["name"]): z for z in czones}
    by_name.update({str(z["name"]): z for z in zones})

    def point(p: Mapping[str, Any]) -> tuple[float, float]:
        return (float(p["x"]), float(p["y"]))

    def run_m(z: Mapping[str, Any]) -> float:
        return math.dist(point(z["entry"]), point(z["hold"])) if z.get("hold") else LINK_STEP_M / 2.0

    out: list[ConnectorLink] = []
    for z in zones:
        if not z.get("open", True):
            continue
        for dest in z.get("destinations") or []:
            far = by_name.get(str(dest))
            if far is None or not far.get("open", True):
                continue
            belt = abs(float(z.get("belt") or 0.0))
            base_speed = LINK_SPEED_MPS if z.get("kind") == "elevator" else STAIR_SPEED_MPS
            speed = belt if belt > 0.0 else base_speed
            seconds = (run_m(z) + run_m(far)) / speed + max(0.0, float(z.get("delay") or 0.0))
            out.append(
                ConnectorLink(
                    name=f"{z['name']}>{dest}",
                    entry=point(z["entry"]),
                    exit=point(far["entry"]),
                    cost_m=round(seconds * LINK_SPEED_MPS, 3),
                    seconds=round(seconds, 3),
                )
            )
    return tuple(out)


def _facing(site: Site, model: str, yaw: float) -> float:
    """The direction (rad) from an object to where people use it: its annotated front, else behind its yaw, as the runtime queues it."""
    from ..generate import front_angle, resolve_footprints

    if not model:
        return yaw + math.pi
    resolve_footprints(site, [model])
    return yaw + front_angle(site.root, model)


def demands(site: Site, graph: Graph, floor: Floor, settings: Mapping[str, Any], notes: list[str]) -> tuple[list[Demand], dict[str, Need]]:
    """The objects people seek per need on the people's floor, as the reader plans them (`read.plan_needs`), and each need's rates."""
    from .. import read as R
    from .. import settings as S

    floors: str | set[str] = R.reachable_floors(graph, floor.level_id) if floor.compacted is not None else floor.level_id
    plans = R.plan_needs(graph, settings, floors, notes)
    origins = R._origins(site.root, site.world)
    out, needs = [], {}
    for need, plan in plans.items():
        rates = S.need(settings, need)
        needs[need] = Need(initial=rates["initial"], decay=rates["decay_rate"], below=float(rates["below"]), amount=float(plan.amount))
        for name in plan.objects:
            t = graph.objects[name]
            ox, oy = origins.get(t.floor, (0.0, 0.0))
            params = (t.formation or {}).get("params") or {}
            front = float(params.get("front_offset", t.interaction_radius or FRONT_M))
            out.append(
                Demand(
                    name=name,
                    need=need,
                    at=(t.x + ox, t.y + oy),
                    facing=_facing(site, t.model, t.yaw),
                    dwell=float(plan.dwell["mean"]),
                    capacity=max(1, int(t.capacity or 1)),
                    front=front,
                    step=float(params.get("base_step", STEP_M)),
                )
            )
    return out, needs


def scene_of(site: Site, settings: Mapping[str, Any], duration: float, *, grid: FlowGrid, people: list[Person]) -> Scene:
    """The scene of `site` on its base world's `grid`, with the base world's `people` (`base_people`)."""
    from .. import read as R

    notes: list[str] = []
    graph = R.read_graph(site.graph)
    floor = R._floor(site.root, site.world, graph)
    free = _close_locked(_free(grid, floor), grid, site, floor, notes)
    links = _connector_links(site, grid)
    found, needs = demands(site, graph, floor, settings, notes)
    if settings.get("entrances", {}).get("rate"):
        notes.append("entrances: visitors through exterior doors are not forecast yet, only the placed people")
    return Scene(grid=grid, free=free, sub=NAV_SUB, people=people, demands=found, needs=needs, duration=float(duration), stand=float(settings["idle"]["stand"]["mean"]), name=site.name, notes=notes, links=links)


__all__ = ["CLEAR_M", "CROWD_SEEDS", "NAV_SUB", "base_people", "demands", "scene_of"]
