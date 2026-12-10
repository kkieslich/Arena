"""Whether HumanSim's crowd can reach what a world and scenario hand it: every model resolves, and every point people
are walked to (an interactable's use point and first queue slots, seat standing points, the scenario's sources and
sinks, the humans' starts, waypoints and go_to stops) lies where a walker stops within arrival distance of it, no wall
between a queue's slots, and no room people are sent to is partly shut off by objects or locked doors.

The points are the ones the runtime hands HumanSim: an object's pose turned to its annotated `face` (`queue_theta`),
HumanSim's own `LineFormation` for the queue slots, the seats and standing points of the runtime's sit slots. The floor
is the level's rooms, door spans and cabins, less the walls HumanSim gets (`Level.all_walls`: a door is open only where
they leave a gap for it), the doors locked to everyone and the bounding box of every object whose model resolves, kept
`WALKER_CLEARANCE` (HumanSim's inflation radius, its narrowest routes) from them, measured exactly where a raster cell
could err. A walker reaches the connected part of it that it starts in, and an interactable or a sink must lie by a part
some walker starts in: a free pocket behind a desk does not count.

Near walls and boxes a walker stops short of the floor's edge: HumanSim routes it `route_clearance` from them (its
radius plus `CLEARANCE_MARGIN`) where it can, and a walker that stops there (the front of a queue) is up to the
difference further from a point inside the inflation band. A walker whose radius the scenario does not fix gets one
drawn by HumanSim from its agent type; where it stops, the check takes it `RADIUS_SD` standard deviations above the
type's mean, so a point holds for the larger walkers too (an adult, drawn 0.25 +- 0.02 m, stops 0.55 m off). A point that
only HumanSim's narrowest routes reach, past walls or objects closer than a walker's route clearance (at its type's mean
radius), is a detour (`Finding.detour`): HumanSim takes any route that keeps the clearance first, outside the building
too where the runtime leaves its outside open (`Level.outside_walls`). A larger walker that has no route at its own
clearance takes the narrowest one, straight on, inside a building the runtime closes.
"""

from __future__ import annotations

import asyncio
import functools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import attrs
import numpy as np
import shapely
import shapely.affinity
from arena_humansim.core.agents import BUILTIN_AGENTS, AgentType
from arena_humansim.core.agents.loader import load_agent_type_from_file
from arena_humansim.core.agents.types import GoToStepDef, StepDef
from arena_humansim.core.formation import Formation
from arena_humansim.core.formation.anchor import PoseAnchor
from arena_humansim.params import GLOBAL_PLANNER_CLEARANCE_MARGIN, GLOBAL_PLANNER_COMFORT_RADIUS, GLOBAL_PLANNER_INFLATION_RADIUS
from arena_humansim.utils import DISTANCE_TOLERANCE
from arena_humansim.utils.types import Pose2D
from scipy import ndimage

from arena_simulation_setup.metrics.nav_at_r import CUT_OFF_AREA, RESOLUTION, clearance_of, components
from arena_simulation_setup.shared import Obstacle
from arena_simulation_setup.shared.semantics import authored_semantics
from arena_simulation_setup.shared.world import CABIN_DOOR_THRESHOLD, Door
from arena_simulation_setup.tree import Identifier, NetResolver
from arena_simulation_setup.tree.World import Level, World, WorldView, world_assets
from arena_simulation_setup.tree.World.Map import Map
from arena_simulation_setup.tree.World.model import elevator_doorway_pose
from arena_simulation_setup.tree.World.Scenario import RegionAssignment, Scenario
from arena_simulation_setup.utils.affordance import placed_slots, seat_approach, seat_reach, seat_slot
from arena_simulation_setup.utils.face import front_angle, queue_theta
from arena_simulation_setup.utils.geometry import Pose, Position

#: HumanSim's planner keeps walkers at least this far from walls and object boxes, on the narrowest routes it takes where
#: no wider one is left (its `global_planner.inflation_radius`): a passage narrower than twice this is shut [m]
WALKER_CLEARANCE = float(GLOBAL_PLANNER_INFLATION_RADIUS.default)  # pyright: ignore[reportArgumentType]
#: Where a route keeps it, HumanSim routes a walker its radius plus this from walls and boxes (`global_planner.clearance_margin`) [m]
CLEARANCE_MARGIN = float(GLOBAL_PLANNER_CLEARANCE_MARGIN.default)  # pyright: ignore[reportArgumentType]
#: HumanSim routes no walker further than this from walls and boxes: half its navmesh's reach, the larger of its
#: `global_planner.comfort_radius` and 1.05 times its inflation radius (`NavMeshPlanner.clearance_for`) [m]
ROUTE_CAP = max(float(GLOBAL_PLANNER_COMFORT_RADIUS.default), 1.05 * WALKER_CLEARANCE)  # pyright: ignore[reportArgumentType]
#: How many standard deviations above its agent type's mean the check takes the radius of a walker HumanSim draws one
#: for (no `radius` in the scenario): a larger walker stops and is routed further from walls and boxes
RADIUS_SD = 1.0


def _drawn(definition: AgentType, sd: float) -> float:
    """The radius of a walker of `definition` HumanSim draws one for, `sd` standard deviations above the mean, within its clip."""
    dist = definition.agent_radius
    radius = float(dist.mean) + sd * float(getattr(dist, "std", 0.0) or 0.0)
    high = getattr(dist, "clip_high", None)
    return min(radius, float(high)) if high is not None else radius


_ADULT = BUILTIN_AGENTS.get("adult")
#: The radius of a walker whose agent type does not load, and of the crowd a scenario without people gets, where it
#: stops: HumanSim's adult, drawn 0.25 +- 0.02 m, taken `RADIUS_SD` above its mean [m]
DEFAULT_RADIUS = _drawn(_ADULT, RADIUS_SD) if _ADULT is not None else 0.27
#: Raster cells whose clearance lies this close to a threshold get their clearance measured exactly: a wall drawn as a
#: line of cells, and the level's frame, put a cell's centre up to about a cell off the true distance [m]
EXACT_BAND = 2 * RESOLUTION
#: How much further than its route clearance allows a walker's own floor may lie from a point before it counts as a
#: detour: the raster's error and the extra reach into a corner [m]
DETOUR_SLACK = 2 * RESOLUTION
#: Queue slots behind a line's use point that must be reachable too
QUEUE_SLOTS = 3
#: How close a walker must come to a sink's point to be absorbed, without an `absorption_radius` (the adapter's default) [m]
ABSORPTION_RADIUS = 0.5

Stand = Callable[[float], float]


@attrs.frozen
class UsePoint:
    """A point HumanSim walks people to, in the frame of the object's level, and how close they must come."""

    object: str
    point: str
    x: float
    y: float
    reach: float
    #: the point before it in a queue, which no wall may stand between
    previous: tuple[float, float] | None = None
    #: the human or source whose walkers go there, None for anyone of the crowd
    walker: str | None = None


@attrs.frozen
class Finding:
    """Why an object or region fails: a model that does not resolve (`distance` NaN), or a point `distance` m from the
    floor a walker reaches, `reach` or more."""

    object: str
    point: str
    why: str
    level: str = ""
    x: float = math.nan
    y: float = math.nan
    distance: float = math.nan
    reach: float = math.nan
    #: a point walkers reach only by HumanSim's narrowest routes, or outside an open building: the generator refuses an
    #: edit that makes one, the runtime and the suite only report it
    detour: bool = False

    def __str__(self) -> str:
        if math.isnan(self.distance):
            return f"{self.object}: {self.point} {self.why}"
        if self.point == "floor":
            return f"zone {self.object} {self.why} ({self.x:.2f}, {self.y:.2f}) on level {self.level}"
        if self.detour:
            return f"{self.object}: {self.point} at ({self.x:.2f}, {self.y:.2f}) on level {self.level} {self.why}"
        if math.isinf(self.distance):
            far = "no floor a walker reaches"
        elif self.point == "start":
            far = f"{self.distance:.2f} m from the floor a walker reaches"
        else:
            far = f"a walker stops {self.distance:.2f} m from it"
        return f"{self.object}: {self.point} at ({self.x:.2f}, {self.y:.2f}) on level {self.level} {self.why}, {far} (needs < {self.reach:g} m)"


def describe(findings: Sequence[Finding], limit: int = 10) -> str:
    """The findings in one line: the model findings grouped by model and answer with their objects, then the point findings, each list cut at `limit`."""
    models: dict[str, list[str]] = {}
    for finding in findings:
        if finding.point == "model":
            models.setdefault(finding.why, []).append(finding.object)
    lines = [f"model {why}, HumanSim never gets its {len(names)} object(s) and walkers pass through them: {', '.join(names[:limit])}{', ...' if len(names) > limit else ''}" for why, names in models.items()]
    points = [str(finding) for finding in findings if finding.point != "model"]
    lines += points[:limit] + ([f"... {len(points) - limit} more"] if len(points) > limit else [])
    return "; ".join(lines)


def blocking(findings: Sequence[Finding]) -> list[Finding]:
    """The findings that stop an episode at the runtime's check: all but the detours."""
    return [finding for finding in findings if not finding.detour]


def region_point(polygon: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """The point HumanSim gets as a region's pose: the mean of its vertices, or a point inside the polygon where that mean is not."""
    if not polygon:
        return 0.0, 0.0
    cx = sum(x for x, _ in polygon) / len(polygon)
    cy = sum(y for _, y in polygon) / len(polygon)
    if len(polygon) < 3:
        return cx, cy
    # the polygonal part only: a zero-width spike would otherwise count its line as inside
    area = shapely.make_valid(shapely.Polygon(polygon), method="structure", keep_collapsed=False)
    if area.is_empty or area.contains(shapely.Point(cx, cy)):
        return cx, cy
    inner = area.point_on_surface()
    return float(inner.x), float(inner.y)


def line_slots(x: float, y: float, theta: float, params: Mapping[str, float], count: int = QUEUE_SLOTS + 1) -> list[tuple[float, float]]:
    """The first `count` slots of HumanSim's line formation anchored at `x`, `y`, `theta` with `params`, the use point first."""
    line = Formation.create("line", anchor=PoseAnchor(fixed=Pose2D(x=x, y=y, theta=theta)), agent_lookup=lambda _agent: None, **{str(k): float(v) for k, v in params.items()})
    for agent in range(count):
        line.on_join(agent)
    targets = line.tick(0.0)
    return [(targets[agent].x, targets[agent].y) for agent in range(count)]


@functools.cache
def _planner() -> object:
    from arena_humansim.global_planner.navmesh import NavMeshPlanner

    return NavMeshPlanner(inflation_radius=WALKER_CLEARANCE, clearance_margin=CLEARANCE_MARGIN)


def route_clearance(radius: float) -> float:
    """How far from walls and boxes HumanSim routes a walker of `radius` where a route keeps it: its radius plus the
    clearance margin, rounded up to its planner's step, at least `WALKER_CLEARANCE` and at most `ROUTE_CAP`
    (`NavMeshPlanner.clearance_for`)."""
    return min(float(_planner().clearance_for(radius)), ROUTE_CAP)  # pyright: ignore[reportAttributeAccessIssue]


def agent_radius(definition: AgentType | None, override: object = None, *, sd: float = RADIUS_SD) -> float:
    """A walker's radius as the check takes it: the scenario's `radius`, which HumanSim gets fixed, else its agent type's
    mean `sd` standard deviations up (HumanSim draws one per walker: `RADIUS_SD` where it stops, 0 for its route), else
    HumanSim's adult so."""
    if isinstance(override, int | float) and not isinstance(override, bool) and override > 0:
        return float(override)
    definition = definition if definition is not None else _ADULT
    if definition is None:
        return 0.25 + 0.02 * sd
    return _drawn(definition, sd)


def _target_reach(humansim: Mapping[str, object]) -> float:
    """How close a walker comes to an object it walks to without a line or a seat: its `interaction_radius`, else its formation's base plus HumanSim's tolerance."""
    radius = humansim.get("interaction_radius")
    if isinstance(radius, int | float) and radius > 0:
        return float(radius)
    params = (humansim.get("formation") or {}).get("params") or {}  # pyright: ignore[reportAttributeAccessIssue]
    base = float(params.get("base_radius", params.get("base_step", 0.0)))
    return base + DISTANCE_TOLERANCE if base > 0.0 else DISTANCE_TOLERANCE


def object_points(obstacle: Obstacle, annotation: Mapping[str, object] | None, stand: Stand | None = None) -> list[UsePoint]:
    """The points HumanSim walks people to at an interactable (an object with a `humansim:` block), in the obstacle's
    frame: a line formation's use point and first `QUEUE_SLOTS` slots, each after the point before it (the object's box
    centre before the use point), else every seat's standing point (with `stand`, the
    runtime's distance ahead of a seat's front edge), else the object itself within its interaction radius."""
    humansim = obstacle.humansim
    if not humansim:
        return []
    x, y, yaw = obstacle.pose.position.x, obstacle.pose.position.y, obstacle.pose.orientation.to_yaw()
    annotation = annotation or {}
    theta = queue_theta(yaw, front_angle(annotation.get("face")))  # pyright: ignore[reportArgumentType]
    formation = humansim.get("formation") or {}
    if formation.get("type") == "line":
        slots = line_slots(x, y, theta, formation.get("params") or {})
        box = object_box(obstacle, annotation)
        chain = [(x, y) if box is None else (box.centroid.x, box.centroid.y), *slots]
        return [UsePoint(obstacle.name, "use point" if k == 0 else f"queue slot {k}", sx, sy, DISTANCE_TOLERANCE, chain[k]) for k, (sx, sy) in enumerate(slots)]
    seats = _seat_points(obstacle, annotation, stand) if stand is not None else []
    return seats or [UsePoint(obstacle.name, "target", x, y, _target_reach(humansim))]


def _seat_points(obstacle: Obstacle, annotation: Mapping[str, object], stand: Stand) -> list[UsePoint]:
    """The standing point before every seat as the runtime hands them HumanSim (scenario `seats`, else the sit slots at their centres in each allowed yaw)."""
    try:
        slots = placed_slots({"sit": list((annotation.get("affordances") or {}).get("sit") or [])})  # pyright: ignore[reportAttributeAccessIssue]
    except (TypeError, ValueError):
        slots = []
    box = annotation.get("bounding_box")
    bounding_box = box if isinstance(box, Sequence) else None
    if "seats" in obstacle.humansim:
        seats = [(i, Pose.parse(seat)) for i, seat in enumerate(obstacle.humansim["seats"])]
        edges = [None if (slot := seat_slot(seat, slots)) is None else seat_reach(seat, slot) for _, seat in seats]
    else:
        seats = [(i, Pose(Position(*slot.center), orientation)) for i, slot in enumerate(slots) for orientation in slot.facing.orientations]
        edges = [seat_reach(seat, slots[i]) for i, seat in seats]
    points = []
    for (i, seat), edge in zip(seats, edges, strict=True):
        placed = obstacle.pose * seat
        ahead = seat_approach(seat, edge, bounding_box, stand)
        yaw = placed.orientation.to_yaw()
        points.append(UsePoint(obstacle.name, f"seat {i} standing point", placed.position.x + ahead * math.cos(yaw), placed.position.y + ahead * math.sin(yaw), DISTANCE_TOLERANCE))
    return points


def region_points(name: str, region: RegionAssignment) -> list[UsePoint]:
    """The point of a sink a walker must reach (within its absorption radius), or a source's point, which must lie on or by the floor it spawns on."""
    polygon = [(p.x, p.y) for p in region.polygon]
    x, y = region_point(polygon)
    reach = float(region.config.get("absorption_radius", ABSORPTION_RADIUS)) if region.type == "sink" else DISTANCE_TOLERANCE
    return [UsePoint(name, region.type or "region", x, y, reach, walker=name if region.type == "source" else None)]


@attrs.define(eq=False)
class Floor:
    """The floor of one level a walker reaches: the occupancy raster (255 free), the label of every walkable cell, the
    boxes of the objects and the raster's frame."""

    grid: np.ndarray
    labels: np.ndarray
    boxes: tuple[tuple[str, shapely.Polygon], ...]
    origin: tuple[float, float]
    resolution: float
    #: each cell's distance to the nearest wall, box or edge of the floor, exact near the floor's clearance [m]
    clearance: np.ndarray | None = None
    _to: dict[frozenset[int], np.ndarray] = attrs.field(factory=dict)

    def cell(self, x: float, y: float) -> tuple[int, int] | None:
        rows, cols = self.grid.shape
        col = math.floor((x - self.origin[0]) / self.resolution)
        row = rows - 1 - math.floor((y - self.origin[1]) / self.resolution)
        return (row, col) if 0 <= row < rows and 0 <= col < cols else None

    def parts_at(self, x: float, y: float) -> frozenset[int]:
        """The walkable part a walker standing at a point is in: the part of the nearest walkable cell within arrival distance."""
        cell = self.cell(x, y)
        if cell is None:
            return frozenset()
        reach = math.ceil(DISTANCE_TOLERANCE / self.resolution)
        r0, c0 = max(cell[0] - reach, 0), max(cell[1] - reach, 0)
        window = self.labels[r0 : cell[0] + reach + 1, c0 : cell[1] + reach + 1]
        found = np.argwhere(window > 0)
        if not len(found):
            return frozenset()
        gaps = np.hypot(found[:, 0] + r0 - cell[0], found[:, 1] + c0 - cell[1])
        k = int(gaps.argmin())
        return frozenset({int(window[found[k, 0], found[k, 1]])}) if gaps[k] * self.resolution < DISTANCE_TOLERANCE else frozenset()

    def parts_in(self, polygon: shapely.Polygon) -> frozenset[int]:
        window = self._cells(polygon)
        if window is None:
            return frozenset()
        return frozenset(int(label) for label in np.unique(self.labels[window[0], window[1]][window[4]]) if label)

    def area(self, parts: frozenset[int]) -> float:
        return float(np.count_nonzero(np.isin(self.labels, list(parts)))) * self.resolution**2 if parts else 0.0

    def largest(self) -> frozenset[int]:
        counts = np.bincount(self.labels.ravel())
        return frozenset({int(np.argmax(counts[1:])) + 1}) if len(counts) > 1 else frozenset()

    def distance(self, x: float, y: float, parts: frozenset[int]) -> float:
        """How far a point lies from the walkable `parts`, inf off the raster or without parts."""
        cell = self.cell(x, y)
        if cell is None or not parts:
            return math.inf
        if parts not in self._to:
            to = cast("np.ndarray", ndimage.distance_transform_edt(~np.isin(self.labels, list(parts)))) * self.resolution
            self._to[parts] = to
        return float(self._to[parts][cell])

    def stop(self, x: float, y: float, parts: frozenset[int], route: float) -> float:
        """How far from a point a walker routed `route` from walls and boxes stops: its distance from the walkable
        `parts`, plus how much further out than the floor's edge the walker's route keeps it where the point lies closer
        to a wall or box than `route` (at most `route - WALKER_CLEARANCE`)."""
        distance = self.distance(x, y, parts)
        cell = self.cell(x, y)
        if math.isinf(distance) or cell is None:
            return distance
        near = float(self.clearance[cell]) if self.clearance is not None else 0.0
        return distance + min(max(route - WALKER_CLEARANCE, 0.0), max(route - near, 0.0))

    def why(self, x: float, y: float, own: str) -> str:
        """Why a point lies off the floor a walker reaches."""
        inside = [name for name, box in self.boxes if box.contains(shapely.Point(x, y))]
        if inside:
            others = [name for name in inside if name != own]
            return f"lies inside the box of {', '.join(others)}" if others else "lies inside its own box"
        cell = self.cell(x, y)
        if cell is None or self.grid[cell] != 255:
            return "lies off the floor or on a wall"
        if self.labels[cell]:
            return "lies on floor its walkers cannot reach"
        return "lies too close to walls or objects"

    def _cells(self, polygon: shapely.Polygon) -> tuple[slice, slice, np.ndarray, np.ndarray, np.ndarray] | None:
        """The raster window over a polygon, its cell centres and which of them the polygon holds."""
        x0, y0, x1, y1 = polygon.bounds
        rows, cols = self.grid.shape
        c0, c1 = max(math.floor((x0 - self.origin[0]) / self.resolution), 0), min(math.floor((x1 - self.origin[0]) / self.resolution) + 1, cols)
        r0, r1 = max(rows - 1 - math.floor((y1 - self.origin[1]) / self.resolution), 0), min(rows - math.floor((y0 - self.origin[1]) / self.resolution), rows)
        if c1 <= c0 or r1 <= r0:
            return None
        gx, gy = np.meshgrid(self.origin[0] + (np.arange(c0, c1) + 0.5) * self.resolution, self.origin[1] + (rows - 1 - np.arange(r0, r1) + 0.5) * self.resolution)
        return slice(r0, r1), slice(c0, c1), gx, gy, shapely.contains_xy(polygon, gx, gy)

    def cut_off(self, polygon: shapely.Polygon, parts: frozenset[int], joined: np.ndarray) -> tuple[float, float, float] | None:
        """The walkable floor of a polygon outside `parts` but among the `joined` cells, its area and one of its points, None below `CUT_OFF_AREA`."""
        window = self._cells(polygon)
        if window is None:
            return None
        rows, cols, gx, gy, inside = window
        labels = self.labels[rows, cols]
        stranded = inside & (labels > 0) & ~np.isin(labels, list(parts)) & joined[rows, cols]
        area = float(np.count_nonzero(stranded)) * self.resolution**2
        if area < CUT_OFF_AREA:
            return None
        k = np.argwhere(stranded)[0]
        return area, float(gx[k[0], k[1]]), float(gy[k[0], k[1]])


def object_box(obstacle: Obstacle, annotation: Mapping[str, object] | None) -> shapely.Polygon | None:
    """The object's bounding box on the floor as HumanSim walls it in (x and y bounds turned by its yaw), None without one."""
    box = (annotation or {}).get("bounding_box")
    if not isinstance(box, Sequence) or len(box) < 2:
        return None
    (x_min, x_max), (y_min, y_max) = box[0], box[1]  # pyright: ignore[reportGeneralTypeIssues]
    polygon = shapely.affinity.rotate(shapely.box(x_min, y_min, x_max, y_max), obstacle.pose.orientation.to_yaw(), origin=(0, 0), use_radians=True)
    return shapely.affinity.translate(polygon, xoff=obstacle.pose.position.x, yoff=obstacle.pose.position.y)


_STATIC_RASTER_CACHE: dict[bytes, tuple[np.ndarray, tuple[float, float], Any]] = {}
_BARE_FLOOR_CACHE: dict[tuple[bytes, float, bool], tuple[np.ndarray, np.ndarray, tuple[float, float], float, np.ndarray]] = {}
_STATIC_EXACT_CACHE: dict[tuple[bytes, float], tuple[shapely.STRtree | None, shapely.Geometry]] = {}


def _static_shapes_key(shapes: Mapping[str, Any], resolution: float) -> bytes:
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    h.update(f"{resolution}:{shapes.get('padding', 5)}:".encode())
    for key in ("rooms", "doors", "cabins", "walls"):
        geom = shapes.get(key)
        if geom is not None:
            h.update(shapely.to_wkb(geom))
    return h.digest()


def _static_raster(shapes: Mapping[str, Any], resolution: float, s_key: bytes) -> tuple[np.ndarray, tuple[float, float], Any]:
    hit = _STATIC_RASTER_CACHE.get(s_key)
    if hit is not None:
        return hit
    if len(_STATIC_RASTER_CACHE) >= 64:
        _STATIC_RASTER_CACHE.clear()
    padding = int(shapes.get("padding", 5))
    cabins = shapes.get("cabins")
    grid, origin = Map.rasterize(shapes["rooms"], shapes["doors"], shapes["walls"], resolution=resolution, padding=padding, static_objects=(), asset_color=None, asset_name_color=None, cabins=cabins)
    frame = Map.pixel_frame(shapes["rooms"], shapes["doors"], shapes["walls"], resolution=resolution, padding=padding, cabins=cabins)
    _STATIC_RASTER_CACHE[s_key] = (grid, origin, frame)
    return grid, origin, frame


def _static_exact_geom(shapes: Mapping[str, Any], clearance: float, s_key: bytes) -> tuple[shapely.STRtree | None, shapely.Geometry]:
    ekey = (s_key, clearance)
    hit = _STATIC_EXACT_CACHE.get(ekey)
    if hit is not None:
        return hit
    if len(_STATIC_EXACT_CACHE) >= 64:
        _STATIC_EXACT_CACHE.clear()
    free = shapely.union_all([shapely.force_2d(shapes[key]) for key in ("rooms", "doors", "cabins") if key in shapes])
    walls = shapes["walls"]
    if shapely.get_num_geometries(shapes["doors"]) > 0:
        walls = shapely.difference(walls, shapes["doors"])
    wall_parts = list(shapely.get_parts(walls))
    static_edges = [*wall_parts, *shapely.get_parts(shapely.boundary(free))]
    tree = shapely.STRtree(static_edges) if static_edges else None
    room = shapely.buffer(free, -clearance)
    if wall_parts:
        room = shapely.difference(room, shapely.buffer(shapely.union_all(wall_parts), clearance))
    _STATIC_EXACT_CACHE[ekey] = (tree, room)
    return tree, room


def level_floor(level: Level, boxes: Iterable[tuple[str, shapely.Polygon]], *, resolution: float = RESOLUTION, clearance: float = WALKER_CLEARANCE, open_doors: bool = False, exact: bool = True) -> Floor:
    """The floor of `level` among `boxes` (name, level-frame polygon): its rooms, door spans and cabins, the walls HumanSim
    gets (`all_walls`) and the boxes occupied, walkable `clearance` from them, in connected parts. A door is floor only
    where `all_walls` leaves it open, or everywhere with `open_doors` (the doors drawn over the walls). `exact` decides
    the cells near `clearance` by the shapes themselves (`_exact`); without it the raster's clearance counts, less half a
    cell, which lets a passage up to a cell narrower than twice `clearance` through."""
    boxes = tuple(boxes)
    shapes = level.grid_shapes(asset_color="black", asset_name_color=None, static_objects=boxes, open_doors=open_doors)
    s_key = _static_shapes_key(shapes, resolution)
    if not boxes:
        b_key = (s_key, clearance, exact)
        cached = _BARE_FLOOR_CACHE.get(b_key)
        if cached is not None:
            return Floor(cached[0], cached[1], (), cached[2], cached[3], cached[4].copy())
        base_grid, origin, _ = _static_raster(shapes, resolution, s_key)
        grid = base_grid.copy()
        near = clearance_of(grid, resolution)
        walkable = _exact(near, grid, shapes, origin, resolution, clearance, s_key=s_key) if exact else near >= clearance - resolution / 2
        labels, _, _ = components(walkable, walkable)
        if len(_BARE_FLOOR_CACHE) >= 64:
            _BARE_FLOOR_CACHE.clear()
        _BARE_FLOOR_CACHE[b_key] = (grid, labels, origin, resolution, near.copy())
        return Floor(grid, labels, (), origin, resolution, near)
    base_grid, origin, frame = _static_raster(shapes, resolution, s_key)
    grid = base_grid.copy()
    for _, poly in boxes:
        if (masked := frame.polygon_mask(poly)) is not None:
            r0, c0, mask = masked
            grid[r0 : r0 + mask.shape[0], c0 : c0 + mask.shape[1]][mask] = 0
    near = clearance_of(grid, resolution)
    walkable = _exact(near, grid, shapes, origin, resolution, clearance, s_key=s_key) if exact else near >= clearance - resolution / 2
    labels, _, _ = components(walkable, walkable)
    return Floor(grid, labels, boxes, origin, resolution, near)


def _exact(
    near: np.ndarray,
    grid: np.ndarray,
    shapes: Mapping[str, Any],
    origin: tuple[float, float],
    resolution: float,
    clearance: float,
    *,
    s_key: bytes | None = None,
) -> np.ndarray:
    """The cells walkable `clearance` from the walls, the occupied shapes and the edge of the free rooms, doors and cabins
    that `shapes` draws (`Level.grid_shapes`), the raster's clearance `near` of the cells within `EXACT_BAND` of
    `clearance` replaced by their centres' distance to those shapes. A wall drawn as a line of cells, and the frame, put a
    cell's raster clearance up to about a cell off, and a passage's middle can fall between two cell centres: a cell
    counts where the floor walkable `clearance` from the shapes reaches it, so a passage just twice `clearance` wide
    stays open and one just narrower stays shut."""
    walkable = near >= clearance + EXACT_BAND
    band = (grid == 255) & (near >= clearance - EXACT_BAND) & ~walkable
    if not band.any():
        return walkable
    key = _static_shapes_key(shapes, resolution) if s_key is None else s_key
    static_tree, room_base = _static_exact_geom(shapes, clearance, key)
    box_polys = [polygon for _, polygon in shapes.get("static_objects") or ()]
    rows, cols = np.nonzero(band)
    xs = origin[0] + (cols + 0.5) * resolution
    ys = origin[1] + (grid.shape[0] - 1 - rows + 0.5) * resolution
    pts = shapely.points(xs, ys)
    best_dist = np.full(len(rows), np.inf, dtype=float)
    if static_tree is not None:
        (s_idx, _), s_dist = static_tree.query_nearest(pts, return_distance=True, all_matches=False)
        best_dist[s_idx] = np.minimum(best_dist[s_idx], s_dist)
    if box_polys:
        (b_idx, _), b_dist = shapely.STRtree(box_polys).query_nearest(pts, return_distance=True, all_matches=False)
        best_dist[b_idx] = np.minimum(best_dist[b_idx], b_dist)
    finite = np.isfinite(best_dist)
    if finite.any():
        near[rows[finite], cols[finite]] = best_dist[finite]
    room = shapely.difference(room_base, shapely.buffer(shapely.union_all(box_polys), clearance)) if box_polys else room_base
    # every cell the walkable floor touches: within half a cell's diagonal of it
    reached = shapely.buffer(room, resolution * 0.71)
    shapely.prepare(reached)
    walkable[rows, cols] = shapely.contains_xy(reached, xs, ys)
    return walkable


def _unresolved(model: Identifier) -> str:
    """Why a model does not resolve: what each asset bucket answered (it does not hold it: a stale name; an expired token,
    an unreachable host: the machine), else that no asset root holds it."""
    answers = NetResolver.answers(model)
    if answers:
        return "; ".join(answers)
    return "the asset network is off and no asset root holds it" if NetResolver.offline() else "no asset root holds it"


async def _annotations(objects: Sequence[Obstacle]) -> list[dict | str]:
    """Each object's annotation as the runtime reads it (an empty dict for an object without a model or a model without an
    annotation.yaml: a target without an obstacle), or why its model does not resolve; each model resolved once."""

    async def one(obstacle: Obstacle) -> dict | str:
        try:
            view = await obstacle.model.resolve()
        except FileNotFoundError:
            return f"{obstacle.model.name!r} does not resolve ({_unresolved(obstacle.model)})"
        return view.annotation or {}

    models = {str(o.model.relpath()): o for o in objects if not o.target_only}
    resolved = dict(zip(models, await asyncio.gather(*(one(obstacle) for obstacle in models.values())), strict=True))
    return [{} if o.target_only else resolved[str(o.model.relpath())] for o in objects]


def locked(door: Door) -> bool:
    """Whether a door is shut to everyone: a gate locked with nobody authorized."""
    return any(item.get("preset") == "gate" and (item.get("params") or {}).get("locked") and not (item.get("params") or {}).get("authorized") for item in authored_semantics(door.semantics))


def agent_type(name: str, base: Path | None) -> AgentType | None:
    """The agent type a scenario names: a yaml file relative to `base`, or a builtin name; None when neither loads."""
    if not ("/" in name or name.endswith(".yaml")):
        return BUILTIN_AGENTS.get(name)
    path = Path(name) if Path(name).is_absolute() or base is None else base / name
    return load_agent_type_from_file(path) if path.is_file() else None


def _stops(definition: AgentType, owner: str) -> list[UsePoint]:
    """The go_to poses of an agent type."""
    return [UsePoint(owner, f"go_to {sequence}.{name} of {definition.name}", step.target_pose.x, step.target_pose.y, DISTANCE_TOLERANCE, walker=owner) for sequence, spec in definition.sequences.items() for name, step in spec.steps.items() if isinstance(step, GoToStepDef) and step.target_pose is not None]


def _targets(definition: AgentType) -> set[str]:
    """The object ids and types an agent type's steps walk to."""
    return {step.target for spec in definition.sequences.values() for step in spec.steps.values() if isinstance(step, StepDef | GoToStepDef) and step.target}


def targeted(obstacle: Obstacle, targets: Iterable[str]) -> bool:
    """Whether people seek an interactable: it satisfies a need, or a step names it or its type."""
    names = {obstacle.name, str(obstacle.humansim.get("type", ""))}
    return bool(obstacle.humansim.get("satisfies")) or bool(names & set(targets))


def _crossing(walls: shapely.Geometry, a: tuple[float, float], b: tuple[float, float]) -> bool:
    return bool(shapely.intersects(walls, shapely.LineString([a, b])))


def check(
    view: WorldView,
    world: World,
    scenario: Scenario | None = None,
    *,
    scenario_dir: Path | None = None,
    origins: Mapping[str, tuple[float, float]] | None = None,
    stand: Stand | None = None,
    only: Callable[[str], bool] | None = None,
) -> list[Finding]:
    """The findings of a world (its level objects) and a `scenario` (its objects, humans with their starts, waypoints
    and agent types' go_to poses, sources and sinks; in the map frame, each level shifted by its entry of `origins`;
    agent type files relative to `scenario_dir`), every model resolved through `view`. Of the interactables only those
    people seek count (`targeted`), seats only with `stand`, and only the objects, humans and regions whose name `only`
    takes when given."""
    origins = origins or {}
    scenario = scenario or Scenario()
    first = next(iter(world.levels))
    wanted = only or (lambda _name: True)

    def place(level: str, x: float, y: float) -> tuple[str, float, float]:
        """The level of a scenario point and the point in its frame: an explicit level's frame, else the map frame of the level whose zones hold it."""
        if level in world.levels:
            return level, x, y
        for level_id, held in world.levels.items():
            dx, dy = origins.get(level_id, (0.0, 0.0))
            if any(len(z.polygon) >= 3 and z.shape().covers(shapely.Point(x - dx, y - dy)) for z in held.zones):
                return level_id, x - dx, y - dy
        dx, dy = origins.get(first, (0.0, 0.0))
        return first, x - dx, y - dy

    placed = [(level_id, o) for level_id, level in world.levels.items() for o in level.objects]
    for obstacle in scenario.objects:
        level_id, x, y = place(obstacle.level, obstacle.pose.position.x, obstacle.pose.position.y)
        placed.append((level_id, attrs.evolve(obstacle, pose=Pose(Position(x, y, obstacle.pose.position.z), obstacle.pose.orientation))))
    with world_assets(view, world):
        annotations = Identifier._run_sync(_annotations([o for _, o in placed]))
    findings = [Finding(o.name, "model", why) for (_, o), why in zip(placed, annotations, strict=True) if isinstance(why, str)]

    points: dict[str, list[UsePoint]] = {first: []}

    def add(level: str, point: UsePoint) -> None:
        level_id, x, y = place(level, point.x, point.y)
        points.setdefault(level_id, []).append(attrs.evolve(point, x=x, y=y))

    targets: set[str] = set()
    radii: dict[str, float] = {}
    #: the walkers' radii at their types' means, for their routes (the detour rule)
    typical: dict[str, float] = {}
    for human in scenario.humans:
        agent = human.agent.get("agent_type", "adult") if isinstance(human.agent, dict) else human.agent
        definition = agent_type(agent, human.included_from or scenario_dir) if isinstance(agent, str) else None
        targets |= _targets(definition) if definition is not None else set()
        fixed = human.agent.get("radius") if isinstance(human.agent, dict) else None
        radii[human.name], typical[human.name] = agent_radius(definition, fixed), agent_radius(definition, fixed, sd=0.0)
        add(human.level, UsePoint(human.name, "start", human.pose.position.x, human.pose.position.y, DISTANCE_TOLERANCE, walker=human.name))
        for i, w in enumerate(human.waypoints):
            if w.elevator is None:  # an elevator waypoint is a ride, its cabin's
                add(w.level or human.level, UsePoint(human.name, f"waypoint {i}", w.x, w.y, DISTANCE_TOLERANCE, walker=human.name))
        for stop in _stops(definition, human.name) if definition is not None else []:
            add(human.level, stop)
    sources: list[tuple[str, UsePoint, shapely.Polygon]] = []
    for name, region in scenario.regions.items():
        agent = (region.config.get("agent") or {}).get("agent_type", "adult") if region.type == "source" else None
        definition = agent_type(agent, scenario_dir) if isinstance(agent, str) else None
        targets |= _targets(definition) if definition is not None else set()
        if region.type == "source":
            fixed = (region.config.get("agent") or {}).get("radius")
            radii[name], typical[name] = agent_radius(definition, fixed), agent_radius(definition, fixed, sd=0.0)
        if len(region.polygon) < 3:
            continue
        level_id, _, _ = place("", *region_point([(p.x, p.y) for p in region.polygon]))
        dx, dy = origins.get(level_id, (0.0, 0.0))
        polygon = shapely.Polygon([(p.x - dx, p.y - dy) for p in region.polygon])
        for point in region_points(name, region):
            if region.type == "source":
                sources.append((level_id, attrs.evolve(point, x=point.x - dx, y=point.y - dy), polygon))
            else:
                add("", point)
        for stop in _stops(definition, name) if definition is not None else []:
            add("", stop)
    for (level_id, obstacle), annotation in zip(placed, annotations, strict=True):
        if targeted(obstacle, targets):
            points.setdefault(level_id, []).extend(object_points(obstacle, annotation if isinstance(annotation, dict) else None, stand))
    # the crowd's points take the widest walker of the scenario: where it stops one sd above a drawn radius, its route at the mean
    crowd_radius = max(radii.values(), default=DEFAULT_RADIUS)
    crowd_typical = max(typical.values(), default=agent_radius(None, sd=0.0))

    def route_of(point: UsePoint, of: Mapping[str, float] = radii, crowd: float = crowd_radius) -> float:
        """The route clearance where a point's walker stops; with `typical` and `crowd_typical`, its route's."""
        return route_clearance(of.get(point.walker, crowd) if point.walker is not None else crowd)

    boxes: dict[str, list[tuple[str, shapely.Polygon]]] = {}
    # the floor without objects and with every door open: a pocket the walls close off by themselves is no room cut off
    bare: dict[str, Floor] = {}
    walls: dict[str, shapely.Geometry] = {}
    for level_id, level in world.levels.items():
        shut = [door for door in level.doors if locked(door)]
        boxes[level_id] = [(o.name, box) for (lid, o), annotation in zip(placed, annotations, strict=True) if lid == level_id and isinstance(annotation, dict) and (box := object_box(o, annotation)) is not None]
        boxes[level_id] += [(f"locked door {door.name}", cast("shapely.Polygon", shapely.LineString([(door.start.x, door.start.y), (door.end.x, door.end.y)]).buffer(RESOLUTION))) for door in shut]
        bare[level_id] = level_floor(level, [], open_doors=True)
        walls[level_id] = shapely.union_all([shapely.LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in level.all_walls] + [shapely.LineString([(d.start.x, d.start.y), (d.end.x, d.end.y)]) for d in shut])
    by_clearance: dict[float, dict[str, Floor]] = {}

    def floors_at(clearance: float) -> dict[str, Floor]:
        """Every level's floor walkable `clearance` from walls and boxes, made once."""
        if clearance not in by_clearance:
            by_clearance[clearance] = {level_id: level_floor(level, boxes[level_id], clearance=clearance) for level_id, level in world.levels.items()}
        return by_clearance[clearance]

    reached: dict[float, tuple[dict[str, set[tuple[str, int]]], set[tuple[str, int]]]] = {}

    def reach_at(clearance: float) -> tuple[dict[str, set[tuple[str, int]]], set[tuple[str, int]]]:
        """The floor parts each walker reaches at `clearance` from where it starts, joined by elevators, stairs and
        teleport zones, and the parts any walker reaches."""
        if clearance not in reached:
            floors = floors_at(clearance)

            def at(level_id: str, x: float, y: float) -> set[tuple[str, int]]:
                return {(level_id, label) for label in floors[level_id].parts_at(x, y)}

            starts: dict[str, set[tuple[str, int]]] = {}
            for level_id, here in points.items():
                for p in here:
                    if p.point == "start" and p.walker is not None:
                        starts.setdefault(p.walker, set()).update(at(level_id, p.x, p.y))
            for level_id, point, polygon in sources:
                starts.setdefault(point.object, set()).update((level_id, label) for label in floors[level_id].parts_in(polygon))
            links = _links(world, scenario, place, at)

            def closure(nodes: set[tuple[str, int]]) -> set[tuple[str, int]]:
                seen, todo = set(nodes), list(nodes)
                while todo:
                    for node in links.get(todo.pop(), ()):
                        if node not in seen:
                            seen.add(node)
                            todo.append(node)
                return seen

            reach = {walker: closure(nodes) for walker, nodes in starts.items()}
            reached[clearance] = reach, set().union(*reach.values()) if reach else set()
        return reached[clearance]

    def parts(level_id: str, nodes: set[tuple[str, int]]) -> frozenset[int]:
        return frozenset(label for lid, label in nodes if lid == level_id)

    floors = floors_at(WALKER_CLEARANCE)
    reach, everyone = reach_at(WALKER_CLEARANCE)
    for level_id, here in sorted(points.items()):
        floor = floors[level_id]
        crowd = parts(level_id, everyone) or floor.largest()
        seen_points: set[tuple[str, str]] = set()
        for point in here:
            if (point.object, point.point) in seen_points:
                continue
            seen_points.add((point.object, point.point))
            if point.point == "start":
                # a start in a pocket smaller than a room reaches nothing a walker is sent to
                reached_here = parts(level_id, reach.get(point.walker or "", set()))
                distance = 0.0 if floor.area(reached_here) >= CUT_OFF_AREA else floor.distance(point.x, point.y, floor.largest())
                floor_distance = distance
            else:
                own = reach.get(point.walker or "")
                if own is not None and not own:
                    continue  # the walker's start already fails
                walkable = (parts(level_id, own) if own else frozenset()) or crowd
                floor_distance = floor.distance(point.x, point.y, walkable)
                # a seat's standing point lies on its furniture's box edge (`seat_approach`): measured to the floor's edge, as before
                distance = floor_distance if " standing point" in point.point else floor.stop(point.x, point.y, walkable, route_of(point))
            if distance >= point.reach:
                findings.append(Finding(point.object, point.point, floor.why(point.x, point.y, point.object), level_id, point.x, point.y, distance, point.reach))
            elif point.previous is not None and _crossing(walls[level_id], point.previous, (point.x, point.y)):
                findings.append(Finding(point.object, point.point, "lies behind a wall from the object or the queue slot before it", level_id, point.x, point.y, distance, point.reach))
            elif point.point != "start" and not point.point.startswith("queue slot") and (route := route_of(point, typical, crowd_typical)) > WALKER_CLEARANCE:
                # where people are sent, the floor a walker's own route keeps to (its clearance) must reach the spot it stops
                # at, inside the building: HumanSim takes such a route first, outside the building too, else its narrowest
                wide = floors_at(route)[level_id]
                wide_reach, wide_everyone = reach_at(route)
                own = wide_reach.get(point.walker or "")
                detour = wide.distance(point.x, point.y, (parts(level_id, own) if own else frozenset()) or parts(level_id, wide_everyone) or wide.largest())
                if detour - floor_distance > route - WALKER_CLEARANCE + DETOUR_SLACK:
                    why = f"lies where walkers get only by HumanSim's narrowest routes ({WALKER_CLEARANCE:g} m from walls and objects), or outside an open building: the floor their own routes keep to ({route:g} m off) ends {detour:.2f} m from it"
                    findings.append(Finding(point.object, point.point, why, level_id, point.x, point.y, detour, point.reach, detour=True))
        # the zones people are sent to; with nobody sent anywhere, every zone of a scenario with demand (a crowd read from it later);
        # only floor that objects, locks or doors cut off counts, floor the crowd's part reaches on the bare floor
        demand = any(p.walker is None and p.point != "sink" for p in here)
        open_parts = np.unique(bare[level_id].labels[np.isin(floor.labels, list(crowd))])
        joined = np.isin(bare[level_id].labels, open_parts[open_parts > 0])
        for zone in world.levels[level_id].zones:
            if len(zone.polygon) < 3:
                continue
            shape = zone.shape()
            if (reach or not demand) and not any(shape.covers(shapely.Point(p.x, p.y)) for p in here):
                continue
            if (cut := floor.cut_off(shape, crowd, joined)) is not None:
                area, x, y = cut
                findings.append(Finding(zone.name, "floor", f"has {area:.1f} m2 of floor walkers cannot reach from where they start, around", level_id, x, y, floor.distance(x, y, crowd), 0.0))
    for level_id, point, polygon in sources:
        if not floors[level_id].parts_in(polygon):
            findings.append(Finding(point.object, "source", "holds no floor a walker reaches", level_id, point.x, point.y, floors[level_id].distance(point.x, point.y, floors[level_id].largest()), point.reach))
    return [finding for finding in findings if wanted(finding.object)]


def _links(
    world: World,
    scenario: Scenario,
    place: Callable[[str, float, float], tuple[str, float, float]],
    at: Callable[[str, float, float], set[tuple[str, int]]],
) -> dict[tuple[str, int], set[tuple[str, int]]]:
    """The floor parts that elevators, stair halves and the scenario's teleport zones join, both ways."""
    ends: dict[str, set[tuple[str, int]]] = {}
    joins: list[tuple[str, str]] = []
    for level_id, level in world.levels.items():
        for elevator in level.elevators:
            door = elevator_doorway_pose(elevator, standoff=CABIN_DOOR_THRESHOLD + DISTANCE_TOLERANCE)
            ends[elevator.name] = at(level_id, door.position.x, door.position.y)
            joins += [(elevator.name, other) for other in elevator.destinations]
        for stair in level.stairs:
            ends[stair.name] = at(level_id, stair.mouth.x, stair.mouth.y)
            joins += [(stair.name, stair.to)] if stair.to else []
    for zone in scenario.teleport_zones:
        ends[zone.name] = at(*place("", zone.entry[0], zone.entry[1]))
        joins += [(zone.name, other) for other in zone.destinations]
    links: dict[tuple[str, int], set[tuple[str, int]]] = {}
    for a, b in joins:
        for one in ends.get(a, set()):
            for other in ends.get(b, set()):
                links.setdefault(one, set()).add(other)
                links.setdefault(other, set()).add(one)
    return links


def check_scenario(view: WorldView, scenario: str, *, stand: Stand | None = None, seed: int = 0) -> list[Finding]:
    """The findings of a world on disk and one of its scenarios, the objects and humans posed by zone name drawn with
    `seed` on walkable floor of the world, as the runtime draws them clear of its map."""
    world = view.load(validate=False)
    origins = view.level_origins() or dict.fromkeys(world.levels, (0.0, 0.0))
    with world_assets(view, world):
        annotations = {level_id: Identifier._run_sync(_annotations(level.objects)) for level_id, level in world.levels.items()}
    # where the runtime draws them: clear of its map, whose doors are drawn open
    floors = {level_id: level_floor(level, [(o.name, box) for o, a in zip(level.objects, annotations[level_id], strict=True) if isinstance(a, dict) and (box := object_box(o, a)) is not None], open_doors=True, exact=False) for level_id, level in world.levels.items()}

    def walkable(point: Position) -> bool:
        for level_id, floor in floors.items():
            dx, dy = origins.get(level_id, (0.0, 0.0))
            cell = floor.cell(point.x - dx, point.y - dy)
            if cell is not None and floor.labels[cell] > 0:
                return True
        return False

    scenario_view = view.scenario(scenario).resolve_sync()
    loaded = scenario_view.load(converter=world.compact_world(origins=origins).zone_converter(np.random.default_rng(seed), is_valid=walkable))
    return check(view, world, loaded, scenario_dir=scenario_view.path, origins=origins, stand=stand)


def check_world(view: WorldView, *, stand: Stand | None = None) -> list[Finding]:
    """The findings of a world on disk without a scenario: its level objects."""
    return check(view, view.load(validate=False), stand=stand)


__all__ = [
    "CLEARANCE_MARGIN",
    "QUEUE_SLOTS",
    "RADIUS_SD",
    "ROUTE_CAP",
    "WALKER_CLEARANCE",
    "Finding",
    "Floor",
    "UsePoint",
    "agent_radius",
    "agent_type",
    "blocking",
    "check",
    "check_scenario",
    "check_world",
    "describe",
    "level_floor",
    "line_slots",
    "locked",
    "object_box",
    "object_points",
    "region_point",
    "region_points",
    "route_clearance",
    "targeted",
]
