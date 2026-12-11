"""The corpus the crowd forecaster learns INFRA's layouts from: furnished procedural buildings and random valid
rearrangements of everything in them that moves.

- **building** (`concourse`): a concourse drawn by a seed (spine, width, bend, branches, pillars), furnished along its
  walls and floor, with the study's crowd between its ends and branches (`infra.entrance_crowd`). `adopt` takes an
  existing building instead and gives it that crowd, between its exterior doors and its rooms.
- **rearrangement** (`rearrange`): a share of the movable objects, drawn per layout, each moved to a random spot the
  placement rules pass (`movable.candidate_relocations`: room, walls, doors, passages, walkways, queues), then, in two of
  three layouts, the robot stations at random spots their rules pass (`place.candidate_spots`).

No layout is dropped for its effect on the crowd: what the rules pass is kept, in the order it is drawn. A world here is
its world.yaml and its crowd; `layout.yaml` beside it records what moved.

`python3 -m arena_simulation_setup.generative.flowedit.crowd_corpus {concourse,adopt,layouts}` writes under
$ARENA_ASSETS_DIR_LOCAL/worlds.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs

from . import infra, movable, place
from .edit import EditType, Site, apply, open_site
from .walkway import _parked_member

if TYPE_CHECKING:
    import shapely
    from shapely.geometry.base import BaseGeometry

SCENARIO = "crowd"
RECORD = "layout.yaml"
#: What furnishes a concourse: models of arena-public that `movable` classifies as movable
FURNITURE = ("Hospital/Waiting_Room_Bench", "Office/SM_Plant01", "Office/Water_Cooler", "Hospital/Reception_Counter", "Office/Table_Round", "Office/Table_B", "Hospital/SM_WaterDispenser_01a")
#: One object per this much floor [m2]
FLOOR_PER_OBJECT = 45.0
#: Walkers present per m2 of floor, drawn in this range: the twin's busy hour has 0.06
DENSITY = (0.02, 0.07)
#: The most walkers an entrance takes in [ped/s]: a doorway walked both ways then works at a tenth of what it carries
ENTRANCE_RATE = 0.05
#: ... and a dock, an end of a concourse as wide as it, with sides of its own for each way
DOCK_RATE = 1.0
#: A walk's length over the straight line between its ends
WALK_OVER_LINE = 1.2
#: How far a rearranged object may go within its room, and the grid of spots tried [m]
REACH_M, STEP_M = 25.0, 2.0
STATIONS = ("charger_pair", "bay_pair", "locker")
STATION_SHARE = 2.0 / 3.0
#: Draws of a concourse before its seed is given up
CONCOURSE_DRAWS = 10
#: An angled joint of a concourse can leave a zone that is a sliver: no floor, and no outline Arena's map can draw [m2]
MIN_ZONE_M2 = 1.0
#: Draws of a station layout before a layout goes without
STATION_TRIES = 200


def concourse_config(rng: random.Random) -> dict[str, Any]:
    """The configuration of a random concourse: a spine, and the branches and pillars that fit it."""
    length, width = round(rng.uniform(50.0, 110.0), 1), round(rng.uniform(6.0, 14.0), 1)
    shape = rng.choice(("straight", "straight", "l_bend", "s_bend"))
    config: dict[str, Any] = {"shape": shape, "length": length, "width": width, "dock_depth": 3.0}
    if shape != "straight":
        config |= {"bend_angle_deg": rng.choice((30.0, 45.0, 60.0, 90.0)), "corner_fillet_radius": 4.0}
    else:
        stations = rng.sample([length * share for share in (0.25, 0.4, 0.6, 0.75)], rng.choice((0, 1, 1, 2)))
        config["branches"] = [{"at_s": round(at, 1), "width": round(rng.uniform(3.0, 8.0), 1), "length": round(rng.uniform(12.0, 35.0), 1), "side": rng.choice(("left", "right", "both")), "angle_deg": 90.0, "is_room": False} for at in stations]
    rows = rng.choice(((), (0.0,), (0.5, -0.5))) if width >= 7.0 else ()
    config["colonnades"] = [{"start_s": 10.0, "end_s": length - 10.0, "spacing": round(rng.uniform(6.0, 10.0), 1), "lateral_ratio": at, "radius": rng.choice((0.3, 0.35, 0.45))} for at in rows]
    return config


def _level(site: Site) -> tuple[str, Any]:
    if len(site.world.levels) != 1:
        raise ValueError(f"{site.base} has {len(site.world.levels)} levels, the corpus takes worlds of one")
    ((level_id, level),) = site.world.levels.items()
    return str(level_id), level


def _floor(site: Site) -> tuple[BaseGeometry, BaseGeometry]:
    """The floor, and the walls and objects on it."""
    import shapely

    from arena_simulation_setup.shared.navmesh import nav_walls

    level_id, level = _level(site)
    floor = shapely.union_all([shapely.make_valid(shapely.Polygon([(p.x, p.y) for p in zone.polygon])) for zone in level.zones if len(zone.polygon) >= 3])
    # zones that a wall's thickness parts are one floor where a door joins them
    floor = floor.buffer(0.1, join_style="mitre").buffer(-0.1, join_style="mitre")
    walls = shapely.MultiLineString([[(w.start.x, w.start.y), (w.end.x, w.end.y)] for w in nav_walls(level)])
    return floor, shapely.union_all([walls, place._context(site, level_id, frozenset()).obstacle_union])


def _dock_entrances(site: Site) -> list[place.Entrance]:
    return [place.Entrance(z.name, "building", ((round(c.x, 2), round(c.y, 2)),), True) for z in _level(site)[1].zones if z.name.startswith("dock_") for c in (z.shape().centroid,)]


def _door_entrances(site: Site, floor: BaseGeometry, blocked: BaseGeometry) -> list[place.Entrance]:
    """A building's exterior doors, 1 m inside them, and its rooms, where each has floor to stand on nearest its middle."""
    import shapely
    import shapely.ops

    from .read import read_graph

    graph = read_graph(site.graph)
    _, level = _level(site)
    walk = infra.walk_area(floor, blocked)
    exterior = set(graph.exterior_doors())
    out = []
    for door in level.doors:
        (ax, ay), (bx, by) = (door.start.x, door.start.y), (door.end.x, door.end.y)
        length = math.dist((ax, ay), (bx, by))
        if door.name not in exterior or length < 0.3:
            continue
        mid, normal = ((ax + bx) / 2.0, (ay + by) / 2.0), (-(by - ay) / length, (bx - ax) / length)
        inside = min(((mid[0] + s * normal[0], mid[1] + s * normal[1]) for s in (1.0, -1.0)), key=lambda p: walk.distance(shapely.Point(p)))
        out.append(place.Entrance(f"door_{door.name}", "building", ((round(inside[0], 2), round(inside[1], 2)),), True))
    for zone in level.zones:
        if graph.purposes.get(zone.name) == "transit" or len(zone.polygon) < 3:
            continue
        free = zone.shape().buffer(-infra.ENTRANCE_WALL_M).intersection(walk)
        if free.area < infra.ENTRANCE_MIN_M2:
            continue
        at = shapely.ops.nearest_points(free, zone.shape().centroid)[0]
        out.append(place.Entrance(f"room_{zone.name}", "other", ((round(at.x, 2), round(at.y, 2)),), not exterior))
    return out


def parked_at(layout: place.Layout) -> list[str]:
    """The station objects of `layout` robots park at: their docks are no floor for the crowd."""
    return [o.name for spot in layout.spots for o in spot.objects if _parked_member(o.name)]


def write_world(site: Site, name: str, scenario: Path | None) -> Path:
    """`site` as the world `name` under the writable worlds root, with the crowd of `scenario`; its own models are those
    of the world it came from."""
    from arena_simulation_setup.tree.World import WorldIdentifier

    view = WorldIdentifier(name).resolve_write_sync()
    if view.path.exists():
        shutil.rmtree(view.path)
    view.save(site.world)
    if (site.root / "assets").is_dir():
        (view.path / "assets").symlink_to((site.root / "assets").resolve(), target_is_directory=True)
    if scenario is not None:
        shutil.copytree(scenario, view.path / "scenarios" / scenario.name)
    return view.path


def _record(root: Path, doc: dict[str, Any]) -> None:
    from arena_simulation_setup.tree.World.write import to_yaml

    (root / RECORD).write_text(to_yaml(doc))


def _give_crowd(root: Path, rng: random.Random, *, docks: bool) -> None:
    """The study's crowd for the building at `root`, between its docks, or its exterior doors and rooms."""
    site = open_site(root)
    floor, blocked = _floor(site)
    entrances = _dock_entrances(site) if docks else _door_entrances(site, floor, blocked)
    groups = sorted({e.type for e in entrances})
    config = infra.SiteConfig(site=root.name, scenario=SCENARIO, facts=place.SiteFacts(tuple(entrances)), flow_split=tuple(((kind,), 1.0 / len(groups)) for kind in groups), crowd_side="left")
    rate = min(_rate(config, rng.uniform(*DENSITY) * infra.walk_area(floor, blocked).area), len(entrances) * (DOCK_RATE if docks else ENTRANCE_RATE))
    doc, _, _ = infra.entrance_crowd(config, floor, walls=blocked, rate=rate, visitor_rate_per_h=0.0, split_docks=docks)
    infra.write_crowd(root / "scenarios" / SCENARIO, doc, None, {}, f"crowd corpus: {len(entrances)} entrances, {rate} walkers/s in all")
    _record(root, {"building": root.name, "rate": rate, "entrances": [{"name": e.name, "type": e.type, "at": list(e.anchor)} for e in entrances]})


def _rate(config: infra.SiteConfig, present: float) -> float:
    """The inflow in all [ped/s] that keeps `present` walkers on the way between the entrances (Little's law)."""
    from .demand import WALK_SPEED_MPS

    shares = infra.entrance_shares(config)
    at = {e.name: e.anchor for e in config.facts.entrances}
    pairs = [(math.dist(at[a], at[b]), shares[a] * shares[b]) for a in at for b in at if a != b]
    line = sum(d * w for d, w in pairs) / sum(w for _, w in pairs)
    seconds = sum(part * WALK_OVER_LINE * line / WALK_SPEED_MPS[group] for group, _, part in infra.GROUPS)
    return round(present / seconds, 3)


def concourse(name: str, seed: int) -> Path:
    """Write the furnished concourse of `seed` as the world `name`, with its crowd: the first drawn whose outline Arena's
    geometry takes."""
    import shapely

    from arena_simulation_setup.generative.world import WorldGenerator, WorldGeneratorType
    from arena_simulation_setup.tree.World import WorldIdentifier

    root = WorldIdentifier(name).resolve_write_sync().path
    for draw in range(CONCOURSE_DRAWS):
        rng = random.Random(f"crowd corpus {seed} {draw}")
        world = WorldGenerator(WorldGeneratorType.CONCOURSE, concourse_config(rng), seed=seed).compute()
        if any(not zone.shape().is_valid or zone.shape().area < MIN_ZONE_M2 for level in world.levels.values() for zone in level.zones):
            continue
        if root.exists():
            shutil.rmtree(root)
        WorldIdentifier(name).resolve_write_sync().save(world)
        try:
            write_world(furnish(open_site(root), rng), name, None)
            _give_crowd(root, rng, docks=True)
        except (shapely.errors.GEOSException, ValueError):
            continue
        return root
    raise RuntimeError(f"none of {CONCOURSE_DRAWS} concourses of seed {seed} has an outline Arena's geometry takes")


def adopt(source: Path, name: str, seed: int) -> Path:
    """Write the building at `source` as the world `name`, with a crowd of `seed` in place of its scenarios."""
    from arena_simulation_setup.tree.World import WorldIdentifier

    root = WorldIdentifier(name).resolve_write_sync().path
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(source, root, ignore=shutil.ignore_patterns("scenarios", "map"))
    _give_crowd(root, random.Random(f"crowd corpus {seed}"), docks=False)
    return root


def furnish(site: Site, rng: random.Random) -> Site:
    """`site` with one object per FLOOR_PER_OBJECT of its floor, each where the placement rules pass it. An object is put
    down in the middle of a room drawn by area and moved from there; one no spot passes is left out."""
    level_id, level = _level(site)
    rooms = [z for z in level.zones if len(z.polygon) >= 3 and not z.name.startswith("dock_")]
    areas = [z.shape().area for z in rooms]
    for k in range(round(sum(areas) / FLOOR_PER_OBJECT)):
        (room,) = rng.choices(rooms, areas)
        # anywhere in the room: the rules judge the spot it moves to, not this one
        at = _point_in(room.shape(), rng)
        model = rng.choice(FURNITURE)
        tried = apply(site, EditType.INSERT, f"obj:corpus_{k}", {"model": model, "x": at[0], "y": at[1], "yaw": rng.choice((0.0, 0.5, 1.0, 1.5)) * math.pi, "level": level_id})
        moved = _moved(tried, f"corpus_{k}", rng)
        site = moved[0] if moved is not None else site
    return site


def _point_in(shape: shapely.Polygon, rng: random.Random) -> tuple[float, float]:
    import shapely

    x0, y0, x1, y1 = shape.bounds
    while True:
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if shape.covers(shapely.Point(x, y)):
            return round(x, 3), round(y, 3)


def _moved(site: Site, name: str, rng: random.Random, facts: place.SiteFacts | None = None, keep_out: Sequence[BaseGeometry] = ()) -> tuple[Site, movable.ObjectRelocation] | None:
    """`site` with the object at a random spot the rules pass, None when it has none or does not move."""
    obj = next((o for o in movable.classify_site(site) if o.name == name), None)
    if obj is None or not obj.is_movable or obj.footprint is None:
        return None
    spots = [s for s in movable.candidate_relocations(site, obj, facts=facts, keep_out=keep_out, step_m=STEP_M, max_relocation_m=REACH_M) if s.valid]
    if not spots:
        return None
    spot = rng.choice(spots)
    move = movable.ObjectRelocation(
        name=obj.name,
        model=obj.model,
        category=obj.category,
        level=obj.level,
        zone=spot.zone,
        from_x=obj.x,
        from_y=obj.y,
        from_yaw=obj.yaw,
        to_x=spot.x,
        to_y=spot.y,
        to_yaw=spot.yaw,
        z=spot.z,
        old_footprint=obj.footprint,
        new_footprint=spot.footprint,
        shoreline_before_s_h=0.0,
        shoreline_after_s_h=0.0,
        child_relocations=movable._build_child_relocations(site, obj, spot.x, spot.y, spot.yaw),
    )
    return movable.apply_relocations(site, [move]), move


def _stations(site: Site, rng: random.Random, facts: place.SiteFacts, keep_out: BaseGeometry) -> place.Layout | None:
    """Robot stations at random spots their rules pass, alone and together; None when none of STATION_TRIES draws does."""
    pools = [[s for s in place.candidate_spots(site, name, facts=facts) if s.valid and not s.keep_clear.intersects(keep_out)] for name in STATIONS]
    if not all(pools):
        return None
    for _ in range(STATION_TRIES):
        layout = place.Layout.of([rng.choice(pool) for pool in pools])
        if not place.check_layout(site, layout):
            return layout
    return None


@attrs.frozen(eq=False)
class Rearrangement:
    site: Site
    moves: tuple[movable.ObjectRelocation, ...]
    stations: place.Layout | None


def rearrange(site: Site, scenario: Path, seed: int) -> Rearrangement:
    """The rearrangement of `site` that `seed` draws."""
    import shapely

    rng = random.Random(f"crowd corpus layout {site.base} {seed}")
    # no crowd in the facts: the clearance rule then takes every passage as two-way, the stricter reading
    facts = place.SiteFacts()
    keep_out = infra.keep_out(scenario)
    names = [o.name for o in movable.classify_site(site) if o.is_movable]
    share = rng.uniform(0.2, 1.0)
    chosen = rng.sample(names, round(share * len(names)))
    moves = []
    for name in chosen:
        moved = _moved(site, name, rng, facts, keep_out)
        if moved is not None:
            site, move = moved
            moves.append(move)
    stations = _stations(site, rng, facts, shapely.union_all(keep_out)) if rng.random() < STATION_SHARE else None
    if stations is not None:
        site = place.apply_layout(site, stations)
    return Rearrangement(site, tuple(moves), stations)


def layout(root: Path, seed: int, crowd: str = SCENARIO) -> Path:
    """Write rearrangement `seed` of the building at `root`, with its scenario `crowd`, as `<building>__layout_<seed>`."""
    scenario = root / "scenarios" / crowd
    site = open_site(root)
    drawn = rearrange(site, scenario, seed)
    out = write_world(drawn.site, f"{site.base}__layout_{seed}", scenario)
    parked = [] if drawn.stations is None else parked_at(drawn.stations)
    _record(out, {"building": root.name, "seed": seed, "moves": [m.record() for m in drawn.moves], "parked": parked, "stations": [] if drawn.stations is None else [{"element": s.element.name, "spot": s.id} for s in drawn.stations.spots]})
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = parser.add_subparsers(dest="verb", required=True)
    p = verbs.add_parser("concourse", help="write the furnished concourse of a seed")
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p = verbs.add_parser("adopt", help="take an existing building, with a corpus crowd")
    p.add_argument("source", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p = verbs.add_parser("layouts", help="write rearrangements of a building")
    p.add_argument("root", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    p.add_argument("--crowd", default=SCENARIO, help="the building's crowd scenario (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.verb == "concourse":
        print(concourse(args.name, args.seed))
    elif args.verb == "adopt":
        print(adopt(args.source, args.name, args.seed))
    else:
        for seed in args.seeds:
            print(layout(args.root, seed, args.crowd), flush=True)


if __name__ == "__main__":
    main()
