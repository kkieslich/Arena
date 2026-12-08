"""Movable-object classification, white-cane wall-shoreline clearance, and joint station + movable-object search (`flowedit/infra`)."""

from __future__ import annotations

import copy
import enum
import fnmatch
import hashlib
import itertools
import json
import math
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs

from . import clearance, place, walkway
from . import generate as gen
from . import infra as IN
from .edit import EditType, Site, apply, save, world_object, write_costmap
from .search import (
    CONFLICT_BAND_M,
    DISTINCT_M,
    JOINT_TOP,
    ROBOT_SPEED_MPS,
    TRAVEL_SLACK,
    Occupancy,
    Scored,
    Search,
    exposure_of,
    joint,
    joint_exposure,
    robot_only,
    travel_cap,
)

if TYPE_CHECKING:
    import numpy as np
    import shapely
    from shapely.geometry.base import BaseGeometry

    from .clearance import BaseFlow, Gap
    from .place import Layout
    from .walkway import Narrowing

Point = tuple[float, float]

SHORELINE_BAND_M = 1.2
SHORELINE_BUFFER_M = 0.35
MAX_FLOOR_Z_M = 0.25
MIN_FLOOR_Z_M = -0.15
MAX_MOVABLE_SPAN_M = 4.5
MAX_MOVABLE_AREA_M2 = 6.0
MAX_MOVABLE_HEIGHT_M = 2.8
MAX_RELOCATION_M = 15.0
DEFAULT_MAX_RELOCATIONS = 3
PIXEL_CLEAR_REACH = 1.5


class MovableCategory(enum.StrEnum):
    """Semantic mobility class of a world or 3DGS object."""

    FIXED_ARCHITECTURE = "fixed_architecture"
    MOVABLE_FURNITURE = "movable_furniture"
    MOVABLE_AMENITY = "movable_amenity"
    MOVABLE_SIGNAGE = "movable_signage"

    @property
    def is_movable(self) -> bool:
        return self is not MovableCategory.FIXED_ARCHITECTURE


MOVABLE_CATEGORIES = (
    MovableCategory.MOVABLE_FURNITURE,
    MovableCategory.MOVABLE_AMENITY,
    MovableCategory.MOVABLE_SIGNAGE,
)


class SearchMode(enum.StrEnum):
    """INFRA layout search mode: stations only (default) or joint station + movable-object relocation."""

    STATIONS_ONLY = "stations_only"
    JOINT = "joint"


_FIXED_MOUNTS = frozenset({"ceiling", "wall"})
_FIXED_KINDS = frozenset({"structure", "sanitary", "counter", "curtain", "lamp", "mirror", "bed"})
_SIGNAGE_KINDS = frozenset({"sign"})
_AMENITY_KINDS = frozenset({"bin", "dispenser", "plant", "barrier", "box", "container"})
_FURNITURE_KINDS = frozenset({"bench", "chair", "sofa", "stool", "table", "desk", "cart"})

_FIXED_WORDS = frozenset(
    {
        "wall",
        "pillar",
        "column",
        "door",
        "doorway",
        "gate",
        "turnstile",
        "stair",
        "stairs",
        "staircase",
        "escalator",
        "ramp",
        "elevator",
        "lift",
        "outlet",
        "poweroutlet",
        "socket",
        "hydrant",
        "firehydrant",
        "hosecabinet",
        "sink",
        "toilet",
        "washbasin",
        "urinal",
        "receptiondesk",
        "counter",
        "partition",
        "scan",
        "linkscan",
        "ceiling",
        "beam",
        "duct",
        "railing",
        "balustrade",
        "operatingtable",
        "surgicaltable",
        "patientbed",
    }
)
_SIGNAGE_WORDS = frozenset(
    {
        "sign",
        "signage",
        "signboard",
        "wayfinding",
        "poster",
        "posterstand",
        "infoboard",
        "displayboard",
        "kiosk",
        "aframe",
        "placard",
        "banner",
        "bannerstand",
        "noticeboard",
        "standee",
    }
)
_AMENITY_WORDS = frozenset(
    {
        "bin",
        "trash",
        "trashcan",
        "trashbin",
        "wastebasket",
        "dustbin",
        "garbage",
        "recycle",
        "recycling",
        "dispenser",
        "watercooler",
        "waterdispenser",
        "fountain",
        "vending",
        "vendingmachine",
        "drinksmachine",
        "locker",
        "parcellocker",
        "plant",
        "planter",
        "flowerpot",
        "sanitizer",
        "stanchion",
    }
)
_FURNITURE_WORDS = frozenset(
    {
        "bench",
        "chair",
        "armchair",
        "seat",
        "sofa",
        "couch",
        "stool",
        "ottoman",
        "table",
        "sidetable",
        "coffeetable",
        "desk",
        "workstation",
        "cart",
        "trolley",
    }
)


@attrs.frozen(eq=False)
class ClassifiedObject:
    """One world/3DGS object classified into fixed architecture vs movable corridor categories."""

    name: str
    model: str
    level: str
    category: MovableCategory
    why: str
    x: float
    y: float
    z: float
    yaw: float
    home_zone: str | None
    footprint: shapely.Polygon | None = None
    local_footprint: shapely.Polygon | None = None
    front_angle: float = 0.0
    tags: tuple[str, ...] = ()
    label: str = ""

    @property
    def is_movable(self) -> bool:
        return self.category.is_movable and self.home_zone is not None and self.footprint is not None and self.local_footprint is not None


@attrs.frozen
class ShorelineScore:
    """White-cane wall-shoreline protrusion and `long_cane` deflection exposure of an object footprint."""

    band_area_m2: float
    protrusion_m: float
    cane_people: float
    cane_exposure_s_h: float

    @property
    def obstructs_shoreline(self) -> bool:
        return self.band_area_m2 > 1e-4


@attrs.frozen(eq=False)
class MovableCandidateSpot:
    """A room-retained, `#147`-checked candidate relocation pose for one movable object."""

    object_name: str
    model: str
    category: MovableCategory
    level: str
    zone: str
    piece: int
    step: int
    x: float
    y: float
    z: float
    yaw: float
    footprint: shapely.Polygon
    shoreline: ShorelineScore
    clearance_gaps: tuple[Gap, ...] = ()
    narrowings: tuple[Narrowing, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.problems


@attrs.frozen(eq=False)
class ObjectRelocation:
    """A chosen relocation of one movable world/3DGS object within its retained room/zone."""

    name: str
    model: str
    category: MovableCategory
    level: str
    zone: str
    from_x: float
    from_y: float
    from_yaw: float
    to_x: float
    to_y: float
    to_yaw: float
    z: float
    old_footprint: shapely.Polygon
    new_footprint: shapely.Polygon
    shoreline_before_s_h: float
    shoreline_after_s_h: float

    @property
    def distance_m(self) -> float:
        return math.hypot(self.to_x - self.from_x, self.to_y - self.from_y)

    @property
    def delta_shoreline_s_h(self) -> float:
        return self.shoreline_after_s_h - self.shoreline_before_s_h

    def record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "category": self.category.value,
            "level": self.level,
            "zone": self.zone,
            "from_pose": [round(self.from_x, 4), round(self.from_y, 4), round(self.from_yaw, 4)],
            "to_pose": [round(self.to_x, 4), round(self.to_y, 4), round(self.to_yaw, 4)],
            "z": round(self.z, 4),
            "distance_m": round(self.distance_m, 3),
            "shoreline_before_s_h": round(self.shoreline_before_s_h, 4),
            "shoreline_after_s_h": round(self.shoreline_after_s_h, 4),
            "delta_shoreline_s_h": round(self.delta_shoreline_s_h, 4),
        }


@attrs.frozen(eq=False)
class JointScored:
    """A joint station + movable-object layout ranked by Step A group/shoreline exposure and optional Step B surrogate."""

    scored: Scored
    relocations: tuple[ObjectRelocation, ...]
    mode: SearchMode
    site_after: Site
    shoreline_before_s_h: float = 0.0
    shoreline_after_s_h: float = 0.0
    step_b_score: float | None = None

    @property
    def joint_id(self) -> str:
        if not self.relocations:
            return self.scored.layout_id
        payload = {
            "layout_id": self.scored.layout_id,
            "relocations": [[r.name, round(r.to_x, 3), round(r.to_y, 3), round(r.to_yaw, 4)] for r in sorted(self.relocations, key=lambda r: r.name)],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]

    @property
    def delta_shoreline_s_h(self) -> float:
        return self.shoreline_after_s_h - self.shoreline_before_s_h

    def record(self) -> dict[str, Any]:
        rec = self.scored.record()
        rec["joint_id"] = self.joint_id
        rec["mode"] = self.mode.value
        rec["relocations"] = [r.record() for r in self.relocations]
        rec["shoreline_before_s_h"] = round(self.shoreline_before_s_h, 4)
        rec["shoreline_after_s_h"] = round(self.shoreline_after_s_h, 4)
        rec["delta_shoreline_s_h"] = round(self.delta_shoreline_s_h, 4)
        if self.step_b_score is not None:
            rec["step_b_score"] = round(self.step_b_score, 4)
        return rec


SurrogateFn = Callable[[Site, "Layout", tuple[ObjectRelocation, ...]], Any]


def tokenize_open_vocab(*texts: str) -> list[str]:
    """Extract lowercase whole words and adjacent bigrams from CamelCase, paths, and free-text 3DGS labels."""
    out: list[str] = []
    for text in texts:
        if not text:
            continue
        leaf = text.rsplit("/", 1)[-1] if "/" in text and " " not in text else text
        words = [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", leaf)]
        out.extend(words)
        out.extend(a + b for a, b in zip(words, words[1:], strict=False))
    return out


def classify_by_semantics(
    model: str,
    *,
    name: str = "",
    tags: Sequence[str] | None = None,
    label: str = "",
    desc: str = "",
) -> tuple[MovableCategory, str]:
    """Classify an asset/3DGS entity from ASA semantic tags (`kind::`, `mount::`) and open-vocabulary text."""
    from arena_assets.semantic import parse_tags

    parsed = parse_tags([str(t) for t in (tags or ())])
    for mount_val in parsed.get("mount", ()):
        if mount_val in _FIXED_MOUNTS:
            return MovableCategory.FIXED_ARCHITECTURE, f"mount::{mount_val}"

    tokens = set(tokenize_open_vocab(label, desc, model, name))
    # Explicit architectural tokens in open-vocabulary labels or names take priority over generic tags
    label_tokens = set(tokenize_open_vocab(label, name))
    if arch_hit := sorted(label_tokens & _FIXED_WORDS):
        return MovableCategory.FIXED_ARCHITECTURE, f"vocab:{arch_hit[0]}"

    for kind_val in parsed.get("kind", ()):
        if kind_val in _FIXED_KINDS:
            return MovableCategory.FIXED_ARCHITECTURE, f"kind::{kind_val}"
        if kind_val in _SIGNAGE_KINDS:
            return MovableCategory.MOVABLE_SIGNAGE, f"kind::{kind_val}"
        if kind_val in _AMENITY_KINDS:
            return MovableCategory.MOVABLE_AMENITY, f"kind::{kind_val}"
        if kind_val in _FURNITURE_KINDS:
            return MovableCategory.MOVABLE_FURNITURE, f"kind::{kind_val}"

    for vocab, category in (
        (_FIXED_WORDS, MovableCategory.FIXED_ARCHITECTURE),
        (_SIGNAGE_WORDS, MovableCategory.MOVABLE_SIGNAGE),
        (_AMENITY_WORDS, MovableCategory.MOVABLE_AMENITY),
        (_FURNITURE_WORDS, MovableCategory.MOVABLE_FURNITURE),
    ):
        matches = sorted((len(w), w) for w in (tokens & vocab))
        if matches:
            return category, f"vocab:{matches[-1][1]}"
    return MovableCategory.FIXED_ARCHITECTURE, "unmatched_conservative"


def _station_names() -> frozenset[str]:
    return frozenset(m for el in place.CATALOG.values() for m in el.members)


def _resolve_asset_metadata(site: Site, models: Sequence[str]) -> dict[str, tuple[tuple[str, ...], str, float | None]]:
    """Resolve `(tags, desc, height_m)` from `arena-assets` annotations where available."""
    from arena_simulation_setup.shared.entities import Obstacle
    from arena_simulation_setup.tree import Identifier
    from arena_simulation_setup.tree.World.view import WorldView, world_assets

    out: dict[str, tuple[tuple[str, ...], str, float | None]] = {}
    with world_assets(WorldView(site.root), site.world):
        for model in sorted(set(models)):
            if not model:
                continue
            try:
                view = Identifier._run_sync(Obstacle.parse({"name": "probe", "model": model, "pose": [0.0, 0.0, 0.0]}).model.resolve())
                ann = view.annotation or {}
                tags = tuple(str(t) for t in (ann.get("tags") or ()))
                desc = str(ann.get("desc") or "")
                height_raw = ann.get("height")
                bb = ann.get("bounding_box")
                if height_raw is not None:
                    height: float | None = float(height_raw)
                elif isinstance(bb, (list, tuple)) and len(bb) >= 3 and isinstance(bb[2], (list, tuple)) and len(bb[2]) == 2:
                    height = float(bb[2][1]) - float(bb[2][0])
                else:
                    height = None
                out[model] = (tags, desc, height)
            except Exception:  # noqa: BLE001 - offline/3DGS models fall back to open-vocabulary + footprint checks
                out[model] = ((), "", None)
    return out


def _home_zone(shapes: Mapping[str, shapely.Polygon], x: float, y: float, footprint: shapely.Polygon | None) -> str | None:
    import shapely

    pt = shapely.Point(x, y)
    for zname, poly in shapes.items():
        if poly.covers(pt):
            return zname
    if footprint is not None:
        overlaps = [(poly.intersection(footprint).area, zname) for zname, poly in shapes.items() if poly.intersects(footprint)]
        if overlaps:
            best_area, best_zone = max(overlaps)
            if best_area > 1e-4:
                return best_zone
    return None


def classify_site(
    site: Site,
    *,
    level_id: str | None = None,
    tags_by_model: Mapping[str, Sequence[str]] | None = None,
    labels_by_object: Mapping[str, str] | None = None,
    local_footprints: Mapping[str, shapely.Polygon] | None = None,
    heights_by_model: Mapping[str, float] | None = None,
    exclude_zones: Sequence[str] = (),
) -> list[ClassifiedObject]:
    """Classify all world/3DGS objects on `site` (or one `level_id`) into `fixed_architecture` vs movable categories."""
    from arena_simulation_setup.tree.World.write import short_identifier
    from arena_simulation_setup.utils.face import front_angle as annotated_front

    levels = [level_id] if level_id is not None else list(site.world.levels)
    station_members = _station_names()
    all_models: list[str] = []
    for lid in levels:
        for o in site.world.levels[lid].objects:
            raw_m = short_identifier(o.model)
            m_str = str(raw_m[0] if isinstance(raw_m, list) else raw_m)
            if m_str:
                all_models.append(m_str)
    place.resolve_models(site, sorted(set(all_models)))
    meta = _resolve_asset_metadata(site, all_models) if tags_by_model is None else {}

    out: list[ClassifiedObject] = []
    for lid in levels:
        lv = site.world.levels[lid]
        shapes = {z.name: z.shape() for z in lv.zones if len(z.polygon) >= 3}
        for o in lv.objects:
            raw_m = short_identifier(o.model)
            model = str(raw_m[0] if isinstance(raw_m, list) else raw_m)
            x = float(o.pose.position.x)
            y = float(o.pose.position.y)
            z = float(o.pose.position.z)
            _, _, yaw = o.pose.orientation.to_euler()
            yaw = float(yaw)
            tags = tuple(str(t) for t in tags_by_model[model]) if (tags_by_model is not None and model in tags_by_model) else meta.get(model, ((), "", None))[0]
            desc = meta.get(model, ((), "", None))[1]
            height_m = float(heights_by_model[model]) if (heights_by_model is not None and model in heights_by_model) else meta.get(model, ((), "", None))[2]
            label = str((labels_by_object or {}).get(o.name, ""))

            local_fp: shapely.Polygon | None = None
            if local_footprints is not None and model in local_footprints:
                local_fp = local_footprints[model]
            elif local_footprints is not None and o.name in local_footprints:
                local_fp = local_footprints[o.name]
            elif model:
                resolved = gen._FOOTPRINTS.get((site.root, model))
                if resolved is not None:
                    local_fp = resolved
                elif (site.root, model) in gen._UNRESOLVED:
                    local_fp = gen.footprint(site.root, model, 0.0, 0.0, 0.0)

            world_fp = place._placed(local_fp, x, y, yaw) if local_fp is not None else None
            zone = _home_zone(shapes, x, y, world_fp)
            if zone is not None and any(fnmatch.fnmatchcase(zone, pat) for pat in exclude_zones):
                zone = None

            face_str = gen._FACES.get((site.root, model))
            front = annotated_front(face_str)
            front_rad = float(front) if front is not None else 0.0

            if o.name in station_members or fnmatch.fnmatchcase(o.name, "locker_*") or o.charge_power_w is not None or o.dock is not None:
                cat, why = MovableCategory.FIXED_ARCHITECTURE, "station_element"
            elif z > MAX_FLOOR_Z_M or z < MIN_FLOOR_Z_M:
                cat, why = MovableCategory.FIXED_ARCHITECTURE, f"elevation_z:{z:.2f}"
            elif local_fp is None or world_fp is None:
                cat, why = MovableCategory.FIXED_ARCHITECTURE, "no_footprint"
            else:
                bx0, by0, bx1, by1 = local_fp.bounds
                span = max(bx1 - bx0, by1 - by0)
                if span > MAX_MOVABLE_SPAN_M or local_fp.area > MAX_MOVABLE_AREA_M2 or (height_m is not None and height_m > MAX_MOVABLE_HEIGHT_M):
                    cat, why = MovableCategory.FIXED_ARCHITECTURE, f"oversized_bbox:{span:.2f}m"
                else:
                    cat, why = classify_by_semantics(model, name=o.name, tags=tags, label=label, desc=desc)

            out.append(
                ClassifiedObject(
                    name=o.name,
                    model=model,
                    level=lid,
                    category=cat,
                    why=why,
                    x=x,
                    y=y,
                    z=z,
                    yaw=yaw,
                    home_zone=zone,
                    footprint=world_fp,
                    local_footprint=local_fp,
                    front_angle=front_rad,
                    tags=tags,
                    label=label,
                )
            )
    return out


def shoreline_band(site: Site, level_id: str, band_m: float = SHORELINE_BAND_M) -> BaseGeometry:
    """The continuous wall-shoreline guidance band (`0` to `band_m` off level walls on walkable floor)."""
    import shapely

    lv = site.world.levels[level_id]
    shapes = [z.shape().buffer(0) for z in lv.zones if len(z.polygon) >= 3]
    if not shapes:
        return shapely.Polygon()
    floor = shapely.union_all(shapes)
    lines = [shapely.LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in lv.all_walls]
    if not lines:
        return shapely.Polygon()
    walls = shapely.union_all(lines)
    return walls.buffer(band_m).difference(walls.buffer(gen.WALL_GAP_M * 0.5)).intersection(floor)


def shoreline_exposure(
    site: Site,
    level_id: str,
    footprint: shapely.Polygon,
    *,
    long_cane: Occupancy | None = None,
    base_flow: BaseFlow | None = None,
    band_m: float = SHORELINE_BAND_M,
    shore_geom: BaseGeometry | None = None,
) -> ShorelineScore:
    """Measure white-cane wall-shoreline protrusion and `long_cane` deflection exposure (s/h per member) for `footprint`."""
    import numpy as np
    import shapely

    band = shore_geom if shore_geom is not None else shoreline_band(site, level_id, band_m)
    overlap = shapely.intersection(footprint, band)
    band_area = float(shapely.area(overlap))
    lv = site.world.levels[level_id]
    lines = [shapely.LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in lv.all_walls]
    protrusion = 0.0
    if lines and band_area > 0.0:
        nearest_wall = min(lines, key=lambda ln: float(shapely.distance(ln, footprint)))
        coords = shapely.get_coordinates(footprint)
        dists = [float(shapely.distance(nearest_wall, shapely.Point(float(px), float(py)))) for px, py in coords]
        if min(dists) <= band_m:
            protrusion = min(band_m, max(dists))

    sweep_zone = shapely.intersection(footprint.buffer(SHORELINE_BUFFER_M), band)
    if shapely.is_empty(sweep_zone):
        return ShorelineScore(band_area_m2=band_area, protrusion_m=protrusion, cane_people=0.0, cane_exposure_s_h=0.0)

    if long_cane is not None and long_cane.present > 0.0:
        people = long_cane.people(sweep_zone)
        exposure_s_h = 3600.0 * people / long_cane.present
        return ShorelineScore(band_area_m2=band_area, protrusion_m=protrusion, cane_people=people, cane_exposure_s_h=exposure_s_h)

    if base_flow is not None:
        total_ped_s = float(np.sum(base_flow.time))
        if total_ped_s > 0.0:
            occ = Occupancy(base_flow.x0, base_flow.y0, base_flow.cell, np.sum(base_flow.time, axis=2) / (base_flow.seconds * base_flow.cell * base_flow.cell))
            people = occ.people(sweep_zone)
            exposure_s_h = 3600.0 * people / max(occ.present, 1e-9)
            return ShorelineScore(band_area_m2=band_area, protrusion_m=protrusion, cane_people=people, cane_exposure_s_h=exposure_s_h)

    return ShorelineScore(band_area_m2=band_area, protrusion_m=protrusion, cane_people=band_area, cane_exposure_s_h=band_area * 10.0)


def _site_without_object(site: Site, obj_name: str) -> Site:
    target = f"obj:{obj_name}"
    if target in site.graph.entities:
        return apply(site, EditType.REMOVE, target)
    return site


def candidate_relocations(
    site: Site,
    obj: ClassifiedObject,
    *,
    facts: place.SiteFacts | None = None,
    keep_out: Sequence[BaseGeometry] = (),
    long_cane: Occupancy | None = None,
    step_m: float = place.STEP_M,
    max_relocation_m: float = MAX_RELOCATION_M,
    band_m: float = SHORELINE_BAND_M,
) -> list[MovableCandidateSpot]:
    """Generate room-retained, wall-backed candidate relocations for `obj` checked against `#147` (`1.8 m` / `0.9 m`) and shoreline clearance."""
    import shapely

    if not obj.is_movable or obj.home_zone is None or obj.local_footprint is None or obj.footprint is None:
        return []
    reduced = _site_without_object(site, obj.name)
    ctx = place._context(reduced, obj.level, place._layout_objects(reduced))
    if obj.home_zone not in ctx.shapes:
        return []
    zone_poly = ctx.shapes[obj.home_zone]
    shore = shoreline_band(reduced, obj.level, band_m)
    blocked = shapely.union_all(keep_out) if keep_out else None

    local_turned = place._turned(list(obj.local_footprint.exterior.coords), obj.front_angle)
    ys = shapely.get_coordinates(local_turned)[:, 1]
    span = max(0.2, float(ys.max() - ys.min()))

    base_flow = facts.base_flow if facts is not None else None
    walkers = facts.walkers if facts is not None else None
    obs = place.clearance_obstacles(reduced, obj.level)
    w_floor = place.walker_floor(reduced, obj.level) if walkers is not None and walkers.flows else None
    w_routes = place.crowd_routes(reduced, obj.level, walkers) if (w_floor is not None and walkers is not None and walkers.flows) else None

    candidates: list[MovableCandidateSpot] = []
    for piece_idx, piece in enumerate(gen.wall_pieces(zone_poly, ctx.wall_segments)):
        length = piece.line.length
        if length + 1e-9 < span:
            continue
        (ax, ay), (bx, by) = piece.line.coords[0], piece.line.coords[-1]
        ux, uy = (bx - ax) / length, (by - ay) / length
        frame = place._Frame((ax, ay), (ux, uy), piece.normal)
        count = math.floor((length - span) / step_m + 1e-9) + 1
        first = span / 2.0 + (length - span - (count - 1) * step_m) / 2.0
        for step_idx in range(count):
            along = first + step_idx * step_m
            ((x, y, yaw, backed),) = place._members(piece, frame, obj.local_footprint, obj.front_angle, along, 1, 0.0)
            dist = math.hypot(x - obj.x, y - obj.y)
            if dist > max_relocation_m + 1e-6 or dist < 0.25:
                continue
            fp = place._placed(obj.local_footprint, x, y, yaw)
            problems: list[str] = []
            if not backed:
                problems.append("against_wall")
            if not zone_poly.buffer(1e-2).covers(fp) or not ctx.floor_inner.buffer(1e-2).covers(fp):
                problems.append("zone_retention")
            if place._overlaps(fp, ctx.walls) or place._overlaps(fp, ctx.doors) or place._overlaps(fp, ctx.lifts):
                problems.append("door_or_wall_overlap")
            if place._overlaps(fp.buffer(gen.MARGIN_M), ctx.obstacle_union):
                problems.append("obstacle_overlap")
            if blocked is not None and place._overlaps(fp.buffer(0.1), blocked):
                problems.append("keep_out")

            gaps: tuple[Gap, ...] = ()
            narrowings: tuple[Narrowing, ...] = ()
            if not problems:
                found_gaps = clearance.gaps([clearance.Piece(obj.name, fp, intermittent=False)], obs, base_flow, only={obj.name})
                gaps = tuple(found_gaps)
                if gaps:
                    problems.append("clearance_147")
                if w_floor is not None and w_routes is not None:
                    found_narrow = walkway.narrowings(w_floor, w_routes, [walkway.Occupied(obj.name, fp)], [])
                    narrowings = tuple(found_narrow)
                    if narrowings:
                        problems.append("walkway_width_147")

            s_score = shoreline_exposure(reduced, obj.level, fp, long_cane=long_cane, base_flow=base_flow, band_m=band_m, shore_geom=shore)
            candidates.append(
                MovableCandidateSpot(
                    object_name=obj.name,
                    model=obj.model,
                    category=obj.category,
                    level=obj.level,
                    zone=obj.home_zone,
                    piece=piece_idx,
                    step=step_idx,
                    x=x,
                    y=y,
                    z=obj.z,
                    yaw=yaw,
                    footprint=fp,
                    shoreline=s_score,
                    clearance_gaps=gaps,
                    narrowings=narrowings,
                    problems=tuple(problems),
                )
            )
    return candidates


def apply_relocations(site: Site, relocations: Sequence[ObjectRelocation]) -> Site:
    """Return a new in-memory `Site` with every movable object in `relocations` moved to its target pose."""
    out = site
    for rel in relocations:
        out = apply(out, EditType.MOVE, f"obj:{rel.name}", {"x": rel.to_x, "y": rel.to_y, "yaw": rel.to_yaw, "level": rel.level})
    return out


def _evaluate_step_b(
    surrogate: SurrogateFn,
    site_after: Site,
    search_space: Search,
    candidate_index: int,
    relocations: tuple[ObjectRelocation, ...],
    *,
    groups: Mapping[str, Occupancy] | None,
    rate_per_h: float,
    band_m: float,
    speed_mps: float,
    shore_geom: BaseGeometry,
) -> tuple[float, dict[str, float] | None]:
    """Evaluate the Step B `FlowNet v3` surrogate hook (accepting a `(H, W, 9)` flow tensor, mapping, or scalar delta)."""
    import numpy as np

    layout = search_space.layout(candidate_index)
    result = surrogate(site_after, layout, relocations)
    if result is None:
        return 0.0, None
    if isinstance(result, (int, float)):
        return float(result), None

    tensor: np.ndarray | None = None
    x0 = 0.0
    y0 = 0.0
    cell_m = 0.5
    seconds = 300.0
    extra_penalty = 0.0
    if isinstance(result, Mapping):
        if "penalty" in result or "score" in result:
            extra_penalty = float(result.get("penalty", result.get("score", 0.0)))
        raw_t = result.get("flow_tensor", result.get("time"))
        if raw_t is not None:
            tensor = np.asarray(raw_t, dtype=float)
            ref_occ = next(iter(groups.values())) if groups else None
            x0 = float(result.get("x0", ref_occ.x0 if ref_occ is not None else 0.0))
            y0 = float(result.get("y0", ref_occ.y0 if ref_occ is not None else 0.0))
            cell_m = float(result.get("cell", result.get("cell_m", ref_occ.cell_m if ref_occ is not None else 0.5)))
            seconds = float(result.get("seconds", 300.0))
    else:
        arr = np.asarray(result, dtype=float)
        if arr.ndim == 3:
            tensor = arr
            ref_occ = next(iter(groups.values())) if groups else None
            if ref_occ is not None:
                x0, y0, cell_m = ref_occ.x0, ref_occ.y0, ref_occ.cell_m

    if tensor is None:
        return extra_penalty, None

    total_density = np.sum(tensor, axis=2) / max(seconds * cell_m * cell_m, 1e-9)
    if groups:
        base_sum = sum(g.present for g in groups.values()) or 1.0
        sur_groups = {gname: Occupancy(x0, y0, cell_m, total_density * (gocc.present / base_sum)) for gname, gocc in groups.items() if gocc.present > 0.0}
    else:
        sur_groups = {"all": Occupancy(x0, y0, cell_m, total_density)}

    if not any(o.present > 0.0 for o in sur_groups.values()):
        return extra_penalty, None
    exp_map, _ = exposure_of(search_space, sur_groups, candidate_index, rate_per_h=rate_per_h, band_m=band_m, speed_mps=speed_mps)
    if "long_cane" in sur_groups:
        cane_s = sum(shoreline_exposure(site_after, r.level, r.new_footprint, long_cane=sur_groups["long_cane"], shore_geom=shore_geom).cane_exposure_s_h for r in relocations)
        exp_map["long_cane"] = exp_map.get("long_cane", 0.0) + cane_s
    return max(exp_map.values()) + extra_penalty, exp_map


def joint_movable_search(
    site: Site,
    groups: Mapping[str, Occupancy] | None = None,
    *,
    occupancy: Occupancy | None = None,
    mode: SearchMode | str = SearchMode.STATIONS_ONLY,
    rate_per_h: float = 12.0,
    top: int = JOINT_TOP,
    band_m: float = CONFLICT_BAND_M,
    distinct_m: float = DISTINCT_M,
    travel_slack: float = TRAVEL_SLACK,
    speed_mps: float = ROBOT_SPEED_MPS,
    max_relocations: int = DEFAULT_MAX_RELOCATIONS,
    max_plans: int = 8,
    step_m: float = place.STEP_M,
    max_relocation_m: float = MAX_RELOCATION_M,
    shoreline_band_m: float = SHORELINE_BAND_M,
    tags_by_model: Mapping[str, Sequence[str]] | None = None,
    labels_by_object: Mapping[str, str] | None = None,
    local_footprints: Mapping[str, shapely.Polygon] | None = None,
    surrogate: SurrogateFn | None = None,
    **search_kwargs: Any,
) -> list[JointScored]:
    """Search robot-station placements alone (`mode='stations_only'`) or jointly with movable-object relocations (`mode='joint'`)."""
    search_mode = SearchMode(mode)
    effective_groups = dict(groups) if groups is not None else ({"all": occupancy} if occupancy is not None else None)

    if search_mode is SearchMode.STATIONS_ONLY:
        base_search = Search(site, **search_kwargs)
        rob = robot_only(base_search)
        cap = travel_cap(rob, travel_slack)
        if effective_groups is not None:
            picks = joint_exposure(
                base_search,
                effective_groups,
                rate_per_h=rate_per_h,
                top=top,
                band_m=band_m,
                distinct_m=distinct_m,
                max_travel_m=cap,
                speed_mps=speed_mps,
            )
        elif occupancy is not None:
            picks = joint(base_search, occupancy, top=top, max_travel_m=cap)
        else:
            picks = [rob]
        return [JointScored(scored=s, relocations=(), mode=search_mode, site_after=site) for s in picks]

    exclude_zones = tuple(search_kwargs.get("exclude", place.EXCLUDED_ZONES))
    facts: place.SiteFacts | None = search_kwargs.get("facts")
    keep_out_geoms = tuple(search_kwargs.get("keep_out", ()))
    long_cane_occ = effective_groups.get("long_cane") if effective_groups is not None else None
    base_flow = facts.base_flow if facts is not None else None

    classified = classify_site(
        site,
        tags_by_model=tags_by_model,
        labels_by_object=labels_by_object,
        local_footprints=local_footprints,
        exclude_zones=exclude_zones,
    )
    movables = [c for c in classified if c.is_movable]
    shore_by_level = {lid: shoreline_band(site, lid, shoreline_band_m) for lid in site.world.levels}
    before_scores: dict[str, ShorelineScore] = {}
    for c in movables:
        assert c.footprint is not None
        before_scores[c.name] = shoreline_exposure(
            site,
            c.level,
            c.footprint,
            long_cane=long_cane_occ,
            base_flow=base_flow,
            band_m=shoreline_band_m,
            shore_geom=shore_by_level[c.level],
        )
    total_shoreline_before = sum(sc.cane_exposure_s_h for sc in before_scores.values())

    best_per_obj: list[ObjectRelocation] = []
    for c in sorted(movables, key=lambda item: (-before_scores[item.name].cane_exposure_s_h, item.name)):
        assert c.footprint is not None
        valid_spots = [
            sp
            for sp in candidate_relocations(
                site,
                c,
                facts=facts,
                keep_out=keep_out_geoms,
                long_cane=long_cane_occ,
                step_m=step_m,
                max_relocation_m=max_relocation_m,
                band_m=shoreline_band_m,
            )
            if sp.valid
        ]
        if not valid_spots:
            continue
        valid_spots.sort(key=lambda sp: (round(sp.shoreline.cane_exposure_s_h, 6), round(sp.shoreline.band_area_m2, 6), math.hypot(sp.x - c.x, sp.y - c.y)))
        chosen_spot = valid_spots[0]
        if chosen_spot.shoreline.cane_exposure_s_h <= before_scores[c.name].cane_exposure_s_h + 1e-6:
            best_per_obj.append(
                ObjectRelocation(
                    name=c.name,
                    model=c.model,
                    category=c.category,
                    level=c.level,
                    zone=chosen_spot.zone,
                    from_x=c.x,
                    from_y=c.y,
                    from_yaw=c.yaw,
                    to_x=chosen_spot.x,
                    to_y=chosen_spot.y,
                    to_yaw=chosen_spot.yaw,
                    z=c.z,
                    old_footprint=c.footprint,
                    new_footprint=chosen_spot.footprint,
                    shoreline_before_s_h=before_scores[c.name].cane_exposure_s_h,
                    shoreline_after_s_h=chosen_spot.shoreline.cane_exposure_s_h,
                )
            )

    best_per_obj.sort(key=lambda r: (r.delta_shoreline_s_h, r.name))
    improving = [r for r in best_per_obj if r.delta_shoreline_s_h < -1e-6] or best_per_obj[:1]
    plans: list[tuple[ObjectRelocation, ...]] = [()]
    for r in improving[: max(1, max_plans - 2)]:
        plans.append((r,))
    if max_relocations >= 2 and len(improving) >= 2:
        combo: list[ObjectRelocation] = []
        for r in improving:
            if len(combo) >= max_relocations:
                break
            if all(not place._overlaps(r.new_footprint.buffer(gen.MARGIN_M), prev.new_footprint) for prev in combo):
                combo.append(r)
        if len(combo) >= 2:
            plans.append(tuple(combo))
    plans = plans[:max_plans]

    plan_spaces: list[tuple[tuple[ObjectRelocation, ...], Site, Search, float]] = []
    min_robot_travel = math.inf
    for rel_plan in plans:
        site_r = apply_relocations(site, rel_plan) if rel_plan else site
        kw = dict(search_kwargs)
        if rel_plan and "base" in kw:
            kw.pop("base")
        try:
            sp = Search(site_r, **kw)
            rob = robot_only(sp)
        except ValueError:
            continue
        if rob.travel_m < min_robot_travel:
            min_robot_travel = rob.travel_m
        moved_names = {r.name for r in rel_plan}
        after_shore = sum(r.shoreline_after_s_h for r in rel_plan) + sum(sc.cane_exposure_s_h for nm, sc in before_scores.items() if nm not in moved_names)
        plan_spaces.append((rel_plan, site_r, sp, after_shore))

    if not plan_spaces:
        raise ValueError("no valid joint station + movable-object layout found")

    global_cap = min_robot_travel * travel_slack
    all_candidates: list[JointScored] = []
    for rel_plan, site_r, sp, after_shore in plan_spaces:
        if effective_groups is not None:
            raw_picks = joint_exposure(
                sp,
                effective_groups,
                rate_per_h=rate_per_h,
                top=top,
                band_m=band_m,
                distinct_m=distinct_m,
                max_travel_m=global_cap,
                speed_mps=speed_mps,
            )
            if not raw_picks:
                raw_picks = joint_exposure(
                    sp,
                    effective_groups,
                    rate_per_h=rate_per_h,
                    top=top,
                    band_m=band_m,
                    distinct_m=distinct_m,
                    max_travel_m=None,
                    speed_mps=speed_mps,
                )
        else:
            raw_picks = [robot_only(sp)]

        for sc_item in raw_picks:
            exp_dict = dict(sc_item.exposure) if sc_item.exposure is not None else {}
            if "long_cane" in exp_dict:
                exp_dict["long_cane"] = exp_dict["long_cane"] + after_shore
            elif "all" in exp_dict:
                exp_dict["all"] = exp_dict["all"] + after_shore
            step_a = max(exp_dict.values()) if exp_dict else (sc_item.score + after_shore)
            step_b_val: float | None = None
            final_score = step_a
            if surrogate is not None:
                lvl = sp.loading.level
                sb_val, sb_exp = _evaluate_step_b(
                    surrogate,
                    site_r,
                    sp,
                    sc_item.index,
                    rel_plan,
                    groups=effective_groups,
                    rate_per_h=rate_per_h,
                    band_m=band_m,
                    speed_mps=speed_mps,
                    shore_geom=shore_by_level[lvl],
                )
                step_b_val = sb_val
                if sb_exp is not None:
                    exp_dict = sb_exp
                    final_score = sb_val
                else:
                    final_score = step_a + sb_val
            evolved = attrs.evolve(sc_item, score=final_score, exposure=exp_dict or sc_item.exposure)
            all_candidates.append(
                JointScored(
                    scored=evolved,
                    relocations=rel_plan,
                    mode=search_mode,
                    site_after=site_r,
                    shoreline_before_s_h=total_shoreline_before,
                    shoreline_after_s_h=after_shore,
                    step_b_score=step_b_val,
                )
            )

    all_candidates.sort(key=lambda js: (round(js.scored.score, 6), round(js.delta_shoreline_s_h, 6), round(js.scored.travel_m, 4), len(js.relocations), js.joint_id))
    seen_ids: set[str] = set()
    unique_out: list[JointScored] = []
    for js in all_candidates:
        if js.joint_id in seen_ids:
            continue
        seen_ids.add(js.joint_id)
        unique_out.append(js)
        if len(unique_out) >= top:
            break
    return unique_out


def relocation_takeover_objects(site: Site, relocations: Sequence[ObjectRelocation]) -> list[dict[str, Any]]:
    """Build `0d90ce6e` same-name scenario-object takeover entries that move relocated world objects in place."""
    out: list[dict[str, Any]] = []
    for rel in relocations:
        found = world_object(site.world, rel.name)
        entry: dict[str, Any] = {
            "name": rel.name,
            "model": rel.model,
            "pose": [round(rel.to_x, 4), round(rel.to_y, 4), round(rel.z, 4), 0.0, 0.0, round(rel.to_yaw, 4)],
        }
        if found is not None:
            w_obj = found[0].objects[found[1]]
            if w_obj.scale is not None and (w_obj.scale.x, w_obj.scale.y, w_obj.scale.z) != (1.0, 1.0, 1.0):
                entry["scale"] = [float(w_obj.scale.x), float(w_obj.scale.y), float(w_obj.scale.z)]
            if w_obj.humansim:
                entry["humansim"] = copy.deepcopy(dict(w_obj.humansim))
        out.append(entry)
    return out


def inject_relocations_into_scenario(scenario_doc: Mapping[str, Any], site: Site, relocations: Sequence[ObjectRelocation]) -> dict[str, Any]:
    """Return a copy of `scenario_doc` with `0d90ce6e` takeover object entries merged into `objects`."""
    doc = copy.deepcopy(dict(scenario_doc))
    if not relocations:
        return doc
    takeovers = relocation_takeover_objects(site, relocations)
    replaced_names = {t["name"] for t in takeovers}
    kept = [o for o in (doc.get("objects") or ()) if str((o or {}).get("name")) not in replaced_names]
    doc["objects"] = [*kept, *takeovers]
    return doc


def update_relocation_costmap(
    edited_site: Site,
    relocations: Sequence[ObjectRelocation],
    root: Path | None = None,
    *,
    resolution: float = 0.05,
    preserve_existing_map: bool = False,
) -> dict[str, Path]:
    """Clear old occupied pixels of relocated objects in `map/<level>.png` and stamp current obstacle footprints for Nav2."""
    import cv2
    import numpy as np
    import shapely
    import yaml

    from arena_simulation_setup.tree.World.view import WorldView

    out_root = Path(edited_site.root if root is None else root)
    if not preserve_existing_map:
        return write_costmap(edited_site, out_root, resolution=resolution)

    view = WorldView(out_root)
    map_dir = out_root / "map"
    by_level: dict[str, list[ObjectRelocation]] = {}
    for rel in relocations:
        by_level.setdefault(rel.level, []).append(rel)

    written: dict[str, Path] = {}
    for lid in edited_site.world.levels:
        yaml_path = view.map_yaml(lid)
        if not yaml_path.is_file():
            alt = map_dir / "map.yaml"
            if alt.is_file():
                yaml_path = alt
        png = map_dir / f"{lid}.png"
        rels = by_level.get(lid, [])
        if not png.is_file() or not yaml_path.is_file():
            written.update(write_costmap(edited_site, out_root, resolution=resolution))
            return written
        meta = yaml.safe_load(yaml_path.read_text()) or {}
        res = float(meta.get("resolution", resolution))
        origin = meta.get("origin") or [0.0, 0.0, 0.0]
        ox, oy = float(origin[0]), float(origin[1])
        negate = int(meta.get("negate", 0))
        free_thresh = float(meta.get("free_thresh", 0.196))
        occ_thresh = float(meta.get("occupied_thresh", 0.65))
        img = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if png.is_symlink() or png.stat().st_nlink > 1:
            png.unlink()
        grey = img if img.ndim == 2 else img[..., 0]
        h, w = grey.shape
        occ = grey.astype(float) / 255.0 if negate else (255.0 - grey.astype(float)) / 255.0
        lv = edited_site.world.levels[lid]
        wall_lines = [shapely.LineString([(seg.start.x, seg.start.y), (seg.end.x, seg.end.y)]) for seg in lv.all_walls]
        ctx = place._context(edited_site, lid, frozenset())
        active_obstacles = list(ctx.obstacles.values())
        kept_geoms: list[BaseGeometry] = [*wall_lines, *active_obstacles, *(r.new_footprint for r in rels)]
        kept_union = shapely.union_all(kept_geoms) if kept_geoms else None
        updated = img.copy()

        if rels:
            removed_union = shapely.union_all([r.old_footprint for r in rels])
            reach = PIXEL_CLEAR_REACH * res
            x0, y0, x1, y1 = removed_union.bounds
            pad = 0.5
            c0 = min(max(int(math.floor((x0 - pad - ox) / res)), 0), w - 1)
            c1 = min(max(int(math.floor((x1 + pad - ox) / res)), 0), w - 1)
            r0 = min(max(h - 1 - int(math.floor((y1 + pad - oy) / res)), 0), h - 1)
            r1 = min(max(h - 1 - int(math.floor((y0 - pad - oy) / res)), 0), h - 1)
            rows, cols = slice(r0, r1 + 1), slice(c0, c1 + 1)
            rr, cc = np.mgrid[rows, cols]
            xs = ox + (cc + 0.5) * res
            ys = oy + (h - 1 - rr + 0.5) * res
            pts = shapely.points(xs.ravel(), ys.ravel())
            near_old = shapely.dwithin(pts, removed_union, reach).reshape(rr.shape)
            if kept_union is not None:
                near_old &= ~shapely.dwithin(pts, kept_union, reach).reshape(rr.shape)
            win = occ[rows, cols]
            to_clear = near_old & (win > occ_thresh)
            free_mask = ~near_old & (win < free_thresh)
            if to_clear.any():
                patch = updated[rows, cols]
                if free_mask.any():
                    vals, counts = np.unique(patch[free_mask].reshape(-1, *patch.shape[2:]), axis=0, return_counts=True)
                    free_val = vals[int(np.argmax(counts))]
                else:
                    free_val = np.array(0 if negate else 254, dtype=updated.dtype)
                patch[to_clear] = free_val

        stamp_polys = [*active_obstacles, *(r.new_footprint for r in rels)]
        if stamp_polys:
            stamp_union = shapely.union_all(stamp_polys)
            sx0, sy0, sx1, sy1 = stamp_union.bounds
            sc0 = min(max(int(math.floor((sx0 - ox) / res)), 0), w - 1)
            sc1 = min(max(int(math.ceil((sx1 - ox) / res)), 0), w - 1)
            sr0 = min(max(h - 1 - int(math.ceil((sy1 - oy) / res)), 0), h - 1)
            sr1 = min(max(h - 1 - int(math.floor((sy0 - oy) / res)), 0), h - 1)
            srows, scols = slice(sr0, sr1 + 1), slice(sc0, sc1 + 1)
            srr, scc = np.mgrid[srows, scols]
            sxs = ox + (scc + 0.5) * res
            sys = oy + (h - 1 - srr + 0.5) * res
            spts = shapely.points(sxs.ravel(), sys.ravel())
            inside = shapely.covers(stamp_union, spts).reshape(srr.shape)
            occ_val = 255 if negate else 0
            updated[srows, scols][inside] = occ_val

        cv2.imwrite(str(png), updated)
        written[lid] = png
    return written


def joint_layout_name(site: Site, plan: JointScored) -> str:
    """World copy name `<site.key>__layout_<joint_id>` for a joint station + movable-object layout."""
    return f"{place.layout_prefix(site)}{plan.joint_id}"


def save_joint_layout(
    site: Site,
    plan: JointScored,
    scenario: Path | None = None,
    *,
    name: str | None = None,
    visitor_rate_per_h: float | None = None,
    check: bool = True,
    update_costmap: bool = True,
) -> Path:
    """Save a joint layout copy (`0d90ce6e` takeover scenario objects + moved world entities + updated Nav2 costmap)."""
    import yaml

    target_name = name or joint_layout_name(site, plan)
    prefix = place.layout_prefix(site)
    if not target_name.startswith(prefix) or target_name == prefix:
        raise ValueError(f"a layout copy of {site.key} is named {prefix}<suffix>, not {target_name!r}")

    IN._check_links(site, target_name)
    relocated_site = apply_relocations(site, plan.relocations) if plan.relocations else site
    edited = place.apply_layout(relocated_site, plan.scored.layout, check=check)
    fields = {f.name: getattr(edited, f.name) for f in attrs.fields(Site)}
    saved_path = save(place._NamedSite(**fields, world_name=target_name))

    if update_costmap:
        update_relocation_costmap(edited, plan.relocations, saved_path)

    if scenario is not None:
        scenario = Path(scenario)
        merged = IN.crowd(plan.scored.layout, scenario, visitor_rate_per_h)
        target_scen = saved_path / "scenarios" / scenario.name
        if target_scen.exists():
            shutil.rmtree(target_scen)
        shutil.copytree(scenario, target_scen, ignore=shutil.ignore_patterns(IN.VISITORS) if merged is not None else None)
        if merged is not None:
            doc, header = merged
        else:
            doc = yaml.safe_load((scenario / "scenario.yaml").read_text()) or {}
            header = f"joint layout {plan.joint_id}"
        if plan.relocations:
            doc = inject_relocations_into_scenario(doc, site, plan.relocations)
            header = f"{header}; {len(plan.relocations)} relocated movable object(s) via scenario takeover"
        if merged is not None or plan.relocations:
            lead = itertools.takewhile(lambda line: line.startswith("#") or not line.strip(), (scenario / "scenario.yaml").read_text().splitlines())
            comments = [line for line in lead if line.startswith("#")]
            (target_scen / "scenario.yaml").write_text("\n".join([f"{IN.MARKER}: {header}", *comments]) + "\n" + yaml.safe_dump(doc, sort_keys=False, width=10_000))

    if not IN.hardlinked(site.root, saved_path):
        raise ValueError(f"{saved_path}: the assets of {site.root} were copied, not hardlinked; save on the site's mount")
    return saved_path


__all__ = [
    "DEFAULT_MAX_RELOCATIONS",
    "MAX_FLOOR_Z_M",
    "MAX_MOVABLE_AREA_M2",
    "MAX_MOVABLE_HEIGHT_M",
    "MAX_MOVABLE_SPAN_M",
    "MAX_RELOCATION_M",
    "MOVABLE_CATEGORIES",
    "SHORELINE_BAND_M",
    "ClassifiedObject",
    "JointScored",
    "MovableCandidateSpot",
    "MovableCategory",
    "ObjectRelocation",
    "SearchMode",
    "ShorelineScore",
    "SurrogateFn",
    "apply_relocations",
    "candidate_relocations",
    "classify_by_semantics",
    "classify_site",
    "inject_relocations_into_scenario",
    "joint_layout_name",
    "joint_movable_search",
    "relocation_takeover_objects",
    "save_joint_layout",
    "shoreline_band",
    "shoreline_exposure",
    "tokenize_open_vocab",
    "update_relocation_costmap",
]
