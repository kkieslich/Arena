"""Movable objects of a site: which ones they are, where each may stand, how far it stands in a long-cane user's way, and
layouts that move them (`optimize` searches them)."""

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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs

from . import clearance, furnishing, place, walkway
from . import generate as gen
from . import infra as IN
from .edit import EditType, Site, apply_all, world_object, write_costmap
from .search import LOADING, PATH_SNAP_M, SEARCHED, Occupancy, Search

if TYPE_CHECKING:
    import shapely
    from shapely.geometry.base import BaseGeometry

    from arena_simulation_setup.metrics.navr_filter import NavrBase

    from .clearance import BaseFlow, Gap
    from .place import Layout, Spot
    from .walkway import Narrowing

Point = tuple[float, float]

SHORELINE_BAND_M = 1.2
SHORELINE_BUFFER_M = 0.35
MAX_FLOOR_Z_M = 0.25
MIN_FLOOR_Z_M = -0.15
MAX_SUPPORT_Z_M = 2.10
#: An object above the floor whose origin, its back, is this close to a wall hangs on it [m]
MAX_WALL_MOUNT_M = 0.10
MAX_MOVABLE_SPAN_M = 4.5
MAX_MOVABLE_AREA_M2 = 6.0
MAX_MOVABLE_HEIGHT_M = 2.8
MAX_MOVABLE_DESK_SPAN_M = 2.6
MAX_MOVABLE_DESK_AREA_M2 = 2.0
MAX_RIGID_CHILDREN = 4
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


_FIXED_MOUNTS = frozenset({"ceiling", "wall"})
_FIXED_KINDS = frozenset({"bed", "cookware", "curtain", "food", "lamp", "mirror", "safety", "sanitary", "shelf", "structure", "tableware"})
_SIGNAGE_KINDS = frozenset({"sign"})
_AMENITY_KINDS = frozenset({"bag", "barrier", "bin", "box", "container", "dispenser", "plant"})
_FURNITURE_KINDS = frozenset({"bench", "cart", "chair", "counter", "desk", "sofa", "stool"})
_AMBIGUOUS_KINDS = frozenset({"appliance", "cabinet", "decor", "equipment", "table"})
ASA_OBJECT_KINDS = _FIXED_KINDS | _SIGNAGE_KINDS | _AMENITY_KINDS | _FURNITURE_KINDS | _AMBIGUOUS_KINDS
_DESK_TOKENS = frozenset({"table", "desk", "workstation", "counter", "receptiondesk"})
_POWERED_KINDS = frozenset({"dispenser", "appliance"})
_POWERED_WORDS = frozenset(
    {
        "dispenser",
        "watercooler",
        "waterdispenser",
        "vending",
        "vendingmachine",
        "drinksmachine",
        "fountain",
        "coffeemachine",
        "kiosk",
        "touchscreen",
        "servicekiosk",
        "infokiosk",
        "locker",
        "parcellocker",
    }
)
_WALL_BACKED_DEMAND_CLASSES = frozenset({"fountain", "counter", "gathering_area"})

#: Safety equipment stands where the escape plan and its signs say, whatever its kind
_SAFETY_WORDS = frozenset(
    {
        "extinguisher",
        "fireextinguisher",
        "hydrant",
        "firehydrant",
        "firehose",
        "fireblanket",
        "firealarm",
        "alarm",
        "callpoint",
        "sprinkler",
        "smokedetector",
        "firstaid",
        "aed",
        "defibrillator",
        "exitsign",
        "emergencyexit",
        "emergencylight",
        "eyewash",
    }
)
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
        "hosecabinet",
        "sink",
        "toilet",
        "washbasin",
        "urinal",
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
        "examtable",
        "examinationtable",
        "patientbed",
    }
)
_EXTRA_SIGNAGE_WORDS = frozenset(
    {
        "sign",
        "signage",
        "signboard",
        "wayfinding",
        "poster",
        "posterstand",
        "infoboard",
        "displayboard",
        "aframe",
        "placard",
        "banner",
        "bannerstand",
        "noticeboard",
        "standee",
    }
)
_EXTRA_AMENITY_WORDS = frozenset(
    {
        "trash",
        "trashbin",
        "wastebasket",
        "dustbin",
        "garbage",
        "recycle",
        "recycling",
        "waterdispenser",
        "vending",
        "locker",
        "parcellocker",
        "planter",
        "flowerpot",
        "sanitizer",
        "stanchion",
        "ivstand",
        "ivpole",
        "vitalsignal",
        "vitalmonitor",
        "vitalstation",
        "biohazard",
        "mop",
        "scale",
        "weighingscale",
        "umbrella",
        "ashtray",
    }
)
_EXTRA_FURNITURE_WORDS = frozenset(
    {
        "table",
        "coffeetable",
        "trolley",
        "filecabinet",
        "pedestal",
        "drawer",
        "stand",
        "lectern",
        "podium",
    }
)


@attrs.frozen
class ChildRelocation:
    """Co-translated and co-rotated elevated prop bound rigidly to a supporting floor object."""

    name: str
    model: str
    from_x: float
    from_y: float
    from_yaw: float
    to_x: float
    to_y: float
    to_yaw: float
    z: float

    def record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "from_pose": [round(self.from_x, 4), round(self.from_y, 4), round(self.from_yaw, 4)],
            "to_pose": [round(self.to_x, 4), round(self.to_y, 4), round(self.to_yaw, 4)],
            "z": round(self.z, 4),
        }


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
    support_parent: str | None = None
    rigid_children: tuple[str, ...] = ()
    demand_class: str = "inert"
    humansim_block: Mapping[str, Any] | None = None
    powered: bool = False
    z_rel: float = 0.0
    #: The floor people need to use it and where they come to it, in its own frame (`furnishing`)
    use_local: BaseGeometry | None = None
    use_at: Point | None = None
    #: The object by itself, where it is part of a group or stands for one
    single: ClassifiedObject | None = None

    @property
    def needs_floor(self) -> bool:
        """Whether its users need floor beside it."""
        return self.has_demand or self.use_local is not None

    @property
    def has_demand(self) -> bool:
        return self.humansim_block is not None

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
    ped_floor_s_h: float = 0.0
    cable_run_m: float | None = None
    service_zone: BaseGeometry | None = None
    body_zone: BaseGeometry | None = None
    use_point: Point | None = None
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
    child_relocations: tuple[ChildRelocation, ...] = ()
    demand_class: str = "inert"

    @property
    def distance_m(self) -> float:
        return math.hypot(self.to_x - self.from_x, self.to_y - self.from_y)

    @property
    def delta_shoreline_s_h(self) -> float:
        return self.shoreline_after_s_h - self.shoreline_before_s_h

    def record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "name": self.name,
            "model": self.model,
            "category": self.category.value,
            "demand_class": self.demand_class,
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
        if self.child_relocations:
            rec["child_relocations"] = [c.record() for c in self.child_relocations]
        return rec


@attrs.frozen(eq=False)
class JointLayout:
    """A layout of the stations (`layout`) and the objects it moves (`relocations`)."""

    layout: Layout
    relocations: tuple[ObjectRelocation, ...] = ()

    @property
    def joint_id(self) -> str:
        """Short hash of the stations' spots and the moved objects' poses; the stations' own id when nothing moves."""
        return joint_id(self.layout.layout_id, self.relocations)

    def record(self) -> dict[str, Any]:
        own = {"layout_id": self.joint_id, "relocations": [r.record() for r in self.relocations]}
        return {**own, "stations_id": self.layout.layout_id} if self.relocations else own


def joint_id(layout_id: str, relocations: Sequence[ObjectRelocation]) -> str:
    """The id of the station layout `layout_id` together with `relocations`: `layout_id` itself without any."""
    if not relocations:
        return layout_id
    payload = {
        "layout_id": layout_id,
        # the poses as a record holds them (4 places), so a record read back has the id it was written with
        "relocations": [[r.name, round(round(r.to_x, 4), 3), round(round(r.to_y, 4), 3), round(r.to_yaw, 4)] for r in sorted(relocations, key=lambda r: r.name)],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]


def load_occupancy_auto(paths: Path | Sequence[Path], world: str, episode_s: float) -> tuple[dict[str, Occupancy] | None, Occupancy | None]:
    """Auto-detect `infra_occupancy.parquet` (`group` + `world`) vs `flow_cells.parquet` (`flow_world`) from schema."""
    import pandas as pd

    items = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not items:
        return None, None
    first = items[0]
    pq_file = first
    if first.is_dir():
        if (first / "infra_occupancy.parquet").is_file():
            pq_file = first / "infra_occupancy.parquet"
        elif (first / "flow_cells.parquet").is_file():
            pq_file = first / "flow_cells.parquet"
    cols = set(pd.read_parquet(pq_file).columns) if pq_file.is_file() else set()
    if {"group", "world"} <= cols:
        groups = Occupancy.from_group_cells(items if len(items) > 1 else items[0], world, episode_s)
        return groups, None
    occ = Occupancy.from_flow_cells(items[0], world, episode_s)
    return None, occ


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


def _parse_asa_tags(tags: Sequence[str] | None) -> dict[str, list[str]]:
    items = [str(t) for t in (tags or ())]
    try:
        from arena_assets.semantic import parse_tags

        return parse_tags(items)
    except ImportError:
        out: dict[str, list[str]] = {}
        for t in items:
            if "::" in t:
                k, v = t.split("::", 1)
                out.setdefault(k, []).append(v)
        return out


_FALLBACK_VOCAB_CACHE: tuple[frozenset[str], frozenset[str], frozenset[str]] | None = None


def _movable_vocab() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    global _FALLBACK_VOCAB_CACHE
    if _FALLBACK_VOCAB_CACHE is None:
        from . import prefill

        cls_table = prefill.load_classes()
        amenity_from_classes = {w for cname in ("fountain",) if cname in cls_table for w in cls_table[cname].words}
        inert_movable = {"bin", "trashcan", "box", "container", "plant", "mopset"}
        furniture_from_classes = {w for cname in ("counter", "desk", "chair", "gathering_area") if cname in cls_table for w in cls_table[cname].words}
        inert_furniture = {"cart", "sidetable", "wheelchair"}
        _FALLBACK_VOCAB_CACHE = (
            _EXTRA_SIGNAGE_WORDS,
            _EXTRA_AMENITY_WORDS | amenity_from_classes | (inert_movable & set(cls_table["inert"].words) if "inert" in cls_table else inert_movable),
            _EXTRA_FURNITURE_WORDS | furniture_from_classes | (inert_furniture & set(cls_table["inert"].words) if "inert" in cls_table else inert_furniture),
        )
    return _FALLBACK_VOCAB_CACHE


def resolve_demand_class(
    model: str,
    *,
    name: str = "",
    tags: Sequence[str] | None = None,
    label: str = "",
    desc: str = "",
    classes: Mapping[str, Any] | None = None,
    proposals: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, Mapping[str, Any] | None, bool]:
    """Resolve `(demand_class, humansim_block, powered)` via `flowedit/prefill.py` + `demand_classes.yaml` + ASA tags."""
    del name, desc
    from . import prefill

    cls_table = classes if classes is not None else prefill.load_classes()
    prop_table = proposals if proposals is not None else prefill.load_proposals()
    parsed = _parse_asa_tags(tags)
    kinds = parsed.get("kind", [])

    chosen: str | None = None
    entry = prop_table.get(model)
    if entry is None and "/" in model:
        entry = prop_table.get(model.rsplit("/", 1)[-1])
    if entry is not None and not prefill.proposed(entry) and str(entry.get("class")) in cls_table:
        chosen = str(entry["class"])
    if chosen is None:
        classed = prefill.classify(model, tags, cls_table)
        if classed is not None:
            chosen = classed[0]
    if chosen is None and label:
        by_lbl = prefill.by_name(label, cls_table)
        if by_lbl is not None:
            chosen = by_lbl[0]
    if chosen is None and entry is not None and prefill.proposed(entry) and str(entry.get("class")) in cls_table:
        chosen = str(entry["class"])

    cls_name = chosen if (chosen is not None and chosen in cls_table) else "inert"
    c_obj = cls_table.get(cls_name)
    block = dict(c_obj.block) if (c_obj is not None and c_obj.block is not None) else None
    power_tokens = set(prefill.name_words(model)) | set(tokenize_open_vocab(label))
    powered = cls_name == "fountain" or bool(set(kinds) & _POWERED_KINDS) or bool(power_tokens & _POWERED_WORDS)
    return cls_name, block, powered


def classify_by_semantics(
    model: str,
    *,
    name: str = "",
    tags: Sequence[str] | None = None,
    label: str = "",
    desc: str = "",
) -> tuple[MovableCategory, str]:
    """Classify an asset/3DGS entity from ASA semantic tags (`mount::`, all 31 `kind::` values) before model-word fallback."""
    del desc
    from . import prefill

    parsed = _parse_asa_tags(tags)
    for mount_val in parsed.get("mount", ()):
        if mount_val in _FIXED_MOUNTS:
            return MovableCategory.FIXED_ARCHITECTURE, f"mount::{mount_val}"

    model_tokens = set(prefill.name_words(model))
    label_tokens = set(tokenize_open_vocab(label))
    primary_tokens = model_tokens | label_tokens
    if safety := sorted(primary_tokens & _SAFETY_WORDS):
        return MovableCategory.FIXED_ARCHITECTURE, f"safety:{safety[0]}"

    for kind_val in parsed.get("kind", ()):
        if kind_val in _FIXED_KINDS:
            return MovableCategory.FIXED_ARCHITECTURE, f"kind::{kind_val}"
        if kind_val in _SIGNAGE_KINDS:
            return MovableCategory.MOVABLE_SIGNAGE, f"kind::{kind_val}"
        if kind_val in _AMENITY_KINDS:
            return MovableCategory.MOVABLE_AMENITY, f"kind::{kind_val}"
        if kind_val in _FURNITURE_KINDS:
            return MovableCategory.MOVABLE_FURNITURE, f"kind::{kind_val}"
        if kind_val == "table":
            if arch_table := sorted(model_tokens & _FIXED_WORDS):
                return MovableCategory.FIXED_ARCHITECTURE, f"vocab:{arch_table[0]}"
            return MovableCategory.MOVABLE_FURNITURE, "kind::table"

    if arch_hit := sorted(primary_tokens & _FIXED_WORDS):
        return MovableCategory.FIXED_ARCHITECTURE, f"vocab:{arch_hit[0]}"

    signage_words, amenity_words, furniture_words = _movable_vocab()
    for token_pool in (primary_tokens, set(prefill.name_words(name)) if name else set()):
        if not token_pool:
            continue
        for vocab, category in (
            (signage_words, MovableCategory.MOVABLE_SIGNAGE),
            (amenity_words, MovableCategory.MOVABLE_AMENITY),
            (furniture_words, MovableCategory.MOVABLE_FURNITURE),
        ):
            matches = sorted((len(w), w) for w in (token_pool & vocab))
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
            except Exception:  # noqa: BLE001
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
    """Classify all world/3DGS objects on `site` (or one `level_id`) and bind elevated tabletop props rigidly to floor parents."""
    import shapely

    from arena_simulation_setup.tree.World.write import short_identifier
    from arena_simulation_setup.utils.face import front_angle as annotated_front

    from . import prefill
    from .edit import DEMAND_VERBS, INERT
    from .read import read_graph

    levels = [level_id] if level_id is not None else list(site.world.levels)
    station_members = _station_names()
    demand_classes = prefill.load_classes()
    demand_proposals = dict(prefill.load_proposals())
    local_proposals = site.root / "demand_proposals.yaml"
    if local_proposals.is_file():
        demand_proposals.update(prefill.load_proposals(local_proposals))
    graph_things = read_graph(site.graph).objects
    authored_demand_ids = {f.subject for f in site.graph.facts if f.verb in DEMAND_VERBS} - {f.subject for f in site.graph.facts if f.verb == INERT}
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
        level_items: list[ClassifiedObject] = []
        for o in lv.objects:
            raw_m = short_identifier(o.model)
            model = str(raw_m[0] if isinstance(raw_m, list) else raw_m)
            x = float(o.pose.position.x)
            y = float(o.pose.position.y)
            z = float(o.pose.position.z)
            z_rel = z - lv.floor_z_at(x, y)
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

            d_cls, hs_block, is_powered = resolve_demand_class(
                model,
                name=o.name,
                tags=tags,
                label=label,
                desc=desc,
                classes=demand_classes,
                proposals=demand_proposals,
            )
            if f"obj:{o.name}" in authored_demand_ids and (g_thing := graph_things.get(o.name)) is not None:
                authored_block = g_thing.block()
                if authored_block:
                    hs_block = authored_block
                    if d_cls == "inert":
                        d_cls = str(g_thing.service or "authored")

            face_str = gen._FACES.get((site.root, model))
            front = annotated_front(face_str)
            front_rad = float(front) if front is not None else (math.pi if hs_block is not None else 0.0)
            if face_str == "xy" and local_fp is not None:
                # a face along both axes names no side: people use such a table from a long side
                fx0, fy0, fx1, fy1 = local_fp.bounds
                front_rad = 0.0 if fx1 - fx0 <= fy1 - fy0 else math.pi / 2.0

            if o.name in station_members or fnmatch.fnmatchcase(o.name, "locker_*") or o.charge_power_w is not None or o.dock is not None:
                cat, why = MovableCategory.FIXED_ARCHITECTURE, "station_element"
            elif z_rel > MAX_FLOOR_Z_M or z_rel < MIN_FLOOR_Z_M:
                cat, why = MovableCategory.FIXED_ARCHITECTURE, f"elevation_z:{z_rel:.2f}"
            elif local_fp is None or world_fp is None:
                cat, why = MovableCategory.FIXED_ARCHITECTURE, "no_footprint"
            else:
                bx0, by0, bx1, by1 = local_fp.bounds
                span = max(bx1 - bx0, by1 - by0)
                if span > MAX_MOVABLE_SPAN_M or local_fp.area > MAX_MOVABLE_AREA_M2 or (height_m is not None and height_m > MAX_MOVABLE_HEIGHT_M):
                    cat, why = MovableCategory.FIXED_ARCHITECTURE, f"oversized_bbox:{span:.2f}m"
                else:
                    cat, why = classify_by_semantics(model, name=o.name, tags=tags, label=label)
                    if cat is MovableCategory.MOVABLE_FURNITURE:
                        tok = set(prefill.name_words(model)) | set(tokenize_open_vocab(label))
                        is_desk = bool(tok & _DESK_TOKENS) or any(t in ("kind::table", "kind::desk", "kind::counter") for t in tags)
                        if is_desk and (span > MAX_MOVABLE_DESK_SPAN_M or local_fp.area > MAX_MOVABLE_DESK_AREA_M2):
                            cat, why = MovableCategory.FIXED_ARCHITECTURE, f"oversized_desk:{span:.2f}m"

            level_items.append(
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
                    demand_class=d_cls,
                    humansim_block=hs_block,
                    powered=is_powered,
                    z_rel=z_rel,
                )
            )

        walls = shapely.MultiLineString([[(w.start.x, w.start.y), (w.end.x, w.end.y)] for w in lv.all_walls])
        floor_parents = [c for c in level_items if MIN_FLOOR_Z_M <= c.z_rel <= MAX_FLOOR_Z_M and c.footprint is not None]
        children_by_parent: dict[str, list[str]] = {}
        parent_of_child: dict[str, str] = {}
        for item in level_items:
            if not (MAX_FLOOR_Z_M < item.z_rel <= MAX_SUPPORT_Z_M):
                continue
            pt = shapely.Point(item.x, item.y)
            if walls.distance(pt) < MAX_WALL_MOUNT_M:
                continue  # it hangs on the wall, whatever stands below
            best_parent: ClassifiedObject | None = None
            best_dist = math.inf
            for p in floor_parents:
                assert p.footprint is not None
                if p.footprint.buffer(0.08).covers(pt) or (item.footprint is not None and p.footprint.intersection(item.footprint).area > 0.5 * max(item.footprint.area, 1e-6)):
                    d = math.hypot(item.x - p.x, item.y - p.y)
                    if d < best_dist:
                        best_dist = d
                        best_parent = p
            if best_parent is not None:
                parent_of_child[item.name] = best_parent.name
                children_by_parent.setdefault(best_parent.name, []).append(item.name)

        for item in level_items:
            if item.name in parent_of_child:
                pname = parent_of_child[item.name]
                out.append(attrs.evolve(item, support_parent=pname, why=f"elevated_on:{pname}:z={item.z_rel:.2f}"))
            elif item.name in children_by_parent:
                kids = tuple(sorted(children_by_parent[item.name]))
                if len(kids) > MAX_RIGID_CHILDREN and item.category is not MovableCategory.FIXED_ARCHITECTURE:
                    out.append(
                        attrs.evolve(
                            item,
                            category=MovableCategory.FIXED_ARCHITECTURE,
                            why=f"multi_equipment_station:{len(kids)}_children",
                            rigid_children=kids,
                        )
                    )
                else:
                    out.append(attrs.evolve(item, rigid_children=kids))
            else:
                out.append(item)
    return furnishing.grouped(out)


def as_groups(objects: Sequence[ClassifiedObject], groups: Sequence[Sequence[str]]) -> list[ClassifiedObject]:
    """`objects` with each of `groups` (object names) as one: the largest member it has of them that moves stands for
    it, on the floor they take together, and carries the others along (`ClassifiedObject.rigid_children`)."""
    import shapely
    import shapely.affinity

    out = {c.name: c for c in objects}
    for group in groups:
        members = [(c, c.footprint) for c in (out.get(name) for name in group) if c is not None and c.is_movable and c.footprint is not None]
        if len(members) < 2:
            continue
        leader, _ = max(members, key=lambda m: m[1].area)
        taken = shapely.convex_hull(shapely.union_all([f for _, f in members]))
        local = shapely.affinity.rotate(shapely.affinity.translate(taken, -leader.x, -leader.y), -leader.yaw, origin=(0, 0), use_radians=True)
        carried = [name for c, _ in members for name in (c.name, *c.rigid_children) if name != leader.name]
        out[leader.name] = attrs.evolve(leader, footprint=taken, local_footprint=local, rigid_children=tuple(carried))
        for name in carried:
            out.pop(name, None)
    return list(out.values())


_LEVEL_SHORE_CACHE: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any, Any, Any, Any]] = {}
_LEVEL_SHORE_FAST_CACHE: dict[tuple[Any, ...], tuple[Any, Any, tuple[tuple[Any, ...], Any, Any, Any, Any]]] = {}


def _level_shore_data(
    site: Site,
    level_id: str,
    band_m: float = SHORELINE_BAND_M,
    facts: place.SiteFacts | None = None,
) -> tuple[tuple[shapely.LineString, ...], shapely.STRtree | None, BaseGeometry, BaseGeometry | None, BaseGeometry | None]:
    import shapely

    lv = site.world.levels[level_id]
    fast_key = (id(lv), id(facts), level_id, round(float(band_m), 4), len(lv.walls), len(lv.zones), len(lv.tactile_paths))
    fast_hit = _LEVEL_SHORE_FAST_CACHE.get(fast_key)
    if fast_hit is not None:
        lv_cached, facts_cached, payload = fast_hit
        if lv_cached is lv and facts_cached is facts:
            return payload

    walls = lv.all_walls
    zones = lv.zones
    tactile = place.level_tactile_paths(lv, facts)
    first_w = (round(walls[0].start.x, 3), round(walls[0].start.y, 3)) if walls else ()
    last_w = (round(walls[-1].end.x, 3), round(walls[-1].end.y, 3)) if walls else ()
    tactile_key = (len(lv.tactile_paths), round(float(tactile.area), 4), tuple(round(v, 3) for v in tactile.bounds)) if tactile is not None else ()
    key = (level_id, round(float(band_m), 4), len(walls), len(zones), first_w, last_w, tactile_key)
    cached = _LEVEL_SHORE_CACHE.get(key)
    if cached is not None:
        if len(_LEVEL_SHORE_FAST_CACHE) >= 16:
            _LEVEL_SHORE_FAST_CACHE.pop(next(iter(_LEVEL_SHORE_FAST_CACHE)))
        _LEVEL_SHORE_FAST_CACHE[fast_key] = (lv, facts, cached)
        return cached

    shapes = [z.shape().buffer(0) for z in zones if len(z.polygon) >= 3]
    floor = shapely.union_all(shapes) if shapes else None
    lines = tuple(shapely.LineString([(w.start.x, w.start.y), (w.end.x, w.end.y)]) for w in walls)
    tree = shapely.STRtree(lines) if lines else None
    band_parts: list[BaseGeometry] = []
    if floor is not None and lines:
        wall_union = shapely.union_all(lines)
        wall_band = wall_union.buffer(band_m).difference(wall_union.buffer(gen.WALL_GAP_M * 0.5)).intersection(floor)
        if not wall_band.is_empty:
            band_parts.append(wall_band)
    tactile_margin: BaseGeometry | None = None
    if tactile is not None:
        shapely.prepare(tactile)
        tactile_margin = tactile.buffer(place.TACTILE_MARGIN_M)
        shapely.prepare(tactile_margin)
        tactile_band = tactile_margin.intersection(floor) if floor is not None else tactile_margin
        if not tactile_band.is_empty:
            band_parts.append(tactile_band)
    band: BaseGeometry = shapely.union_all(band_parts) if band_parts else shapely.Polygon()
    shapely.prepare(band)
    res_tuple = (lines, tree, band, tactile, tactile_margin)
    if len(_LEVEL_SHORE_CACHE) >= 32:
        _LEVEL_SHORE_CACHE.pop(next(iter(_LEVEL_SHORE_CACHE)))
    _LEVEL_SHORE_CACHE[key] = res_tuple
    if len(_LEVEL_SHORE_FAST_CACHE) >= 16:
        _LEVEL_SHORE_FAST_CACHE.pop(next(iter(_LEVEL_SHORE_FAST_CACHE)))
    _LEVEL_SHORE_FAST_CACHE[fast_key] = (lv, facts, res_tuple)
    return res_tuple


def shoreline_band(site: Site, level_id: str, band_m: float = SHORELINE_BAND_M, *, facts: place.SiteFacts | None = None) -> BaseGeometry:
    """The continuous wall-shoreline (`0` to `band_m`) and tactile-guide (`TACTILE_MARGIN_M`) sweep band on walkable floor."""
    return _level_shore_data(site, level_id, band_m, facts)[2]


def shoreline_exposure(
    site: Site,
    level_id: str,
    footprint: shapely.Polygon,
    *,
    long_cane: Occupancy | None = None,
    base_flow: BaseFlow | None = None,
    band_m: float = SHORELINE_BAND_M,
    shore_geom: BaseGeometry | None = None,
    facts: place.SiteFacts | None = None,
    tactile_geom: BaseGeometry | None = None,
    tactile_margin_geom: BaseGeometry | None = None,
    has_local_tactile: bool | None = None,
    preloaded_wall_tree: tuple[tuple[shapely.LineString, ...], shapely.STRtree | None] | None = None,
) -> ShorelineScore:
    """Measure white-cane wall-shoreline + tactile-guide protrusion and `long_cane` deflection exposure (s/h per member) for `footprint`."""
    import numpy as np
    import shapely

    if preloaded_wall_tree is not None and shore_geom is not None and has_local_tactile is not None:
        lines, tree = preloaded_wall_tree
        cached_band = shore_geom
        cached_tactile = tactile_geom
        cached_tactile_margin = tactile_margin_geom
    else:
        lines, tree, cached_band, cached_tactile, cached_tactile_margin = _level_shore_data(site, level_id, band_m, facts)
    raw_band = shore_geom if shore_geom is not None else cached_band
    if shore_geom is None and not raw_band.is_empty:
        fx0, fy0, fx1, fy1 = footprint.bounds
        pad = SHORELINE_BUFFER_M + 0.05
        band: BaseGeometry = shapely.clip_by_rect(raw_band, fx0 - pad, fy0 - pad, fx1 + pad, fy1 + pad)
    else:
        band = raw_band
    overlap = shapely.intersection(footprint, band)
    band_area = float(shapely.area(overlap))
    protrusion = 0.0
    if tree is not None and lines and band_area > 0.0:
        nearest_idx = int(tree.nearest(footprint))
        nearest_wall = lines[nearest_idx]
        coords = shapely.get_coordinates(footprint)
        dists = [float(shapely.distance(nearest_wall, shapely.Point(float(px), float(py)))) for px, py in coords]
        if min(dists) <= band_m:
            protrusion = min(band_m, max(dists))
    tactile = cached_tactile if has_local_tactile is None else (tactile_geom if has_local_tactile else None)
    tactile_margin = cached_tactile_margin if has_local_tactile is None else (tactile_margin_geom if has_local_tactile else None)
    if tactile is not None and tactile_margin is not None:
        t_dist = float(tactile.distance(footprint))
        if t_dist < place.TACTILE_MARGIN_M:
            protrusion = max(protrusion, place.TACTILE_MARGIN_M - t_dist)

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


def _build_child_relocations(site: Site, obj: ClassifiedObject, to_x: float, to_y: float, to_yaw: float) -> tuple[ChildRelocation, ...]:
    if not obj.rigid_children:
        return ()
    from arena_simulation_setup.tree.World.write import short_identifier

    d_yaw = to_yaw - obj.yaw
    cos_a, sin_a = math.cos(d_yaw), math.sin(d_yaw)
    lv = site.world.levels.get(obj.level)
    dz = (lv.floor_z_at(to_x, to_y) + obj.z_rel - obj.z) if lv is not None else 0.0
    out: list[ChildRelocation] = []
    for cname in obj.rigid_children:
        found = world_object(site.world, cname)
        if found is None:
            continue
        w_obj = found[0].objects[found[1]]
        raw_m = short_identifier(w_obj.model)
        cmodel = str(raw_m[0] if isinstance(raw_m, list) else raw_m)
        cx = float(w_obj.pose.position.x)
        cy = float(w_obj.pose.position.y)
        cz = float(w_obj.pose.position.z) + dz
        _, _, cyaw = w_obj.pose.orientation.to_euler()
        cyaw = float(cyaw)
        dx, dy = cx - obj.x, cy - obj.y
        nx = to_x + dx * cos_a - dy * sin_a
        ny = to_y + dx * sin_a + dy * cos_a
        nyaw = math.atan2(math.sin(cyaw + d_yaw), math.cos(cyaw + d_yaw))
        out.append(ChildRelocation(name=cname, model=cmodel, from_x=cx, from_y=cy, from_yaw=cyaw, to_x=nx, to_y=ny, to_yaw=nyaw, z=cz))
    return tuple(out)


def _demand_service_geometry(
    obj: ClassifiedObject,
    fp: shapely.Polygon,
    x: float,
    y: float,
    yaw: float,
    *,
    floor: BaseGeometry | None = None,
    walls: BaseGeometry | None = None,
    obstacles: BaseGeometry | None = None,
    tactile: BaseGeometry | None = None,
) -> tuple[Point, shapely.LineString, BaseGeometry, BaseGeometry, bool]:
    """Compute `(use_pt, queue_line, floor_body_zone, tactile_interaction_zone, is_line)` with `90°` wall-folded queue."""
    import shapely

    if obj.use_local is not None and obj.use_at is not None:
        zone = place._placed(obj.use_local, x, y, yaw)  # type: ignore[arg-type]
        use_pt = furnishing.placed_point(obj.use_at, x, y, yaw)
        return use_pt, shapely.LineString([(float(fp.centroid.x), float(fp.centroid.y)), use_pt]), zone, zone, False

    facing = yaw + obj.front_angle
    fx, fy = math.cos(facing), math.sin(facing)
    ax, ay = -fy, fx
    coords = list(fp.exterior.coords)[:-1]
    fp_front = max(((vx - x) * fx + (vy - y) * fy for vx, vy in coords), default=0.30)
    lat_vals = [(vx - x) * ax + (vy - y) * ay for vx, vy in coords]
    lat_lo = min(lat_vals, default=-0.25)
    lat_hi = max(lat_vals, default=0.25)

    block = obj.humansim_block or {}
    formation = block.get("formation") or {}
    ftype = str(formation.get("type") or "")
    fparams = {str(k): float(v) for k, v in (formation.get("params") or {}).items() if isinstance(v, (int, float))}
    is_line = ftype == "line"
    cx, cy = float(fp.centroid.x), float(fp.centroid.y)
    front_edge = (x + (fp_front + 0.03) * fx, y + (fp_front + 0.03) * fy)

    apron_d = fp_front + 0.45
    apron = shapely.Polygon(
        [
            (x + fp_front * fx + lat_lo * ax, y + fp_front * fy + lat_lo * ay),
            (x + fp_front * fx + lat_hi * ax, y + fp_front * fy + lat_hi * ay),
            (x + apron_d * fx + lat_hi * ax, y + apron_d * fy + lat_hi * ay),
            (x + apron_d * fx + lat_lo * ax, y + apron_d * fy + lat_lo * ay),
        ]
    )

    if is_line:
        front_off = max(fp_front + 0.35, float(fparams.get("front_offset", block.get("interaction_radius") or 0.8)))
        step_off = float(fparams.get("base_step", 1.0))
        p0 = (cx + front_off * fx, cy + front_off * fy)
        fold_candidates = [[p0, *((p0[0] + sgn * k * step_off * ax, p0[1] + sgn * k * step_off * ay) for k in range(1, 4))] for sgn in (1.0, -1.0)]
        chosen_slots = fold_candidates[0]
        if floor is not None:
            for cand_slots in fold_candidates:
                ql = shapely.LineString([front_edge, *cand_slots])
                bz = shapely.union_all([shapely.Point(pt).buffer(0.24) for pt in cand_slots])
                iz = shapely.union_all([apron, ql])
                ok_fl = bool(floor.covers(bz)) and (walls is None or not walls.intersects(ql)) and (obstacles is None or not place._overlaps(bz, obstacles))
                ok_tp = tactile is None or float(tactile.distance(iz)) >= place.TACTILE_MARGIN_M - 1e-6
                if ok_fl and ok_tp:
                    chosen_slots = cand_slots
                    break
        use_pt = (float(chosen_slots[0][0]), float(chosen_slots[0][1]))
        qline = shapely.LineString([front_edge, *chosen_slots])
    else:
        irad = float(fparams.get("base_radius", block.get("interaction_radius") or 0.8))
        front_off = max(fp_front + 0.40, min(irad, fp_front + 0.70))
        use_pt = (x + front_off * fx, y + front_off * fy)
        qline = shapely.LineString([front_edge, use_pt])

    body_zone = shapely.union_all([shapely.Point(pt).buffer(0.24) for pt in list(qline.coords)[1:]])
    interaction_zone = shapely.union_all([apron, qline])
    return use_pt, qline, body_zone, interaction_zone, is_line


@attrs.frozen(eq=False)
class _MovableLevelEnv:
    """Shared level geometry and routing structures reused across all movable objects without per-object `Site` deepcopies."""

    base_ctx: place._Context
    base_obs: clearance.Obstacles
    shore_lines: tuple[shapely.LineString, ...]
    shore_tree: shapely.STRtree | None
    shore: BaseGeometry
    tactile: BaseGeometry | None
    tactile_margin: BaseGeometry | None
    floor_inner_padded: BaseGeometry
    zones_padded: Mapping[str, BaseGeometry]
    walk: Any
    w_floor: walkway.WalkerFloor | None
    w_walls: BaseGeometry | None
    w_routes: walkway.Routes | None
    routes: BaseGeometry


def _build_movable_level_env(
    site: Site,
    level_id: str,
    *,
    facts: place.SiteFacts | None,
    band_m: float,
    walker_cache: tuple[Any, Any] | None = None,
) -> _MovableLevelEnv:
    import shapely

    base_ctx = place._context(site, level_id, place._layout_objects(site))
    base_obs = place.clearance_obstacles(site, level_id)
    shore_lines, shore_tree, shore, tactile, tactile_margin = _level_shore_data(site, level_id, band_m, facts)
    floor_inner_padded = base_ctx.floor_inner.buffer(1e-2)
    shapely.prepare(floor_inner_padded)
    zones_padded: dict[str, BaseGeometry] = {}
    for zname, zpoly in base_ctx.shapes.items():
        zp = zpoly.buffer(1e-2)
        shapely.prepare(zp)
        zones_padded[zname] = zp
    walk = place.walking_paths(site, level_id)
    walkers = facts.walkers if facts is not None else None
    if walker_cache is not None:
        wf, wr = walker_cache
    elif walkers is not None and walkers.flows:
        wf = place.walker_floor(site, level_id)
        wr = place.crowd_routes(site, level_id, walkers)
    else:
        wf, wr = None, None
    w_walls = wf.walls if wf is not None else None
    return _MovableLevelEnv(base_ctx, base_obs, shore_lines, shore_tree, shore, tactile, tactile_margin, floor_inner_padded, zones_padded, walk, wf, w_walls, wr, place.circulation_routes(site, level_id, facts))


@attrs.frozen
class RelocationPlace:
    """Where an object might go: step `step` along wall piece `piece` (-1: the open floor), its pose, whether it is
    `backed` by a wall there, and whether it needs one (`wall`)."""

    piece: int
    step: int
    x: float
    y: float
    yaw: float
    backed: bool
    wall: bool


def needs_wall(obj: ClassifiedObject) -> bool:
    """Whether `obj` may only stand against a wall: what is used from its front alone, its back to a wall (fountains,
    counters, gathering areas), and a machine with a power cable, which must not lie across the floor (a desk's screens
    are fed at the desk)."""
    return obj.demand_class in _WALL_BACKED_DEMAND_CLASSES or (obj.powered and not furnishing.is_table(obj))


def relocation_places(obj: ClassifiedObject, env: _MovableLevelEnv, *, step_m: float = place.STEP_M, max_relocation_m: float | None = None, include_pockets: bool = True) -> list[RelocationPlace]:
    """The places of `obj`'s own room it might go to, whatever stands there: against every wall piece every `step_m`,
    and every `step_m` (at least 1 m) over the open floor off the walls' shoreline, as it is turned and a quarter turn
    on, for an object that needs no wall (`needs_wall`; `max_relocation_m`: within that far of where it stands only)."""
    import shapely

    if not obj.is_movable or obj.home_zone not in env.base_ctx.shapes or obj.local_footprint is None:
        return []
    far = math.inf if max_relocation_m is None else max_relocation_m
    turned = shapely.get_coordinates(place._turned(list(obj.local_footprint.exterior.coords), -obj.front_angle))[:, 1]
    span = max(0.2, float(turned.max() - turned.min()))
    out: list[RelocationPlace] = []
    for index, piece in enumerate(env.base_ctx.wall_pieces_for(obj.home_zone)):
        length = piece.line.length
        if length + 1e-9 < span or piece.line.distance(shapely.Point(obj.x, obj.y)) > far + 3.0:
            continue
        frame = place._Frame(tuple(piece.line.coords[0]), piece.direction, piece.normal)  # type: ignore[arg-type]
        count = math.floor((length - span) / step_m + 1e-9) + 1
        first = span / 2.0 + (length - span - (count - 1) * step_m) / 2.0
        for step in range(count):
            ((x, y, yaw, backed),) = place._members(piece, frame, obj.local_footprint, obj.front_angle, first + step * step_m, 1, 0.0)
            if 0.25 <= math.hypot(x - obj.x, y - obj.y) <= far + 1e-6:
                out.append(RelocationPlace(index, step, x, y, yaw, backed, True))
    if not include_pockets or needs_wall(obj):
        return out
    pocket = env.base_ctx.shapes[obj.home_zone].buffer(-0.25).difference(env.shore.buffer(0.05))
    if max_relocation_m is not None:
        pocket = pocket.intersection(shapely.Point(obj.x, obj.y).buffer(max_relocation_m))
    if pocket.is_empty or pocket.area <= 0.2:
        return out
    shapely.prepare(pocket)
    x0, y0, x1, y1 = pocket.bounds
    step = max(step_m, 1.0)
    nx, ny = (max(1, math.floor(d / step) + 1) for d in (x1 - x0, y1 - y0))
    for k, (ix, iy) in enumerate(itertools.product(range(nx), range(ny))):
        x, y = x0 + (ix + 0.5) * (x1 - x0) / nx, y0 + (iy + 0.5) * (y1 - y0) / ny
        if math.hypot(x - obj.x, y - obj.y) < 0.35 or not pocket.covers(shapely.Point(x, y)):
            continue
        for turn in (0.0, math.pi / 2.0):
            if not place._placed(obj.local_footprint, x, y, obj.yaw + turn).intersects(env.shore):
                out.append(RelocationPlace(-1, k, x, y, obj.yaw + turn, False, False))
    return out


def candidate_relocations(
    site: Site,
    obj: ClassifiedObject,
    *,
    facts: place.SiteFacts | None = None,
    keep_out: Sequence[BaseGeometry] = (),
    long_cane: Occupancy | None = None,
    groups: Mapping[str, Occupancy] | None = None,
    step_m: float = place.STEP_M,
    max_relocation_m: float | None = None,
    poses: Sequence[tuple[float, float, float]] | None = None,
    band_m: float = SHORELINE_BAND_M,
    include_pockets: bool = True,
    walker_cache: tuple[Any, Any] | None = None,
    level_env: _MovableLevelEnv | None = None,
) -> list[MovableCandidateSpot]:
    """The poses `obj` may move to in its own room, each with the rules it breaks (`MovableCandidateSpot.problems`):
    against every wall of the room, and on its open floor off the walls' shoreline for an object that needs no wall
    (`needs_wall`; `max_relocation_m`: within that far of where it stands only). With `poses` (x, y, yaw), those instead."""
    import numpy as np
    import shapely

    if not obj.is_movable or obj.home_zone is None or obj.local_footprint is None or obj.footprint is None:
        return []
    env = level_env if level_env is not None else _build_movable_level_env(site, obj.level, facts=facts, band_m=band_m, walker_cache=walker_cache)
    ctx = env.base_ctx
    if obj.home_zone not in ctx.shapes:
        return []
    zone_poly = ctx.shapes[obj.home_zone]
    blocked = shapely.union_all(keep_out) if keep_out else None
    if blocked is not None:
        shapely.prepare(blocked)

    if poses is not None:
        around = shapely.MultiPoint([(x, y) for x, y, _ in poses])
    else:
        around = zone_poly if max_relocation_m is None else shapely.Point(obj.x, obj.y).buffer(max_relocation_m)
    rx0, ry0, rx1, ry1 = around.buffer(20.0).bounds
    clip_box = shapely.box(rx0, ry0, rx1, ry1)
    drop_ids = {f"obj:{nm}" for nm in (obj.name, *obj.rigid_children)} | {f"obj:{nm}#dock" for nm in (obj.name, *obj.rigid_children)}
    drop_piece_names = {f"site:{oid}" for oid in drop_ids}
    local_obs_polys = [poly for oid, poly in ctx.obstacles.items() if oid not in drop_ids and poly.intersects(clip_box)]
    obj_obstacle_union: BaseGeometry = shapely.union_all(local_obs_polys) if local_obs_polys else shapely.Polygon()
    shapely.prepare(obj_obstacle_union)

    local_shore = shapely.clip_by_rect(env.shore, rx0, ry0, rx1, ry1) if not env.shore.is_empty else shapely.Polygon()
    local_zone_padded = shapely.clip_by_rect(env.zones_padded[obj.home_zone], rx0, ry0, rx1, ry1)
    local_floor_clipped = shapely.clip_by_rect(ctx.floor, rx0, ry0, rx1, ry1) if not ctx.floor.is_empty else shapely.Polygon()
    local_floor_inner_padded = shapely.clip_by_rect(env.floor_inner_padded, rx0, ry0, rx1, ry1) if not env.floor_inner_padded.is_empty else shapely.Polygon()
    local_walls_clipped = shapely.clip_by_rect(ctx.walls, rx0, ry0, rx1, ry1) if not ctx.walls.is_empty else shapely.Polygon()
    local_doors_clipped = shapely.clip_by_rect(ctx.doors, rx0, ry0, rx1, ry1) if not ctx.doors.is_empty else shapely.Polygon()
    local_door_spans_clipped = shapely.clip_by_rect(ctx.door_spans, rx0, ry0, rx1, ry1) if not ctx.door_spans.is_empty else shapely.GeometryCollection()
    local_routes = shapely.clip_by_rect(env.routes, rx0, ry0, rx1, ry1) if not env.routes.is_empty else shapely.Polygon()
    local_lifts_clipped = shapely.clip_by_rect(ctx.lifts, rx0, ry0, rx1, ry1) if not ctx.lifts.is_empty else shapely.GeometryCollection()
    for lgeom in (local_shore, local_zone_padded, local_floor_clipped, local_floor_inner_padded, local_walls_clipped, local_doors_clipped, local_door_spans_clipped, local_lifts_clipped, local_routes):
        shapely.prepare(lgeom)

    local_tactile: BaseGeometry | None = None
    local_tactile_margin: BaseGeometry | None = None
    if env.tactile is not None and env.tactile_margin is not None:
        tc = shapely.clip_by_rect(env.tactile, rx0, ry0, rx1, ry1)
        if not tc.is_empty:
            tmc = shapely.clip_by_rect(env.tactile_margin, rx0, ry0, rx1, ry1)
            shapely.prepare(tc)
            shapely.prepare(tmc)
            local_tactile = tc
            local_tactile_margin = tmc
    has_local_tactile = local_tactile is not None

    near_part_idx = env.base_obs.near(clip_box, 0.0)
    local_parts = tuple(env.base_obs.parts[k] for k in near_part_idx if env.base_obs.pieces[env.base_obs.parts[k][0]][0] not in drop_piece_names)
    local_obs_floor = shapely.clip_by_rect(env.base_obs.floor, rx0, ry0, rx1, ry1) if not env.base_obs.floor.is_empty else env.base_obs.floor
    shapely.prepare(local_obs_floor)
    obs = clearance.Obstacles(env.base_obs.pieces, local_parts, local_obs_floor)

    w_routes = env.w_routes
    w_floor: walkway.WalkerFloor | None = None
    if env.w_floor is not None and w_routes is not None:
        local_wf_floor = shapely.clip_by_rect(env.w_floor.floor, rx0, ry0, rx1, ry1)
        local_wf_walls = shapely.clip_by_rect(env.w_walls, rx0, ry0, rx1, ry1) if env.w_walls is not None and not env.w_walls.is_empty else shapely.Polygon()
        local_wf_obs = tuple(o for o in env.w_floor.obstacles if o.name not in drop_ids and o.geometry.intersects(clip_box))
        w_floor = walkway.WalkerFloor(obj.level, local_wf_floor, (), local_wf_obs)
        wf_blocked = shapely.union_all([local_wf_walls, *(o.geometry for o in local_wf_obs if not o.intermittent)])
        object.__setattr__(w_floor, "_free", local_wf_floor.difference(wf_blocked))

    local_obs_union = shapely.union_all([g for g in (local_walls_clipped, obj_obstacle_union) if not g.is_empty]) if (not local_walls_clipped.is_empty or not obj_obstacle_union.is_empty) else shapely.GeometryCollection()

    base_flow = facts.base_flow if facts is not None else None
    lv = site.world.levels[obj.level]

    cand_use_pts: list[Point] = []

    def _eval_pose(piece_idx: int, step_idx: int, x: float, y: float, yaw: float, backed: bool, require_wall: bool) -> MovableCandidateSpot:
        fp = place._placed(obj.local_footprint, x, y, yaw)  # type: ignore[arg-type]
        problems: list[str] = []
        if require_wall and not backed:
            problems.append("against_wall")
        # against a wall the clearance rule keeps the route's width past it
        if not backed and place._overlaps(fp, local_routes):
            problems.append("circulation_route")
        if not local_zone_padded.covers(fp) or not local_floor_inner_padded.covers(fp):
            problems.append("zone_retention")
        if place._overlaps(fp, local_walls_clipped) or place._overlaps(fp, local_doors_clipped) or place._overlaps(fp, local_lifts_clipped):
            problems.append("door_or_wall_overlap")
        if place._overlaps(fp.buffer(gen.MARGIN_M), obj_obstacle_union):
            problems.append("obstacle_overlap")
        if blocked is not None and place._overlaps(fp.buffer(0.1), blocked):
            problems.append("keep_out")
        if local_tactile is not None and float(local_tactile.distance(fp)) < place.TACTILE_MARGIN_M - 1e-6:
            problems.append("tactile_path")

        use_pt: Point = (x, y)
        svc_zone: BaseGeometry | None = None
        bodies: BaseGeometry | None = None
        if obj.needs_floor:
            use_pt, qline, body_zone, interaction_zone, is_line = _demand_service_geometry(
                obj,
                fp,
                x,
                y,
                yaw,
                floor=local_floor_clipped,
                walls=local_walls_clipped,
                obstacles=obj_obstacle_union,
                tactile=local_tactile,
            )
            svc_zone, bodies = interaction_zone, body_zone
            if not local_floor_clipped.covers(body_zone) or local_walls_clipped.intersects(qline) or place._overlaps(body_zone, local_walls_clipped) or place._overlaps(body_zone, obj_obstacle_union) or place._overlaps(body_zone, local_doors_clipped):
                problems.append("queue_obstructed" if is_line else "front_obstructed")
            if is_line:
                if not local_door_spans_clipped.is_empty and float(qline.distance(local_door_spans_clipped)) < gen.DOOR_THROAT_M - 1e-6:
                    problems.append("queue_door_throat")
                facing = yaw + obj.front_angle
                nx_, ny_ = -math.sin(facing), math.cos(facing)
                lat_w = gen._ray_clearance(use_pt, (nx_, ny_), local_obs_union, 2.0) + gen._ray_clearance(use_pt, (-nx_, -ny_), local_obs_union, 2.0)
                if lat_w < gen.QUEUE_POCKET_MIN_M - 1e-6:
                    problems.append("queue_pocket")
            if local_tactile is not None and "tactile_path" not in problems and float(local_tactile.distance(interaction_zone)) < place.TACTILE_MARGIN_M - 1e-6:
                problems.append("tactile_path")
        cand_use_pts.append(use_pt)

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

        s_score = shoreline_exposure(
            site,
            obj.level,
            fp,
            long_cane=long_cane,
            base_flow=base_flow,
            band_m=band_m,
            shore_geom=local_shore,
            facts=facts,
            tactile_geom=local_tactile,
            tactile_margin_geom=local_tactile_margin,
            has_local_tactile=has_local_tactile,
            preloaded_wall_tree=(env.shore_lines, env.shore_tree),
        )
        ped_floor = 0.0
        if groups:
            probe_geom = shapely.union_all([fp.buffer(SHORELINE_BUFFER_M), svc_zone]) if svc_zone is not None else fp.buffer(SHORELINE_BUFFER_M)
            ped_floor = max((3600.0 * gocc.people(probe_geom) / gocc.present for gocc in groups.values() if gocc.present > 0.0), default=0.0)
        spot_z = lv.floor_z_at(x, y) + obj.z_rel
        return MovableCandidateSpot(
            object_name=obj.name,
            model=obj.model,
            category=obj.category,
            level=obj.level,
            zone=obj.home_zone or "",
            piece=piece_idx,
            step=step_idx,
            x=x,
            y=y,
            z=spot_z,
            yaw=yaw,
            footprint=fp,
            shoreline=s_score,
            ped_floor_s_h=ped_floor,
            service_zone=svc_zone,
            body_zone=bodies,
            use_point=use_pt if obj.has_demand else None,
            clearance_gaps=gaps,
            narrowings=narrowings,
            problems=tuple(problems),
        )

    if poses is None:
        places = relocation_places(obj, env, step_m=step_m, max_relocation_m=max_relocation_m, include_pockets=include_pockets)
    else:
        walls = ctx.wall_pieces_for(obj.home_zone)
        wall_backed = needs_wall(obj)
        places = [RelocationPlace(-1, k, x, y, yaw, any(gen.backs_onto_wall(w, place._placed(obj.local_footprint, 0.0, 0.0, yaw), x, y) for w in walls), wall_backed) for k, (x, y, yaw) in enumerate(poses)]
    candidates = [_eval_pose(q.piece, q.step, q.x, q.y, q.yaw, q.backed, q.wall) for q in places]
    if not candidates:
        return candidates

    need_cable = obj.powered and facts is not None and bool(facts.outlets)
    if need_cable or obj.has_demand:
        runs = np.full(len(candidates), np.nan)
        if need_cable and facts is not None:
            runs = env.walk.lengths([*facts.outlets, (obj.x, obj.y)], [(float(sp.footprint.centroid.x), float(sp.footprint.centroid.y)) for sp in candidates]).min(axis=0)
        # the walking floor is one piece: a use point near it is reached from every entrance
        off = np.zeros(len(candidates))
        if obj.has_demand:
            off = env.walk.tree.query(np.array([sp.use_point for sp in candidates], dtype=float))[0]
        candidates = [attrs.evolve(sp, cable_run_m=float(run) if need_cable else None, problems=(*sp.problems, *(("outlet_cable",) if run > place.OUTLET_CABLE_M + 1e-6 else ()), *(("service_reach",) if d > PATH_SNAP_M else ()))) for sp, run, d in zip(candidates, runs.tolist(), off.tolist(), strict=True)]
    return candidates


def apply_relocations(site: Site, relocations: Sequence[ObjectRelocation]) -> Site:
    """Return a new in-memory `Site` with every movable object and its rigid elevated children moved to target poses."""
    edits: list[tuple[EditType, str, dict[str, Any]]] = []
    for rel in relocations:
        edits.append((EditType.MOVE, f"obj:{rel.name}", {"x": rel.to_x, "y": rel.to_y, "z": round(rel.z, 4), "yaw": rel.to_yaw, "level": rel.level}))
        edits += [(EditType.MOVE, f"obj:{c.name}", {"x": c.to_x, "y": c.to_y, "z": round(c.z, 4), "yaw": c.to_yaw, "level": rel.level}) for c in rel.child_relocations]
    return apply_all(site, edits) if edits else site


def _incremental_navr_base(base_navr: NavrBase, site_r: Site, level_id: str) -> NavrBase:
    import numpy as np
    import shapely
    import shapely.affinity

    from arena_simulation_setup.metrics.nav_at_r import _footprints, components
    from arena_simulation_setup.metrics.navr_filter import NavrBase, UnresolvedFootprintError, _clearance, _cut_off, _Layer
    from arena_simulation_setup.tree.World import WorldView, world_assets
    from arena_simulation_setup.tree.World.model import _PASSAGE_CLEARANCE

    members = {name for element in place.CATALOG.values() for name in element.members}
    raw_level = site_r.world.levels[level_id]
    level = attrs.evolve(raw_level, objects=[o for o in raw_level.objects if o.name not in members])
    with world_assets(WorldView(site_r.root), site_r.world):
        resolved_fps, unresolved, missing = _footprints(level.objects)
    if missing:
        raise UnresolvedFootprintError(f"base objects {list(missing)} have models that do not resolve")
    all_fps: list[tuple[str, shapely.Polygon]] = list(resolved_fps)
    for entity in level.objects:
        bbox = entity.extra.get("bbox")
        if bbox is None:
            continue
        (x_min, x_max), (y_min, y_max), *z_pair = bbox
        if z_pair:
            (z_min, _z_max) = z_pair[0]
            if (entity.pose.position.z - level.floor_z_at(entity.pose.position.x, entity.pose.position.y)) + z_min > _PASSAGE_CLEARANCE:
                continue
        poly = shapely.box(x_min, y_min, x_max, y_max)
        poly = shapely.affinity.rotate(poly, entity.pose.orientation.to_yaw(), use_radians=True)
        poly = shapely.affinity.translate(poly, entity.pose.position.x, entity.pose.position.y)
        all_fps.append((entity.name, poly))

    occupied = ~base_navr.walls_free.copy()
    frame = base_navr.frame
    for _, poly in all_fps:
        masked = frame.polygon_mask(poly)
        if masked is not None:
            r0, c0, mask = masked
            occupied[r0 : r0 + mask.shape[0], c0 : c0 + mask.shape[1]] |= mask

    res = float(base_navr.resolution)
    spawn_cl = float(base_navr.spawn_clearance)
    occ_clearance = _clearance(~occupied, res)
    new_layers: dict[float, Any] = {}
    for radius, old_layer in base_navr._layers.items():
        r_f = float(radius)
        traversable = occ_clearance >= r_f
        spawnable = traversable & (occ_clearance >= spawn_cl)
        labels, cells, spawns = components(traversable, spawnable)
        dominant = int(np.argmax(cells)) + 1 if len(cells) else 0
        walls_ok = old_layer.walls_ok
        reach = np.array([np.count_nonzero(z.inside & (labels[z.rows, z.cols] == dominant)) for z in base_navr.zones], dtype=np.int64)
        cut_off = frozenset(z.name for z, ok, n in zip(base_navr.zones, walls_ok, reach, strict=True) if _cut_off(z, ok, n))
        new_layers[r_f] = _Layer(r_f, max(spawn_cl, r_f), traversable, spawnable, labels, cells, spawns, dominant, walls_ok, reach, cut_off)
    del occ_clearance

    nb = object.__new__(NavrBase)
    nb.level = level
    nb.resolution = res
    nb.spawn_clearance = spawn_cl
    nb.origin = base_navr.origin
    nb.frame = frame
    nb.occupied = occupied
    nb.walls_free = base_navr.walls_free
    nb.unannotated = unresolved
    nb.zones = base_navr.zones
    nb._layers = new_layers
    return nb


def _route_segment_set(routes: walkway.Routes) -> set[tuple[tuple[float, float], tuple[float, float], str, str, float]]:
    out: set[tuple[tuple[float, float], tuple[float, float], str, str, float]] = set()
    for r in routes.routes:
        rate_r = round(float(r.rate), 9)
        pts = [(round(float(x), 3), round(float(y), 3)) for x, y in r.xy]
        for i in range(len(pts) - 1):
            out.add((pts[i], pts[i + 1], r.source, r.sink, rate_r))
    return out


def _affected_spot_region(base_site: Site, site_r: Site, level_id: str, rel_plan: tuple[ObjectRelocation, ...], facts: place.SiteFacts | None) -> BaseGeometry:
    import shapely

    moved = shapely.union_all([*(r.old_footprint for r in rel_plan), *(r.new_footprint for r in rel_plan)])
    spot_reach_m = max(1.5 * place.CORRIDOR_CAP_M + 3.0, clearance.POCKET_WINDOW_M * math.sqrt(2.0) + clearance.TWO_WAY_M + 0.5)
    parts: list[BaseGeometry] = [moved.buffer(spot_reach_m)]
    if facts is not None and facts.walkers is not None and facts.walkers.flows:
        r_base = place.crowd_routes(base_site, level_id, facts.walkers)
        r_new = place.crowd_routes(site_r, level_id, facts.walkers)
        diff_segs = _route_segment_set(r_base) ^ _route_segment_set(r_new)
        if diff_segs:
            lines = [shapely.LineString([p0, p1]) for p0, p1, *_ in diff_segs if p0 != p1]
            if lines:
                parts.append(shapely.union_all(lines).buffer(walkway.WINDOW_M + 1.5))
    return shapely.union_all(parts)


def _build_incremental_search(base_search: Search, site_r: Site, rel_plan: tuple[ObjectRelocation, ...], search_kwargs: Mapping[str, Any]) -> Search:
    kw = dict(search_kwargs)
    if "base" in kw:
        kw.pop("base")
    raw_base = base_search._raw_spots
    if not rel_plan:
        return Search(site_r, **kw)

    lvl = base_search.loading.level
    facts: place.SiteFacts | None = kw.get("facts")
    peds_zones: Sequence[str] | None = kw.get("peds_zones")
    step_m: float = float(kw.get("step_m", place.STEP_M))
    region = _affected_spot_region(base_search.site, site_r, lvl, rel_plan, facts)
    precomputed: dict[str, list[Spot]] = {
        name: place.recompute_spots_in_region(
            site_r,
            base_search.elements.get(name, name),
            raw_base[name],
            lvl,
            region,
            peds_zones=peds_zones,
            step_m=step_m,
            facts=facts,
        )
        for name in (*SEARCHED, LOADING)
    }
    nb = _incremental_navr_base(base_search.base, site_r, lvl)
    return Search(site_r, precomputed_spots=precomputed, base=nb, reuse_pairs_from=(base_search, region), **kw)


def relocated_search(base_search: Search, relocations: Sequence[ObjectRelocation], exclude_zones: Sequence[str] = place.EXCLUDED_ZONES) -> Search:
    """`base_search` on its site with `relocations` applied: the spots, pairs and floor the moves change are worked out again. `base_search` itself without any."""
    plan = tuple(relocations)
    if not plan:
        return base_search
    kw: dict[str, Any] = {
        "loading": base_search.loading,
        "pins": dict(base_search.pins),
        "exclude": exclude_zones,
        "placements": base_search.placements,
        "keep_out": base_search.keep_out,
        "mix": base_search.mix,
        "path_resolution": base_search.path_resolution,
        "facts": base_search.facts,
        "elements": base_search.elements,
    }
    return _build_incremental_search(base_search, apply_relocations(base_search.site, plan), plan, kw)


def relocations_of(site: Site, record: Mapping[str, Any]) -> tuple[ObjectRelocation, ...]:
    """The furniture moves of a layout record (its `relocations`, as `ObjectRelocation.record` writes them) on `site`,
    the site the record's search ran on. ValueError for an object the site does not have or that stands elsewhere there."""
    rows = record.get("relocations") or ()
    if not rows:
        return ()
    known = {c.name: c for c in classify_site(site)}
    out: list[ObjectRelocation] = []
    for row in rows:
        c = known.get(str(row["name"]))
        if c is None or c.footprint is None or c.local_footprint is None:
            raise ValueError(f"layout {record.get('layout_id')}: {site.key} has no object {row['name']!r} with a footprint to move")
        from_x, from_y, _ = (float(v) for v in row["from_pose"])
        if math.hypot(c.x - from_x, c.y - from_y) > 2e-3:
            raise ValueError(f"layout {record.get('layout_id')}: {c.name} stands at ({c.x:.3f}, {c.y:.3f}) in {site.key}, not at ({from_x:.3f}, {from_y:.3f}): the record comes from another world")
        x, y, yaw = (float(v) for v in row["to_pose"])
        out.append(
            ObjectRelocation(
                name=c.name,
                model=c.model,
                category=c.category,
                level=c.level,
                zone=str(row["zone"]),
                from_x=c.x,
                from_y=c.y,
                from_yaw=c.yaw,
                to_x=x,
                to_y=y,
                to_yaw=yaw,
                z=float(row["z"]),
                old_footprint=c.footprint,
                new_footprint=place._placed(c.local_footprint, x, y, yaw),
                shoreline_before_s_h=float(row["shoreline_before_s_h"]),
                shoreline_after_s_h=float(row["shoreline_after_s_h"]),
                child_relocations=tuple(ChildRelocation(k["name"], k["model"], *k["from_pose"], *k["to_pose"], z=k["z"]) for k in row.get("child_relocations") or ()),
                demand_class=c.demand_class,
            )
        )
    return tuple(out)


def relocation_takeover_objects(site: Site, relocations: Sequence[ObjectRelocation]) -> list[dict[str, Any]]:
    """Build `0d90ce6e` same-name scenario-object takeover entries for relocated world objects and their rigid children."""
    from arena_simulation_setup.kg import load

    from .edit import GRAPH
    from .read import read_graph

    graph_objects = dict(read_graph(site.graph).objects)
    disk_fg = site.root / GRAPH
    if disk_fg.is_file():
        for obj_name, obj_thing in read_graph(load(disk_fg)).objects.items():
            if obj_name not in graph_objects or not graph_objects[obj_name].block():
                graph_objects[obj_name] = obj_thing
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
        if "humansim" not in entry and (g_thing := graph_objects.get(rel.name)) is not None and (g_block := g_thing.block()):
            entry["humansim"] = copy.deepcopy(g_block)
        out.append(entry)
        for child in rel.child_relocations:
            cfound = world_object(site.world, child.name)
            centry: dict[str, Any] = {
                "name": child.name,
                "model": child.model,
                "pose": [round(child.to_x, 4), round(child.to_y, 4), round(child.z, 4), 0.0, 0.0, round(child.to_yaw, 4)],
            }
            if cfound is not None:
                cw_obj = cfound[0].objects[cfound[1]]
                if cw_obj.scale is not None and (cw_obj.scale.x, cw_obj.scale.y, cw_obj.scale.z) != (1.0, 1.0, 1.0):
                    centry["scale"] = [float(cw_obj.scale.x), float(cw_obj.scale.y), float(cw_obj.scale.z)]
                if cw_obj.humansim:
                    centry["humansim"] = copy.deepcopy(dict(cw_obj.humansim))
            if "humansim" not in centry and (cg_thing := graph_objects.get(child.name)) is not None and (cg_block := cg_thing.block()):
                centry["humansim"] = copy.deepcopy(cg_block)
            out.append(centry)
    return out


def inject_relocations_into_scenario(scenario_doc: Mapping[str, Any], site: Site, relocations: Sequence[ObjectRelocation]) -> dict[str, Any]:
    """Return a copy of `scenario_doc` with `0d90ce6e` takeover object entries merged into `objects`."""
    doc = copy.deepcopy(dict(scenario_doc))
    if not relocations:
        return doc
    takeovers = relocation_takeover_objects(site, relocations)
    existing_by_name = {str(o["name"]): copy.deepcopy(dict(o)) for o in (doc.get("objects") or ()) if isinstance(o, Mapping) and o.get("name") is not None}
    replaced_names = {t["name"] for t in takeovers}
    kept = [o for o in (doc.get("objects") or ()) if str((o or {}).get("name")) not in replaced_names]
    merged_takeovers: list[dict[str, Any]] = []
    for t in takeovers:
        prev = existing_by_name.get(t["name"], {})
        prev_hs = prev.get("humansim")
        new_hs = t.get("humansim")
        merged = {**prev, **t}
        if isinstance(prev_hs, Mapping) and isinstance(new_hs, Mapping):
            merged["humansim"] = {**copy.deepcopy(dict(prev_hs)), **copy.deepcopy(dict(new_hs))}
        elif isinstance(prev_hs, Mapping) and prev_hs and not new_hs:
            merged["humansim"] = copy.deepcopy(dict(prev_hs))
        merged_takeovers.append(merged)
    doc["objects"] = [*kept, *merged_takeovers]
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
        active_obstacles = [poly for key, poly in ctx.obstacles.items() if not key.endswith("#dock")]
        kept_geoms: list[BaseGeometry] = [*wall_lines, *active_obstacles, *(r.new_footprint for r in rels if not r.new_footprint.is_empty)]
        kept_tree = shapely.STRtree(kept_geoms) if kept_geoms else None
        updated = img.copy()

        if rels:
            reach = PIXEL_CLEAR_REACH * res
            pad = 0.5
            for rel in rels:
                if rel.old_footprint.is_empty:
                    continue
                x0, y0, x1, y1 = rel.old_footprint.bounds
                c0 = min(max(int(math.floor((x0 - pad - ox) / res)), 0), w - 1)
                c1 = min(max(int(math.floor((x1 + pad - ox) / res)), 0), w - 1)
                r0 = min(max(h - 1 - int(math.floor((y1 + pad - oy) / res)), 0), h - 1)
                r1 = min(max(h - 1 - int(math.floor((y0 - pad - oy) / res)), 0), h - 1)
                rows, cols = slice(r0, r1 + 1), slice(c0, c1 + 1)
                rr, cc = np.mgrid[rows, cols]
                xs = ox + (cc + 0.5) * res
                ys = oy + (h - 1 - rr + 0.5) * res
                pts = shapely.points(xs.ravel(), ys.ravel())
                near_old = shapely.dwithin(pts, rel.old_footprint, reach).reshape(rr.shape)
                if kept_tree is not None:
                    local_hits = [kept_geoms[int(idx)] for idx in kept_tree.query(shapely.box(x0 - pad - reach, y0 - pad - reach, x1 + pad + reach, y1 + pad + reach))]
                    if local_hits:
                        near_old &= ~shapely.dwithin(pts, shapely.union_all(local_hits), reach).reshape(rr.shape)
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

        occ_val = 255 if negate else 0
        for spoly in [*active_obstacles, *(r.new_footprint for r in rels)]:
            if spoly.is_empty:
                continue
            sx0, sy0, sx1, sy1 = spoly.bounds
            sc0 = min(max(int(math.floor((sx0 - ox) / res)), 0), w - 1)
            sc1 = min(max(int(math.ceil((sx1 - ox) / res)), 0), w - 1)
            sr0 = min(max(h - 1 - int(math.ceil((sy1 - oy) / res)), 0), h - 1)
            sr1 = min(max(h - 1 - int(math.floor((sy0 - oy) / res)), 0), h - 1)
            srows, scols = slice(sr0, sr1 + 1), slice(sc0, sc1 + 1)
            srr, scc = np.mgrid[srows, scols]
            sxs = ox + (scc + 0.5) * res
            sys = oy + (h - 1 - srr + 0.5) * res
            spts = shapely.points(sxs.ravel(), sys.ravel())
            inside = shapely.covers(spoly, spts).reshape(srr.shape)
            updated[srows, scols][inside] = occ_val

        cv2.imwrite(str(png), updated)
        written[lid] = png
    return written


def joint_layout_name(site: Site, plan: JointLayout) -> str:
    """World copy name `<site.key>__layout_<joint_id>` for a joint station + movable-object layout."""
    return f"{place.layout_prefix(site)}{plan.joint_id}"


def save_joint_layout(
    site: Site,
    plan: JointLayout,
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
    edited = place.apply_layout(relocated_site, plan.layout, check=check)
    saved_path = place.save_as(edited, target_name)

    has_source_map = (site.root / "map").is_dir()
    if has_source_map:
        dst_map = saved_path / "map"
        dst_map.mkdir(parents=True, exist_ok=True)
        for src_file in (site.root / "map").iterdir():
            if src_file.is_file():
                dst_file = dst_map / src_file.name
                if dst_file.exists() or dst_file.is_symlink():
                    dst_file.unlink()
                shutil.copy2(src_file, dst_file)
    if update_costmap:
        update_relocation_costmap(edited, plan.relocations, saved_path, preserve_existing_map=has_source_map)

    if scenario is not None:
        scenario = Path(scenario)
        merged = IN.crowd(plan.layout, scenario, visitor_rate_per_h)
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
    "ASA_OBJECT_KINDS",
    "MAX_FLOOR_Z_M",
    "MAX_MOVABLE_AREA_M2",
    "MAX_MOVABLE_DESK_AREA_M2",
    "MAX_MOVABLE_DESK_SPAN_M",
    "MAX_MOVABLE_HEIGHT_M",
    "MAX_MOVABLE_SPAN_M",
    "MAX_RIGID_CHILDREN",
    "MOVABLE_CATEGORIES",
    "SHORELINE_BAND_M",
    "RelocationPlace",
    "ChildRelocation",
    "ClassifiedObject",
    "JointLayout",
    "MovableCandidateSpot",
    "MovableCategory",
    "ObjectRelocation",
    "ShorelineScore",
    "apply_relocations",
    "as_groups",
    "candidate_relocations",
    "classify_by_semantics",
    "classify_site",
    "inject_relocations_into_scenario",
    "joint_id",
    "joint_layout_name",
    "load_occupancy_auto",
    "relocated_search",
    "relocation_places",
    "relocation_takeover_objects",
    "relocations_of",
    "resolve_demand_class",
    "save_joint_layout",
    "shoreline_band",
    "shoreline_exposure",
    "tokenize_open_vocab",
    "update_relocation_costmap",
]
