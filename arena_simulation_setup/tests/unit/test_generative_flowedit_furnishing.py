"""Furniture that is used together, and the floor its users need (`flowedit.furnishing`): a small office whose layouts
INFRA's search must not offer. The wrong moves are ones its first search on office_1 made."""

from __future__ import annotations

import math
from pathlib import Path

import attrs
import pytest
import yaml
from arena_simulation_setup.generative.flowedit import furnishing as F
from arena_simulation_setup.generative.flowedit import movable as MV
from arena_simulation_setup.generative.flowedit import place
from arena_simulation_setup.generative.flowedit.edit import EditType, Site, apply, open_site

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")

BACK = math.pi / 2.0

ASSETS = {
    "desk": {"face": "xy", "bounding_box": [[-0.4, 0.4], [-0.85, 0.85], [0.0, 0.75]], "tags": ["kind::table"]},
    "long_desk": {"face": "+x", "bounding_box": [[-0.4, 0.4], [-1.4, 1.4], [0.0, 0.75]], "tags": ["kind::table"]},
    "module": {"face": "xy", "bounding_box": [[-0.6, 0.6], [-0.6, 0.6], [0.0, 0.75]], "tags": ["kind::table"]},
    "chair": {"face": "+x", "bounding_box": [[-0.3, 0.3], [-0.3, 0.3], [0.0, 0.9]], "tags": ["kind::chair"]},
    "file_cabinet": {"face": "+x", "bounding_box": [[-0.35, 0.35], [-0.2, 0.2], [0.0, 1.1]], "tags": ["kind::cabinet"]},
    "shelf": {"face": "+x", "bounding_box": [[-0.3, 0.3], [-0.6, 0.6], [0.0, 1.9]], "tags": ["kind::shelf"]},
    "box": {"face": "+x", "bounding_box": [[-0.2, 0.2], [-0.15, 0.15], [0.0, 0.12]], "tags": ["kind::box"]},
    "monitor": {"face": "+x", "bounding_box": [[-0.1, 0.1], [-0.25, 0.25], [0.0, 0.4]], "tags": ["kind::equipment"]},
    "sofa": {"face": "+x", "bounding_box": [[-0.4, 0.4], [-1.0, 1.0], [0.0, 0.8]], "tags": ["kind::sofa"]},
    "post": {"face": "+x", "bounding_box": [[-0.17, 0.17], [-0.17, 1.46], [0.0, 1.0]], "tags": ["kind::barrier"]},
}

#: name, model, x, y, yaw[, z]: an office 12 x 10 m, its door in the south wall
OBJECTS = [
    ("desk_a", "desk", 4.0, 6.0, BACK),
    ("desk_b", "desk", 4.0, 6.8, BACK),
    ("chair_a", "chair", 4.0, 4.95, BACK),
    ("chair_b", "chair", 4.1, 7.8, -BACK),
    ("monitor_a", "monitor", 4.0, 6.0, BACK, 0.75),
    ("desk_c", "desk", 5.7, 6.0, BACK),
    ("chair_loose", "chair", 1.0, 2.5, 0.0),
    ("module_1", "module", 8.0, 4.0, 0.0),
    ("module_2", "module", 9.2, 4.0, 0.0),
    *((f"seat_{k}", "chair", x, y, 0.0) for k, (x, y) in enumerate([(8.0, 3.0), (9.2, 3.0), (8.0, 5.0), (9.2, 5.0)])),
    ("exec_desk", "long_desk", 11.0, 8.0, 0.0),
    ("exec_chair", "chair", 10.1, 8.0, 0.0),
    ("cabinet", "file_cabinet", 0.45, 8.0, 0.0),
    ("shelf", "shelf", 0.4, 5.0, 0.0),
    ("box_under", "box", 0.45, 5.1, 0.0),
    ("box_1", "box", 2.0, 9.5, 0.0),
    ("box_2", "box", 2.02, 9.5, 0.0, 0.12),
    ("box_3", "box", 2.0, 9.52, 0.0, 0.24),
    ("sofa", "sofa", 0.5, 1.2, 0.0),
    ("board", "monitor", 0.03, 1.2, 0.0, 0.7),
    ("post_1", "post", 6.0, 1.0, 0.0),
    ("post_2", "post", 6.0, 2.3, 0.0),
]


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Site:
    from arena_simulation_setup.generative.flowedit import generate
    from arena_simulation_setup.tree.World import FORMAT

    for cache in ("_FOOTPRINTS", "_FACES", "_UNRESOLVED"):
        monkeypatch.setattr(generate, cache, type(getattr(generate, cache))())
    for key in ("ARENA_ASSETS_DIR_LOCAL", "ARENA_ASSETS_DIR"):
        monkeypatch.setenv(key, str(tmp_path))
    for name, annotation in ASSETS.items():
        folder = tmp_path / "Office" / "Object" / name
        folder.mkdir(parents=True)
        (folder / "annotation.yaml").write_text(yaml.safe_dump(annotation))
    root = tmp_path / "worlds" / "small_office"
    root.mkdir(parents=True)
    objects = [{"name": n, "model": f"Office/{m}", "pose": [x, y, z[0] if z else 0.0, 0.0, 0.0, yaw]} for n, m, x, y, yaw, *z in OBJECTS]
    level = {
        "id": "0",
        "zones": [{"name": "office", "polygon": [[0.0, 0.0], [12.0, 0.0], [12.0, 10.0], [0.0, 10.0]]}],
        "walls": [{"path": [[0.0, 0.0], [0.0, 10.0], [12.0, 10.0], [12.0, 0.0], [0.0, 0.0]]}],
        "doors": [{"name": "door", "span": [[3.0, 0.0], [4.2, 0.0]]}],
        "objects": objects,
    }
    (root / "world.yaml").write_text(yaml.safe_dump({"format": FORMAT, "levels": [level]}))
    return open_site(root)


@pytest.fixture
def units(office: Site) -> dict[str, MV.ClassifiedObject]:
    """What the search may move, each group as one."""
    return {c.name: c for c in MV.classify_site(office) if c.is_movable}


def _parts(units: dict[str, MV.ClassifiedObject], name: str) -> set[str]:
    return next(({c.name, *c.rigid_children} for c in units.values() if name in (c.name, *c.rigid_children)), set())


def test_a_chair_goes_where_its_desk_goes(units: dict[str, MV.ClassifiedObject]) -> None:
    """office_chair_1_8_b was taken 9 m from its desk; desks back to back share a top, the next one of the row does not."""
    assert _parts(units, "chair_a") == {"desk_a", "desk_b", "chair_a", "chair_b", "monitor_a"}
    assert _parts(units, "desk_c") == {"desk_c"}
    assert _parts(units, "chair_loose") == {"chair_loose"}


def test_a_meeting_table_stays_whole_with_its_chairs(units: dict[str, MV.ClassifiedObject]) -> None:
    """meet_big_module_5, meet_big_corner_3 and four chairs were moved out of the meeting table."""
    assert _parts(units, "module_1") == {"module_1", "module_2", "seat_0", "seat_1", "seat_2", "seat_3"}


def test_a_chair_at_a_desk_that_stays_stays(units: dict[str, MV.ClassifiedObject]) -> None:
    assert "exec_chair" not in units


def test_a_box_stays_under_its_shelf_and_a_stack_goes_as_one(units: dict[str, MV.ClassifiedObject]) -> None:
    assert "box_under" not in units
    assert _parts(units, "box_3") == {"box_1", "box_2", "box_3"}


def test_a_queue_line_goes_as_one(units: dict[str, MV.ClassifiedObject]) -> None:
    assert _parts(units, "post_1") == {"post_1", "post_2"}


def test_what_hangs_on_the_wall_stays_there(units: dict[str, MV.ClassifiedObject]) -> None:
    """reception_sofa_2 took the neighbouring meeting room's board along."""
    assert _parts(units, "board") == set()


def test_a_desk_with_a_screen_needs_power(units: dict[str, MV.ClassifiedObject]) -> None:
    assert [name for name, c in units.items() if c.powered] == _leader(units, "desk_a")


def _leader(units: dict[str, MV.ClassifiedObject], name: str) -> list[str]:
    return [c.name for c in units.values() if name in (c.name, *c.rigid_children)]


def test_a_table_without_a_face_is_not_turned_askew(units: dict[str, MV.ClassifiedObject]) -> None:
    assert units["desk_c"].front_angle == 0.0


def test_a_workplace_keeps_its_movement_area(office: Site, units: dict[str, MV.ClassifiedObject]) -> None:
    """1 m deep from the desk's edge, 1.5 m wide, at each of its two seats (ASR A1.2, 5.1)."""
    (name,) = _leader(units, "desk_a")
    desk = units[name]
    assert desk.use_local is not None
    assert desk.use_local.area == pytest.approx(3.0, abs=0.01)
    spots = MV.candidate_relocations(office, desk)
    assert _kept(office, desk, spots)
    assert any("front_obstructed" in s.problems for s in spots)


def _kept(office: Site, unit: MV.ClassifiedObject, spots: list[MV.MovableCandidateSpot]) -> bool:
    """Whether the `spots` without a blocked front (some are) are those that leave the unit's users their floor."""
    room = office.world.levels["0"].zones[0].shape().buffer(0.01)
    others = shapely.union_all([(c.single or c).footprint for c in MV.classify_site(office) if c.footprint is not None and c.z_rel < 0.25 and c.name not in (unit.name, *unit.rigid_children) and c.support_parent != unit.name])
    floors = [place._placed(unit.use_local, s.x, s.y, s.yaw) for s in spots if "front_obstructed" not in s.problems]
    return bool(floors) and all(room.covers(f) and f.intersection(others).area < 0.01 for f in floors)


def test_a_cabinet_keeps_the_floor_its_drawers_open_on(office: Site, units: dict[str, MV.ClassifiedObject]) -> None:
    """storage_file_cabinet_4 was put where its drawers do not open."""
    cabinet = units["cabinet"]
    assert cabinet.use_local is not None
    floor = place._placed(cabinet.use_local, cabinet.x, cabinet.y, cabinet.yaw)
    assert floor.bounds == pytest.approx((0.8, 7.8, 1.8, 8.2), abs=0.01)
    assert _kept(office, cabinet, MV.candidate_relocations(office, cabinet))


def test_a_layout_takes_no_workplace_away(office: Site) -> None:
    seats = F.seat_places(MV.classify_site(office))
    assert {s.name for s in seats} == {"chair_a", "chair_b", "exec_chair", "seat_0", "seat_1", "seat_2", "seat_3"}
    before = F.usable_seats(office, "0", seats)
    assert all(s.walker and s.room == "office" for s in before.values())
    assert F.lost_seats(before, before) == []
    # sofas side by side from wall to wall: nobody gets past
    blocked = office
    for name in ("chair_loose", "sofa", "post_1", "post_2"):
        blocked = apply(blocked, EditType.REMOVE, f"obj:{name}", {})
    for k in range(6):
        blocked = apply(blocked, EditType.INSERT, f"obj:block_{k}", {"model": "Office/sofa", "x": 1.0 + 2.0 * k, "y": 2.0, "yaw": BACK})
    lost = F.lost_seats(before, F.usable_seats(blocked, "0", seats))
    assert any(p.startswith("chair_a in office: no way") for p in lost)


def test_a_way_too_narrow_for_a_wheelchair_costs_the_room_its_wheelchair_seats() -> None:
    seat = F.Seat("a", "office", walker=True, wheelchair=True)
    assert F.lost_seats({"a": seat}, {"a": attrs.evolve(seat, wheelchair=False)}) == ["office: a wheelchair user reaches 0 seats, 1 before"]
    assert F.lost_seats({"a": attrs.evolve(seat, wheelchair=False)}, {"a": seat}) == []
