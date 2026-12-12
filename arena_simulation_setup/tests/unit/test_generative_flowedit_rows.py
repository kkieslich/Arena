"""A room's desks in new rows."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pytest
import yaml
from arena_simulation_setup.generative.flowedit import furnishing, place
from arena_simulation_setup.generative.flowedit import movable as MV
from arena_simulation_setup.generative.flowedit import rows as RO
from arena_simulation_setup.generative.flowedit.edit import Site, open_site
from arena_simulation_setup.generative.flowedit.walkway import ONE_WAY_M, WalkerDemand

pytest.importorskip("numpy")
pytest.importorskip("scipy")
shapely = pytest.importorskip("shapely")

ASSETS = {
    "desk": {"face": "xy", "bounding_box": [[-0.4, 0.4], [-0.85, 0.85], [0.0, 0.75]], "tags": ["kind::table"]},
    "chair": {"face": "+x", "bounding_box": [[-0.3, 0.3], [-0.3, 0.3], [0.0, 0.9]], "tags": ["kind::chair"]},
    "box": {"face": "+x", "bounding_box": [[-0.2, 0.2], [-0.2, 0.2], [0.0, 0.4]], "tags": ["kind::box"]},
}
#: Two pairs of desks back to back, a chair at each, 7 m apart
DESKS = [(4.0, 5.0), (12.0, 5.0)]


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Site:
    """An office 16 x 10 m off a corridor, one door to it, and one out of it."""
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
    root = tmp_path / "worlds" / "row_office"
    root.mkdir(parents=True)
    back = math.pi / 2.0
    objects = [("bin", "box", 8.0, 9.5, 0.0)]
    for k, (x, y) in enumerate(DESKS):
        objects += [(f"desk_{k}a", "desk", x, y - 0.4, back), (f"desk_{k}b", "desk", x, y + 0.4, back), (f"chair_{k}a", "chair", x, y - 1.3, back), (f"chair_{k}b", "chair", x, y + 1.3, -back)]
    level = {
        "id": "0",
        "zones": [{"name": "office", "polygon": [[0.0, 0.0], [16.0, 0.0], [16.0, 10.0], [0.0, 10.0]]}, {"name": "corridor", "polygon": [[0.0, -3.0], [16.0, -3.0], [16.0, 0.0], [0.0, 0.0]]}],
        "walls": [{"path": [[0.0, -3.0], [16.0, -3.0], [16.0, 10.0], [0.0, 10.0], [0.0, -3.0]]}, {"path": [[0.0, 0.0], [16.0, 0.0]]}],
        "doors": [{"name": "door", "span": [[1.0, 0.0], [2.2, 0.0]]}, {"name": "exit", "span": [[0.0, -2.0], [0.0, -0.8]]}],
        "objects": [{"name": n, "model": f"Office/{m}", "pose": [x, y, 0.0, 0.0, 0.0, yaw]} for n, m, x, y, yaw in objects],
    }
    (root / "world.yaml").write_text(yaml.safe_dump({"format": FORMAT, "levels": [level]}))
    place.clear_cache()
    return open_site(root)


@pytest.fixture
def units(office: Site) -> list[MV.ClassifiedObject]:
    """The movable objects, the desk units as one each."""
    return [c for c in MV.classify_site(office) if c.is_movable]


def _desks(units: list[MV.ClassifiedObject]) -> list[MV.ClassifiedObject]:
    return [c for c in units if furnishing.is_desk(c)]


def test_the_desks_of_a_room_are_laid_out_again_together(units: list[MV.ClassifiedObject]) -> None:
    found = RO.rooms(units)
    assert list(found) == ["office"]
    assert [len({units[i].name, *units[i].rigid_children}) for i in found["office"]] == [4, 4]


def test_every_arrangement_holds_every_desk_in_rows_either_way_with_room_between_them(units: list[MV.ClassifiedObject]) -> None:
    desks = _desks(units)
    room = shapely.box(0.0, 0.0, 16.0, 10.0)
    ways = list(RO.arrangements(room, desks, shapely.Polygon()))
    assert len(ways) > 10
    turned = set()
    for slots in ways:
        floors = [place._placed(c.local_footprint, s.x, s.y, s.yaw) for c, s in zip(desks, slots, strict=True)]
        assert all(room.covers(f) for f in floors)
        turned |= {round(abs(math.sin(s.yaw))) for s in slots}
        for (a, s), (b, t) in itertools.combinations(zip(floors, slots, strict=True), 2):
            assert a.intersection(b).area < 1e-6
            if s.row == t.row:
                assert a.distance(b) < 0.3
            elif s.y != pytest.approx(t.y) and s.x != pytest.approx(t.x):
                assert a.distance(b) >= ONE_WAY_M
    assert turned == {0, 1}


def test_rows_keep_off_the_floor_that_is_taken_and_a_room_too_small_has_none(units: list[MV.ClassifiedObject]) -> None:
    desks = _desks(units)
    taken = shapely.box(0.0, 0.0, 16.0, 4.0)
    ways = list(RO.arrangements(shapely.box(0.0, 0.0, 16.0, 10.0), desks, taken))
    assert ways
    assert all(not place._overlaps(place._placed(c.local_footprint, s.x, s.y, s.yaw), taken) for slots in ways for c, s in zip(desks, slots, strict=True))
    assert not list(RO.arrangements(shapely.box(0.0, 0.0, 3.0, 3.0), desks, shapely.Polygon()))


def test_a_row_is_one_object_to_the_rules(office: Site, units: list[MV.ClassifiedObject]) -> None:
    first, second = _desks(units)
    whole, at = RO.as_row([(first, 6.0, 5.0, first.yaw), (second, 7.7, 5.0, second.yaw)])
    assert {whole.name, *whole.rigid_children} == {first.name, second.name, *first.rigid_children, *second.rigid_children}
    (spot,) = MV.candidate_relocations(office, whole, poses=[at])
    assert spot.footprint.area >= first.footprint.area + second.footprint.area - 1e-6
    assert "obstacle_overlap" not in spot.problems


def test_the_crowds_places_make_way_for_desks_and_the_others_stay() -> None:
    room = shapely.box(0.0, 0.0, 16.0, 10.0)
    places = {"at_the_desks": shapely.box(7.0, 4.0, 8.5, 5.5), "by_the_door": shapely.box(0.6, 0.6, 2.1, 2.1), "outside": shapely.box(7.0, -2.0, 8.5, -0.5)}
    desks = shapely.box(6.0, 3.0, 10.0, 7.0)
    moved = RO.give_way(places, room, desks)
    assert moved is not None and list(moved) == ["at_the_desks"]
    place_ = moved["at_the_desks"]
    assert place_.area == pytest.approx(2.25) and place_.distance(desks) >= 0.4 - 1e-6
    assert place_.centroid.distance(places["at_the_desks"].centroid) < 4.0
    assert RO.give_way(places, room, room) is None


def test_a_room_laid_out_again_keeps_its_desks_and_every_rule(office: Site, units: list[MV.ClassifiedObject]) -> None:
    demand = WalkerDemand.from_scenario(
        {
            "regions": {
                "desks": {"type": "source", "polygon": [{"x": x, "y": y} for x, y in ((7.0, 4.0), (8.5, 4.0), (8.5, 5.5), (7.0, 5.5))], "config": {"rate_profile": [{"t": 0.0, "rate": 0.01}]}},
                "out": {"type": "sink", "polygon": [{"x": x, "y": y} for x, y in ((10.0, -2.0), (11.0, -2.0), (11.0, -1.0), (10.0, -1.0))]},
            }
        }
    )
    facts = place.SiteFacts(walkers=demand)
    found = list(RO.relaid(office, "0", units, facts=facts, tries=24))
    assert found
    before = furnishing.usable_seats(office, "0", furnishing.seat_places(MV.classify_site(office)))
    for new in found:
        assert {m.name for m in new.moves} == {c.name for c in _desks(units)}
        assert len(new.site.world.levels["0"].objects) == len(office.world.levels["0"].objects)
        after = MV.classify_site(new.site)
        assert len(furnishing.seat_places(after)) == len(before) == 4
        crowd = new.crowd(demand)
        assert crowd is not None and {name for name, _ in crowd.regions} == {"desks", "out"}
        assert new.scenario({"regions": {"out": {"type": "sink", "polygon": []}}})["regions"]["out"] == {"type": "sink", "polygon": []}
        desks = [c.footprint for c in after if c.is_movable and furnishing.is_desk(c)]
        assert all(shapely.Polygon(dict(crowd.regions)["desks"]).distance(d) >= 0.35 for d in desks)
