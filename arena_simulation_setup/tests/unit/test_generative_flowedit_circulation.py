"""The circulation routes of a building, and what may stand in them."""

from __future__ import annotations

from pathlib import Path

import pytest
import shapely
from arena_simulation_setup.generative.flowedit import circulation as CI
from arena_simulation_setup.generative.flowedit import movable as MV
from arena_simulation_setup.generative.flowedit import place
from arena_simulation_setup.generative.flowedit.edit import open_site
from arena_simulation_setup.tree.World import FORMAT, parse_world
from arena_simulation_setup.tree.World.model import Level
from flowedit_corridor import build_corridor_world, write_test_assets


def building(corridor_m: float = 4.0) -> Level:
    """A 20 m corridor with a door at each end's wall and two offices off it, one of them with a second door."""
    w = corridor_m
    return parse_world(
        {
            "format": FORMAT,
            "levels": [
                {
                    "id": "0",
                    "zones": [
                        {"name": "corridor", "polygon": [[0, 0], [20, 0], [20, w], [0, w]]},
                        {"name": "office", "polygon": [[0, w], [10, w], [10, w + 6], [0, w + 6]]},
                        {"name": "passage", "polygon": [[10, w], [20, w], [20, w + 6], [10, w + 6]]},
                    ],
                    "walls": [
                        {"path": [[0, 0], [20, 0], [20, w + 6], [0, w + 6], [0, 0]]},
                        {"path": [[0, w], [20, w]]},
                        {"path": [[10, w], [10, w + 6]]},
                    ],
                    "doors": [
                        {"name": "west", "start": [0, w / 2 - 0.6], "end": [0, w / 2 + 0.6]},
                        {"name": "east", "start": [20, w / 2 - 0.6], "end": [20, w / 2 + 0.6]},
                        {"name": "to_office", "start": [4, w], "end": [5, w]},
                        {"name": "to_passage", "start": [12, w], "end": [13, w]},
                        {"name": "out", "start": [18, w + 6], "end": [19, w + 6]},
                    ],
                }
            ],
        }
    ).levels["0"]


def test_a_corridor_keeps_its_middle_clear_from_door_to_door() -> None:
    route = CI.routes(building())
    assert route.buffer(0.1).covers(shapely.box(1.0, 1.2, 19.0, 2.8))
    assert not route.intersects(shapely.box(8.0, 0.0, 9.0, 0.8))


def test_a_room_with_one_door_is_no_way_through_and_one_with_two_is() -> None:
    route = CI.routes(building())
    assert route.intersection(shapely.box(0.5, 5.0, 9.5, 9.5)).area == pytest.approx(0.0)
    assert route.covers(shapely.LineString([(12.6, 5.5), (18.4, 9.0)]).interpolate(0.5, normalized=True))


def test_rooms_open_to_each_other_without_a_door_lead_into_each_other() -> None:
    level = parse_world(
        {
            "format": FORMAT,
            "levels": [
                {
                    "id": "0",
                    "zones": [{"name": n, "polygon": [[x, 0], [x + 8, 0], [x + 8, 4], [x, 4]]} for n, x in (("a", 0), ("b", 8), ("c", 16))],
                    "walls": [{"path": [[0, 0], [24, 0], [24, 4], [0, 4], [0, 0]]}],
                }
            ],
        }
    ).levels["0"]
    route = CI.routes(level)
    assert route.covers(shapely.Point(12.0, 2.0))
    assert not route.intersects(shapely.box(1.0, 0.0, 6.0, 4.0))
    assert CI.routes(level, [(0.0, 2.0)]).covers(shapely.Point(3.0, 2.0))


def test_an_object_goes_into_no_circulation_route_unless_it_stands_against_a_wall(local_root: Path) -> None:
    write_test_assets(local_root)
    place.clear_cache()
    site = open_site(build_corridor_world(local_root))
    bin_ = next(c for c in MV.classify_site(site) if c.name == "south_bin")
    facts = place.SiteFacts(entrances=tuple(place.Entrance(n, "building", (p,)) for n, p in (("west", (0.3, 2.1)), ("east", (19.7, 2.1)))))
    route = place.circulation_routes(site, "0", facts)
    assert route.covers(shapely.Point(10.0, 2.1))
    spots = MV.candidate_relocations(site, bin_, facts=facts, poses=[(8.0, 2.1, 0.0)])
    assert "circulation_route" in spots[0].problems
    for spot in MV.candidate_relocations(site, bin_, facts=facts):
        if spot.valid and spot.piece == -1:
            assert not spot.footprint.intersects(route)


def test_what_has_a_cable_needs_a_wall_and_safety_equipment_does_not_move() -> None:
    for model in ("Office/SM_Extinguisher", "Common/Object/first_aid_cabinet", "Common/Object/Exit_Sign", "SM_FireAlarm"):
        assert MV.classify_by_semantics(model)[0] is MV.MovableCategory.FIXED_ARCHITECTURE, model
    assert MV.classify_by_semantics("sign", tags=["kind::sign"], label="emergency exit")[0] is MV.MovableCategory.FIXED_ARCHITECTURE
