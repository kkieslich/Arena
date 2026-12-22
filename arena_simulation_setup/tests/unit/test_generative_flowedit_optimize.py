from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import attrs
import pytest
import yaml
from arena_simulation_setup.generative.flowedit import demand as DE
from arena_simulation_setup.generative.flowedit import furnishing, place, search
from arena_simulation_setup.generative.flowedit import infra as IN
from arena_simulation_setup.generative.flowedit import movable as MV
from arena_simulation_setup.generative.flowedit import optimize as OP
from arena_simulation_setup.generative.flowedit import recipients as RC
from arena_simulation_setup.generative.flowedit import rows as RO
from arena_simulation_setup.generative.flowedit import stations as ST
from arena_simulation_setup.generative.flowedit import trips as TR
from arena_simulation_setup.generative.flowedit.edit import Site, open_site
from arena_simulation_setup.generative.flowedit.walkway import WalkerDemand
from flowedit_corridor import build_corridor_world, group_occupancies, write_test_assets

np = pytest.importorskip("numpy")
pytest.importorskip("numba")
pytest.importorskip("scipy")
shapely = pytest.importorskip("shapely")

ENTRANCES = (
    place.Entrance("west", "building", ((1.0, 2.0),), recipients=True),
    place.Entrance("east", "building", ((19.0, 2.0),), recipients=True),
)


def _search(wdir: Path, site: Site | None = None, **more: Any) -> search.Search:
    site = site or open_site(wdir)
    keep_out = IN.keep_out(wdir / "scenarios" / "study" / "scenario.yaml")
    loading = next(s for s in place.candidate_spots(site, "loading_point") if s.valid and s.zone == "concourse" and not any(s.keep_clear.intersects(k) for k in keep_out))
    facts = place.SiteFacts(entrances=ENTRANCES, courier_access=loading.objects[0].goto)
    return search.Search(site, loading=loading, keep_out=keep_out, facts=facts, **more)


def _one_locker(space: search.Search, groups: Any, screened: bool) -> ST.OneLocker:
    return ST.OneLocker(space, groups, rate_per_h=12.0, band_m=2.0, speed_mps=search.ROBOT_SPEED_MPS)


def _scenario(wdir: Path) -> dict[str, Any]:
    return yaml.safe_load((wdir / "scenarios" / "study" / "scenario.yaml").read_text())


@pytest.fixture
def corridor(local_root: Path) -> Path:
    write_test_assets(local_root)
    place.clear_cache()
    return build_corridor_world(local_root)


def _building(wdir: Path, step_m: float = 1.0, **settings: Any) -> OP.Building:
    return OP.Building(_search(wdir), _one_locker, group_occupancies(), scenario=_scenario(wdir), step_m=step_m, settings=OP.Settings(**{"jobs": 1, "restarts": 2, "steps": 60, "margins": (1.1, 1.5), "curve": (0, 1, 2), "shortlist": 4, "rounds": 2, **settings}))


# --- the trips ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def trips(corridor: Path) -> TR.Trips:
    space = _search(corridor)
    walks = DE.site_walks(space.site, "0")
    return TR.Trips(TR.Floor.of(space.base, walks, "adult"), TR.group_flows(_scenario(corridor), ["adult"])["adult"])


def test_a_trip_on_the_empty_floor_takes_the_straight_way(trips: TR.Trips) -> None:
    start, goal = trips.floor.centres[trips.starts[0]], trips.floor.centres[trips.goals[0]]
    assert trips.empty.taut_s[0] >= math.dist(start, goal) / trips.floor.speed_mps - 1e-6
    # nearly: past the fixed pillar
    assert trips.empty.taut_s[0] <= 1.02 * math.dist(start, goal) / trips.floor.speed_mps
    assert trips.lost_s_h(trips.empty) == 0.0


def test_what_stands_in_the_way_costs_its_detour_and_what_stands_beside_it_nothing(trips: TR.Trips) -> None:
    (x0, y0), (x1, _) = trips.floor.centres[trips.starts[0]], trips.floor.centres[trips.goals[0]]
    middle = shapely.box((x0 + x1) / 2 - 0.3, y0 - 0.8, (x0 + x1) / 2 + 0.3, y0 + 0.8)
    beside = shapely.box(9.0, 7.0, 9.5, 7.5)
    across = shapely.box(3.5, 0.0, 4.0, 4.2)  # where the corridor has no alcove to go round by

    def walk(*floors: Any) -> TR.Walked:
        return trips.walk([trips.floor.covered(f) for f in floors])

    around = walk(middle)
    # round the corner of a box 1.6 m wide, its middle in the way: half its width and the body, over half the way
    off, half = 0.8 + TR.BODY_M["adult"], abs(x1 - x0) / 2
    least = 2.0 * (math.hypot(half, off) - half) / trips.floor.speed_mps
    assert least * 0.7 <= float(around.taut_s[0] - trips.empty.taut_s[0]) <= least + 1.0
    assert trips.lost_s_h(walk(beside)) == 0.0
    blocked = walk(across)
    assert trips.cut_off(blocked) == 1.0
    assert trips.lost_s_h(blocked) == pytest.approx(3600.0)


def test_trips_after_a_move_are_the_trips_walked_from_scratch(trips: TR.Trips) -> None:
    rng = np.random.default_rng(3)
    things = [trips.floor.covered(shapely.box(x, y, x + 0.6, y + 0.6)) for x, y in zip(rng.uniform(2, 18, 12), rng.uniform(0.2, 3.2, 12), strict=True)]
    walked = trips.walk(things[:6])
    for i in range(6):
        walked = trips.moved(walked, [things[i]], [things[6 + i]])
        there = things[i + 1 : i + 7]
        scratch = trips.walk(there)
        assert np.array_equal(walked.blocked, scratch.blocked)
        assert np.allclose(walked.grid_s, scratch.grid_s)


def test_each_group_walks_its_own_flows(corridor: Path) -> None:
    flows = TR.group_flows(_scenario(corridor), search.GROUPS)
    assert {f.source for f in flows["adult"].flows} == {"east_entry"}
    assert {f.source for f in flows["long_cane"].flows} == {"west_entry"}
    # no wheelchair source: the whole crowd's
    assert flows["wheelchair"] == WalkerDemand.from_scenario(_scenario(corridor))


# --- the search ---------------------------------------------------------------------------------------------------------


def test_the_search_finds_the_best_layout_of_a_small_site(corridor: Path) -> None:
    building = _building(corridor, step_m=6.0)
    assert 100 < math.prod(len(p) for p in building.poses) < 20_000
    optimizer = OP.Optimizer(building)
    reference = optimizer._stations(math.inf, quickest=True)
    best = OP.exhaustive(building, 1.5 * reference.state.seconds)
    runs = optimizer._search([OP.Run(optimizer.home, None, 1.5 * reference.state.seconds, 1000, (0, r), eject=bool(r % 2)) for r in range(4)])
    found = min((s for states, _ in runs for s in states), key=lambda s: s.rank)
    assert max(found.cost) == pytest.approx(max(best.cost), abs=OP.RESOLUTION_S_H)
    assert max(best.cost) >= optimizer._bound(1.5 * reference.state.seconds) - 1e-9


def test_the_search_says_which_movable_objects_it_leaves_out_and_why(corridor: Path) -> None:
    doc = yaml.safe_load((corridor / "world.yaml").read_text())
    # a bin that stands past every zone: the classifier calls it movable, the search has no room to move it in
    doc["levels"][0]["objects"].append({"name": "stray_bin", "model": "Common/Object/trash_bin", "pose": [30.0, 2.0, 0.0, 0.0, 0.0, 0.0]})
    (corridor / "world.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    place.clear_cache()
    settings = OP.Settings(jobs=1, restarts=1, steps=20, margins=(1.5,), curve=(0,), shortlist=1, rounds=1)
    building = OP.Building(_search(corridor), _one_locker, group_occupancies(), scenario=_scenario(corridor), step_m=6.0, settings=settings, fixed=["south_sign"])
    census = {r["name"]: r for r in building.census}
    assert census["stray_bin"]["searched"] is False and census["stray_bin"]["left_out"] == ["it lies in no zone"]
    assert census["south_sign"]["searched"] is False and census["south_sign"]["left_out"] == ["site config fixes it"]
    searched = [r for r in building.census if r["searched"]]
    assert {r["name"] for r in searched} == {c.name for c in building.objects}
    assert all(r["left_out"] == [] and isinstance(r["other_poses"], int) and 0.0 < r["in_home_zone"] <= 1.0 for r in searched)
    # the fixed architecture is no part of it
    assert "pillar_1" not in census and "hose_outlet" not in census


def test_layouts_keep_every_rule_stay_within_the_reference_and_gain_by_every_object_they_move(corridor: Path) -> None:
    building = _building(corridor)
    found = OP.Optimizer(building).run()
    assert not found.reference.relocations and not found.stations_only.relocations
    for margin, pick in found.picks.items():
        assert pick.seconds <= margin * found.reference.seconds + 1e-6
        assert pick.worst[1] >= found.bound[margin] - 0.5
    assert found.picks[1.5].worst[1] < found.stations_only.worst[1]
    assert {r.name for r in found.picks[1.5].relocations} <= {"south_bench", "south_sign", "south_bin"}
    costs = [c.rank for _, c in sorted(found.curve.items())]
    assert costs == sorted(costs, reverse=True)
    assert all(len(c.relocations) <= k for k, c in found.curve.items())
    for c in (*found.picks.values(), *found.front, *found.curve.values(), *found.shortlist):
        site = building.site_of(c)
        assert place.check_layout(site, c.layout) == []
        classified = {o.name: o for o in MV.classify_site(building.site)}
        for r in c.relocations:
            (spot,) = MV.candidate_relocations(site, classified[r.name], facts=building.search.facts, keep_out=building.search.keep_out, poses=[(r.to_x, r.to_y, r.to_yaw)])
            assert spot.valid, (r.name, spot.problems)
        record = json.loads(json.dumps(c.record()))
        assert record["layout_id"] == c.joint_id == MV.joint_id(c.layout.layout_id, MV.relocations_of(building.site, record))
        assert sum(record["terms"][t]["long_cane"] for t in OP.TERMS) == pytest.approx(c.cost["long_cane"], abs=1e-3)


def test_the_same_seed_gives_the_same_layouts_whatever_the_processes(corridor: Path) -> None:
    ids = []
    for jobs in (1, 3):
        place.clear_cache()
        found = OP.Optimizer(_building(corridor, steps=40, rounds=1, margins=(1.5,), jobs=jobs)).run()
        ids.append([c.joint_id for c in (*found.picks.values(), *found.curve.values(), *found.shortlist)])
    assert ids[0] == ids[1]


def test_a_combination_that_breaks_a_rule_on_the_site_is_not_offered_again(corridor: Path) -> None:
    building = _building(corridor, rounds=1, margins=(1.5,))
    optimizer = OP.Optimizer(building)
    reference = optimizer._stations(math.inf, quickest=True)
    run = OP.Run(optimizer.home, None, 1.5 * reference.state.seconds, 60, (0,))
    first = OP.Walk(building, run).go()[0]
    o = next(o for o, p in enumerate(first.at) if p)
    building.forbid(OP.Broken(first, ("refused",), (frozenset({("obj", o, first.at[o])}),)))
    assert all(s.at[o] != first.at[o] for s in OP.Walk(building, run).go())


def test_a_layout_that_takes_a_seat_away_is_refused(corridor: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    building = _building(corridor)
    state = OP.Optimizer(building)._stations(math.inf, quickest=True).state
    moved = next(s for p in range(1, len(building.poses[0])) if isinstance(building.certify(s := attrs.evolve(state, at=(p, 0, 0))), OP.Certified))
    building._seats = [furnishing.SeatPlace("chair", "concourse", 0.0, 0.0)]
    building._home_seats = {"chair": furnishing.Seat("chair", "concourse", walker=True, wheelchair=False)}
    monkeypatch.setattr(furnishing, "usable_seats", lambda site, level, seats: {})
    broken = building.certify(moved)
    assert isinstance(broken, OP.Broken)
    assert "chair" in broken.problems[0]
    assert ("obj", 0, moved.at[0]) in broken.why[0]


def test_the_others_make_way_for_an_object_that_stays_where_it_was_put(corridor: Path) -> None:
    site = open_site(corridor)
    known = {c.name: c for c in MV.classify_site(site)}
    bench, at = known["south_bench"], (known["south_bin"].x, 0.36, 1.5708)
    move = MV.ObjectRelocation(bench.name, bench.model, bench.category, "0", "concourse", bench.x, bench.y, bench.yaw, *at, bench.z, bench.footprint, place._placed(bench.local_footprint, *at), 0.0, 0.0)
    relaid = RO.Relaid(site, MV.apply_relocations(site, [move]), (move,), {})
    reference = OP.Optimizer(_building(corridor))._stations(math.inf, quickest=True)
    settings = OP.Settings(jobs=1, restarts=2, steps=60, margins=(1.5,), curve=(0,), shortlist=2, rounds=1)
    building = OP.Building(_search(corridor, relaid.site), _one_locker, group_occupancies(), scenario=_scenario(corridor), settings=settings, relaid=relaid)
    assert {building.objects[o].name for o in building.displaced} == {"south_bin"}
    found = OP.Optimizer(building, reference).run()
    assert found.reference is reference
    moved = {r.name for r in found.picks[1.5].relocations}
    assert "south_bin" in moved and "south_bench" not in moved
    assert set(found.change(found.picks[1.5])) == set(reference.cost)


def test_the_crowd_response_step_judges_the_shortlist(corridor: Path) -> None:
    asked: list[OP.LayoutCandidate] = []

    def respond(candidates: Any) -> list[OP.CrowdResponse]:
        asked.extend(candidates)
        # the crowd loses the more time the fewer objects move
        return [OP.CrowdResponse(group_occupancies(), {"long_cane": 500.0 - 100.0 * len(c.relocations)}) for c in candidates]

    building = _building(corridor, rounds=1, margins=(1.5,))
    found = OP.Optimizer(building).run(respond)
    assert asked and len(asked) == len(found.shortlist)
    for c in found.shortlist:
        assert c.terms["trips"]["long_cane"] == 500.0 - 100.0 * len(c.relocations)
    assert [c.rank for c in found.shortlist] == sorted(c.rank for c in found.shortlist)
    for candidate in asked:
        names = {o.name for o in candidate.site.world.levels["0"].objects}
        assert {"charger_1", "charger_2", "bay_1", "bay_2", "locker_1"} <= names


# --- lockers for the recipient entrances --------------------------------------------------------------------------------


def test_the_search_moves_objects_for_lockers_at_the_entrances_and_its_record_becomes_a_world(corridor: Path) -> None:
    space = _search(corridor, elements={"locker": DE.locker_element(outlet=False)})
    cost = DE.Cost(exposure=dict.fromkeys(search.GROUPS, 1.0))

    def stations(sp: search.Search, groups: Any, screened: bool) -> ST.EntranceLockers:
        return ST.EntranceLockers(DE.EntranceSearch(sp, ENTRANCES, reach_max_m=25.0, demand=DE.Demand(rate_per_h=3.0), groups=groups, bands=(2.0, ST.NEAR_M), screen=screened, screen_pairs=screened), 25.0, cost)

    building = OP.Building(space, stations, group_occupancies(), scenario=_scenario(corridor), settings=OP.Settings(jobs=1, restarts=1, steps=200, margins=(1.5,), curve=(0, 1), shortlist=2, rounds=1))
    pick = OP.Optimizer(building).run().picks[1.5]
    assert pick.relocations
    record = json.loads(json.dumps(pick.record()))
    assert set(record["serves"]) <= {"locker_1", "locker_2"}
    (known,) = RC.layout_records([record]).values()
    relocations = MV.relocations_of(space.site, known)
    moved = MV.relocated_search(space, relocations)
    layout = RC.layout_of(moved, known)
    assert record["layout_id"] == pick.joint_id and place.check_layout(moved.site, layout) == []
    saved = RC.save_layout(space.site, layout, corridor / "scenarios" / "study", {"study": (_scenario(corridor), {}, "a test")}, relocations=relocations)
    assert saved == RC.copy_path(space.site, layout, relocations) and saved.name.endswith(record["layout_id"])
    assert (saved / "map" / "0.png").is_file()
    objects = {o["name"]: o["pose"] for o in yaml.safe_load((saved / "world.yaml").read_text())["levels"][0]["objects"]}
    for r in relocations:
        assert objects[r.name][:2] == pytest.approx([r.to_x, r.to_y], abs=1e-3)
    assert RC.save_layout(space.site, layout, corridor / "scenarios" / "study", {"study": (_scenario(corridor), {}, "a test")}, relocations=relocations) == saved


def test_the_search_command_reports_layouts_that_move_objects(corridor: Path, tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from arena_simulation_setup.generative.flowedit import cli

    rows = [{"world": corridor.name, "stage": "s1", "planner": "p", "group": g, "x": x, "y": y, "cell_m": 0.5, "ped_seconds": 180.0 if g == "long_cane" and y < 1.0 else 20.0} for g in search.GROUPS for x in np.arange(1.25, 18.75, 0.5) for y in (0.25, 0.75, 2.25)]
    pd.DataFrame(rows).to_parquet(tmp_path / "cells.parquet")
    x, y = _search(corridor).loading.objects[0].goto
    config = {
        "site": corridor.name,
        "scenario": "study",
        "courier_access": [x, y],
        "entrances": [{"name": e.name, "type": e.type, "at": list(e.anchor)} for e in ENTRANCES],
        "fixed_objects": ["*_sign"],
        "object_groups": [["south_bench", "south_bin"]],
    }
    (tmp_path / "site.yaml").write_text(yaml.safe_dump(config))
    out = tmp_path / "report.json"
    common = ["infra", "search", "--site", str(corridor), "--site-config", str(tmp_path / "site.yaml"), "--group-occupancy", str(tmp_path / "cells.parquet"), "--reach", "25", "--margins", "1.5", "--rate", "3", "--rank", "pooled"]
    assert cli.main([*common, "--move", "all", "--steps", "30", "--restarts", "1", "--jobs", "1", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    ((first, pick), found) = (report["reaches"][0][k] for k in ("layouts", "optimized"))
    assert report["move"] == "all" and (first["role"], pick["role"]) == ("travel_optimal", "pedestrian_aware")
    assert not first.get("relocations") and pick["drive_s"] <= pick["max_drive_s"] + 1e-3
    assert max(pick["cost"].values()) <= max(found["stations_only"]["cost"].values())
    assert [c["most_moved"] for c in found["curve"]][0] == 0
    # the bench and the bin move as one, the sign not at all
    moved = {r["name"]: [c["name"] for c in r.get("child_relocations", [])] for c in found["shortlist"] for r in c.get("relocations") or []}
    assert moved in ({}, {"south_bench": ["south_bin"]})
