"""INFRA's trips on a floor of two rooms joined by a corridor: the way HumanSim's planner takes (at the planning width
where there is one), the wait where walkers take turns, and the share of the trips without a planning way."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from arena_simulation_setup.generative.flowedit import trips as TR
from arena_simulation_setup.generative.flowedit.walkway import Flow, WalkerDemand

np = pytest.importorskip("numpy")
pytest.importorskip("numba")
pytest.importorskip("scipy")
shapely = pytest.importorskip("shapely")

RES = 0.05
#: The corridor's middle line, on a row of cell centres [m]
MID_Y = 2.475


def _base(corridor_m: float) -> Any:  # noqa: ANN401 - a NavrBase stand-in
    """Rooms of 4 x 4 m at x 0.5-4.5 and 12.5-16.5, joined by a corridor `corridor_m` wide about `MID_Y`."""
    height, width = 100, 340
    free = np.zeros((height, width), dtype=bool)

    def open_(x0: float, x1: float, y0: float, y1: float) -> None:
        # rows count down from the top: a cell's centre lies at y = (height - row - 0.5) * RES
        c0, c1 = round(x0 / RES), round(x1 / RES)
        r0, r1 = round(height - y1 / RES), round(height - y0 / RES)
        free[r0:r1, c0:c1] = True

    open_(0.5, 4.5, 0.5, 4.5)
    open_(12.5, 16.5, 0.5, 4.5)
    open_(4.5, 12.5, MID_Y + RES / 2 - corridor_m / 2, MID_Y + RES / 2 + corridor_m / 2)
    return SimpleNamespace(occupied=~free, resolution=RES, origin=(0.0, 0.0))


def _no_links() -> Any:  # noqa: ANN401 - a Walks stand-in
    """The walks of a floor without stairs or escalators."""
    return SimpleNamespace(links=(), floor=None)


def _demand(east_per_h: float, west_per_h: float) -> WalkerDemand:
    def ring(x: float) -> tuple[tuple[float, float], ...]:
        return tuple((float(a), float(b)) for a, b in shapely.box(x - 0.1, MID_Y - 0.1, x + 0.1, MID_Y + 0.1).exterior.coords)[:-1]

    regions = (("west", ring(1.0)), ("east", ring(16.0)))
    return WalkerDemand(regions, (Flow("west", "east", east_per_h / 3600.0), Flow("east", "west", west_per_h / 3600.0)))


def _trips(corridor_m: float, group: str = "wheelchair", east_per_h: float = 60.0, west_per_h: float = 120.0, *, crowd: bool = True) -> TR.Trips:
    trips = TR.Trips(TR.Floor.of(_base(corridor_m), _no_links(), group), _demand(east_per_h, west_per_h))
    if crowd:
        TR.crowd([trips], [trips.empty])
    return trips


def _east(trips: TR.Trips) -> int:
    """The trip from the west room to the east room."""
    return int(np.flatnonzero(trips.floor.centres[trips.starts, 0] < trips.floor.centres[trips.goals, 0])[0])


def _stretches(trips: TR.Trips, p: int) -> list[float]:
    """The lengths of the stretches trip `p` takes by turns on the empty floor: the runs of its way off the planning
    floor, two less than `turn_room_m` apart one [m]."""
    rows, cols = trips.ways()[p]
    off = ~trips.floor.roomy[trips.floor.ids[rows, cols]]
    room = TR.turn_room_m(trips.floor.group)
    out: list[float] = []
    pending = None
    for i in range(len(rows)):
        step = TR.CELL_M * math.hypot(rows[i] - rows[i - 1], cols[i] - cols[i - 1]) if i else 0.0
        if pending is not None:
            pending += step
        if not off[i]:
            continue
        if pending is not None and pending < room:
            out[-1] += pending
        else:
            out.append(TR.CELL_M)
        pending = 0.0
    return out


def test_the_planning_clearance_and_the_room_to_wait_in_are_humansims() -> None:
    assert TR.plan_m("wheelchair") == pytest.approx(0.6)
    assert TR.plan_m("adult") == pytest.approx(0.5)
    # TURN_HOLD and half a wheelchair's 1.1 m, an adult's radius
    assert TR.turn_room_m("wheelchair") == pytest.approx(1.55)
    assert TR.turn_room_m("adult") == pytest.approx(1.25)


def test_a_corridor_narrower_than_the_planning_width_is_taken_by_turns_and_waits_for_those_coming_the_other_way() -> None:
    alone, met = _trips(1.0, crowd=False), _trips(1.0)
    p = _east(met)
    assert not met.empty.planned.any()
    assert met.unplanned(met.empty) == 1.0
    stretches = _stretches(met, p)
    # the 8 m corridor and its mouths, and the trip's ends near the rooms' end walls
    assert 8.0 < max(stretches) < 9.5
    waits = met.empty.taut_s - alone.empty.taut_s
    v = met.floor.speed_mps
    # the trip east meets the walkers going west, 120 an hour, and the other way round
    assert waits[p] == pytest.approx(120.0 / 3600.0 / v**2 * sum(x**2 for x in stretches) / 2.0)
    assert waits[1 - p] == pytest.approx(60.0 / 3600.0 / v**2 * sum(x**2 for x in _stretches(met, 1 - p)) / 2.0)
    # walkers going the same way are no one to wait for
    assert _trips(1.0, west_per_h=0.0).empty.taut_s[p] == pytest.approx(alone.empty.taut_s[p])


def test_a_corridor_of_the_planning_width_is_a_planning_way_without_waits() -> None:
    met, alone = _trips(1.4), _trips(1.4, crowd=False)
    assert met.empty.planned.all()
    assert met.unplanned(met.empty) == 0.0
    assert np.allclose(met.empty.taut_s, alone.empty.taut_s)


def test_what_narrows_a_corridor_below_the_planning_width_sends_wheelchairs_down_it_by_turns_but_not_adults() -> None:
    # a box against the wall leaves the 1.4 m corridor (y 1.8-3.2) 1.1 m: under a wheelchair's 1.2 m, over an adult's 1.0 m
    box = shapely.box(7.5, 2.9, 9.5, 3.3)
    chairs, adults = _trips(1.4), _trips(1.4, "adult")
    narrowed = chairs.walk([chairs.floor.covered(box)])
    assert chairs.unplanned(narrowed) == 1.0
    assert chairs.lost_s_h(narrowed) > 0.0
    assert adults.unplanned(adults.walk([adults.floor.covered(box)])) == 0.0
    # the box taken away again: the planning way is back
    back = chairs.moved(narrowed, [chairs.floor.covered(box)], ())
    assert back.planned.all()
    assert np.allclose(back.taut_s, chairs.empty.taut_s)


@pytest.mark.parametrize("corridor_m", [1.0, 1.4])
def test_trips_after_a_move_are_the_trips_walked_from_scratch_with_turns_and_planning_ways(corridor_m: float) -> None:
    trips = _trips(corridor_m)
    rng = np.random.default_rng(5)
    xs, ys = rng.uniform(1.0, 15.5, 12), rng.uniform(MID_Y - 0.8, MID_Y + 0.6, 12)
    things = [trips.floor.covered(shapely.box(x, y, x + 0.4, y + 0.3)) for x, y in zip(xs, ys, strict=True)]
    walked = trips.walk(things[:6])
    for i in range(6):
        walked = trips.moved(walked, [things[i]], [things[6 + i]])
        scratch = trips.walk(things[i + 1 : i + 7])
        assert np.array_equal(walked.blocked, scratch.blocked)
        assert np.array_equal(walked.near, scratch.near)
        assert np.array_equal(walked.planned, scratch.planned)
        assert np.allclose(walked.grid_s, scratch.grid_s)
        assert np.allclose(walked.taut_s, scratch.taut_s)
