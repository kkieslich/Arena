"""The forecaster on crowds that pass through, and whether a forecast orders layouts as the simulation does."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
shapely = pytest.importorskip("shapely")

from arena_simulation_setup.generative.flowedit.forecast import ranking  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.maps import FlowGrid  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.model import Params, Person, Scene, Stream, layers, predict  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.streams import streams  # noqa: E402
from arena_simulation_setup.generative.flowedit.search import Occupancy  # noqa: E402

HALL = shapely.box(0, 0, 20, 6)
EAST = Stream(start=(1.0, 3.0), end=(19.0, 3.0), speed=1.0, rate=0.5)


def _scene(*passing: Stream, people: tuple[Person, ...] = (), wall: shapely.Geometry | None = None) -> Scene:
    grid = FlowGrid.from_polygons([list(HALL.exterior.coords)[:-1]])
    space = HALL.buffer(-0.3) if wall is None else HALL.buffer(-0.3).difference(wall)
    return Scene(grid=grid, free=shapely.contains_xy(space, *grid.centres(2)), sub=2, people=list(people), demands=[], needs={}, duration=600.0, streams=passing)


def _square(x: float, y: float) -> list[dict[str, float]]:
    return [{"x": x + dx, "y": y + dy} for dx, dy in ((0, 0), (2, 0), (2, 2), (0, 2))]


def test_a_stream_holds_as_many_walkers_as_come_in_while_one_walks_through() -> None:
    flow = predict(layers(_scene(EAST)), Params())
    assert flow.sum() / 600.0 == pytest.approx(0.5 * 18.0, rel=0.05)
    assert EAST.present == pytest.approx(9.0)


def test_a_detour_holds_more_walkers() -> None:
    wall = shapely.box(9.5, 0.0, 10.5, 5.0)
    straight, round_it = (predict(layers(_scene(EAST, wall=w)), Params()).sum() for w in (None, wall))
    assert round_it > 1.02 * straight


def test_a_stream_without_a_way_holds_nobody() -> None:
    assert predict(layers(_scene(EAST, wall=shapely.box(9.0, 0.0, 11.0, 6.0))), Params()).sum() == 0.0


def test_streams_and_people_are_forecast_together() -> None:
    sitter = Person(start=(10.0, 5.0), stops=((10.0, 5.0),), speed=1.0)
    both = predict(layers(_scene(EAST, people=(sitter,))), Params()).sum()
    assert both == pytest.approx(predict(layers(_scene(EAST)), Params()).sum() + 600.0, rel=1e-6)


def test_a_scenarios_sources_are_each_groups_streams() -> None:
    doc = {
        "regions": {
            "a_adult": {"type": "source", "polygon": _square(0, 0), "config": {"rate_profile": [{"t": 0, "rate": 0.6}], "agent": {"agent_type": "adult", "sink_affinity": [{"sink": "b_sink", "weight": 0.75}, {"sink": "c_sink", "weight": 0.25}]}}},
            "a_cane": {"type": "source", "polygon": _square(0, 0), "config": {"rate_profile": [{"t": 0, "rate": 0.1}], "agent": {"agent_type": "blind_white_cane", "sink_affinity": [{"sink": "b_sink", "weight": 1.0}]}}},
            "b_sink": {"type": "sink", "polygon": _square(18, 0)},
            "c_sink": {"type": "sink", "polygon": _square(18, 4)},
        }
    }
    adults = streams(doc, "adult")
    assert sum(s.rate for s in adults) == pytest.approx(0.6)
    assert sum(s.rate for s in adults if s.end[1] < 3.0) == pytest.approx(0.45)
    assert sum(s.rate for s in streams(doc, "long_cane")) == pytest.approx(0.1)
    assert streams(doc, "wheelchair") == ()


def _occupancy(density: np.ndarray) -> Occupancy:
    return Occupancy(0.0, 0.0, 1.0, density)


def test_a_layouts_score_is_its_worst_off_groups() -> None:
    even = np.full((4, 10), 0.1)
    slow = {"adult": _occupancy(even), "long_cane": _occupancy(1.5 * even)}
    base = {"adult": _occupancy(even), "long_cane": _occupancy(even)}
    assert ranking.layout_score(slow, base, None) == pytest.approx(1800.0)
    assert ranking.layout_score(base, base, shapely.box(4, 1, 6, 3)) > 0.0
    assert ranking.layout_score(base, base, None) == 0.0


def test_agreement_compares_the_layouts_of_one_building_only() -> None:
    truth = {"a": [1.0, 2.0, 3.0, 4.0], "b": [30.0, 10.0]}
    same = ranking.agreement(truth, {"a": [10.0, 20.0, 30.0, 40.0], "b": [3.0, 1.0]})
    assert (same.concordance, same.pairs, same.spearman, same.top1, same.regret) == (1.0, 7, 1.0, 1.0, 0.0)
    flat = ranking.agreement(truth, {"a": [0.0] * 4, "b": [0.0] * 2})
    assert (flat.concordance, flat.top1) == (0.5, pytest.approx((0.25 + 0.5) / 2))
    worst = ranking.agreement(truth, {"a": [4.0, 3.0, 2.0, 1.0], "b": [1.0, 3.0]})
    assert (worst.concordance, worst.spearman, worst.regret) == (0.0, -1.0, pytest.approx((3.0 + 20.0) / 2))


def test_the_change_explained_is_of_the_change_not_of_the_map() -> None:
    base = np.full((8, 8), 5.0)
    truth = base.copy()
    truth[0:4, 0:4] += 1.0
    assert ranking.change_explained(base, truth, truth) == 1.0
    assert ranking.change_explained(base, truth, base) == 0.0
    assert ranking.change_explained(base, truth, 2 * base - truth) == pytest.approx(-3.0)
