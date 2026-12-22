"""Step B of the layout search by forecast, and what simulated runs answer."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
torch = pytest.importorskip("torch")

from arena_simulation_setup.generative.flowedit import crowd_corpus  # noqa: E402
from arena_simulation_setup.generative.flowedit.crowd_runs import GROUPS, CrowdRun, pooled  # noqa: E402
from arena_simulation_setup.generative.flowedit.crowd_step_b import Forecast, response  # noqa: E402
from arena_simulation_setup.generative.flowedit.edit import EditType, apply, open_site  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.maps import BINS, FlowGrid  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.model import Params  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.net import Forecaster  # noqa: E402
from arena_simulation_setup.generative.flowedit.optimize import LayoutCandidate  # noqa: E402
from arena_simulation_setup.generative.flowedit.place import Layout  # noqa: E402


def _run(grid: FlowGrid, ended: float = 60.0) -> CrowdRun:
    flow = np.random.default_rng(0).random((len(GROUPS), *grid.shape)) * grid.room_cells()[None, :, :, None]
    trips = {"group": np.array([0.0]), "arrived": np.array([310.0]), "spawned": np.array([310.0]), "ended": np.array([310.0 + ended]), "walked": np.array([50.0]), "key": np.array(["a#0"]), "sink": np.array(["b"])}
    return CrowdRun(grid, 900.0, 300.0, flow, trips)


def test_a_forecast_of_the_site_as_it_stands_is_its_simulated_map(local_root: Path) -> None:
    root = crowd_corpus.concourse("step_b", 1)
    site = open_site(root)
    base = [_run(FlowGrid.from_world(root))]
    torch.manual_seed(0)
    network = Forecaster(extra=BINS)
    network.demand_model = Params()
    moved = apply(site, EditType.INSERT, "obj:kiosk", {"model": "Hospital/Reception_Counter", "x": 20.0, "y": 0.0, "level": "0"})
    same, changed = Forecast(site, crowd_corpus.SCENARIO, base, [network], Params())([LayoutCandidate(site, Layout.of([])), LayoutCandidate(moved, Layout.of([]))])
    before = pooled(base).occupancies()
    assert set(same.density) == set(GROUPS) == set(changed.density)
    for group in GROUPS:
        assert np.allclose(same.density[group].density, before[group].density, rtol=1e-4, atol=1e-6)
        assert not np.allclose(changed.density[group].density, before[group].density, rtol=1e-4, atol=1e-6)
    assert same.delay_s_h == {}


def test_a_simulated_layout_is_answered_in_seconds_an_hour() -> None:
    grid = FlowGrid.from_polygons([[(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (0.0, 4.0)]])
    found = response([_run(grid), _run(grid)], [_run(grid, 63.0), _run(grid, 60.0)], ["adult", "wheelchair"])
    assert found.delay_s_h == {"adult": pytest.approx(0.025 * 3600.0)}
    assert set(found.density) == {"adult", "wheelchair"}
    assert found.density["adult"].present == pytest.approx(pooled([_run(grid)]).occupancies()["adult"].present)
