"""A crowd alone, without ROS: Arena's loaders feed the engine, and a run depends on its request alone."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("rclpy")
pytest.importorskip("arena_humansim.core.agent_manager")
yaml = pytest.importorskip("yaml")

WORLD = "crowd_run_test"


def _square(x: float, y: float) -> list[dict[str, float]]:
    return [{"x": x + dx, "y": y + dy} for dx, dy in ((0, 0), (2, 0), (2, 3), (0, 3))]


def _write_world() -> Path:
    """A 24 x 5 m corridor with a docked object, walkers from its left end to its right."""
    root = Path(os.environ["ARENA_ASSETS_DIR_LOCAL"]) / "worlds" / WORLD
    (root / "scenarios" / "crowd").mkdir(parents=True, exist_ok=True)
    corners = [[0.0, 0.0], [24.0, 0.0], [24.0, 5.0], [0.0, 5.0]]
    dock = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    level = {"id": "0", "zones": [{"name": "hall", "polygon": corners}], "walls": [{"path": [*corners, corners[0]]}], "objects": [{"name": "bay", "model": "", "pose": [12.0, 1.5, 0.0], "dock": dock}]}
    (root / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [level]}))
    agent = {"agent_type": "adult", "sink_affinity": [{"sink": "right", "weight": 1.0}]}
    doc = {
        "format": "arena-scenario/2",
        "regions": {
            "left": {"type": "source", "polygon": _square(1, 1), "config": {"rate_profile": [{"t": 0.0, "rate": 0.8}], "max_concurrent": -1, "max_total": -1, "agent": agent}},
            "right": {"type": "sink", "polygon": _square(21, 1), "config": {"capacity": -1}},
        },
    }
    (root / "scenarios" / "crowd" / "scenario.yaml").write_text(yaml.safe_dump(doc))
    return root


def _request(**kwargs: object):  # noqa: ANN202
    from arena_runtime.env.crowd_run import CrowdRequest

    return CrowdRequest(**({"world": WORLD, "scenario": "crowd", "seed": 1, "warmup_s": 5.0, "seconds": 40.0, "engine": {}} | kwargs))


def _runs(out: Path, *requests: object, jobs: int = 2) -> list:
    from arena_simulation_setup.generative.flowedit.crowd_runs import CrowdRun

    from arena_runtime.env.crowd_run import run_all

    answers = run_all(list(requests), out, jobs=jobs)
    return [CrowdRun.load(answers[r.id]) for r in requests]


def test_a_run_depends_on_its_request_alone(tmp_path: Path) -> None:
    _write_world()
    (first, other), (again,) = _runs(tmp_path / "a", _request(), _request(seed=2)), _runs(tmp_path / "b", _request())
    assert len(first.trips["key"]) > 10 and np.isfinite(first.trips["ended"]).sum() > 5
    assert np.array_equal(first.flow, again.flow)
    assert np.array_equal(first.trips["ended"], again.trips["ended"], equal_nan=True)
    assert not np.array_equal(first.flow, other.flow)


def test_the_crowd_keeps_off_the_floor_of_a_parked_robot(tmp_path: Path) -> None:
    import shapely

    _write_world()
    free, parked = _runs(tmp_path, _request(), _request(parked=("bay",)))
    dock = shapely.box(11.0, 0.5, 13.0, 2.5)
    people = [run.occupancies()["adult"].people(dock.buffer(-0.5)) for run in (free, parked)]
    assert people[0] > 0.0 and people[1] == 0.0
    walkers = [set(run.trips["key"].tolist()) for run in (free, parked)]
    assert walkers[0] == walkers[1]


def test_a_failed_run_is_named_once_the_rest_are_done(tmp_path: Path) -> None:
    from arena_runtime.env.crowd_run import run_all

    _write_world()
    good, bad = _request(seconds=5.0), _request(parked=("nothing",))
    with pytest.raises(RuntimeError, match=f"1 of 2 .*{bad.id}"):
        run_all([bad, good], tmp_path)
    assert (tmp_path / f"{good.id}.npz").is_file()
    assert "'nothing'" in (tmp_path / f"{bad.id}.log").read_text()


def test_a_crowd_alone_plays_no_timeline(tmp_path: Path) -> None:
    from arena_runtime.env.crowd_host import _no_timeline
    from arena_runtime.env.crowd_run import CrowdRequest

    with pytest.raises(ValueError, match="timeline"):
        _no_timeline([object()], 1)
    _no_timeline([], 1)
    assert CrowdRequest("w", "s", 1).id != CrowdRequest("w", "s", 2).id
    assert CrowdRequest("w", "s", 1, parked=["a"]).id == CrowdRequest("w", "s", 1, parked=("a",)).id
