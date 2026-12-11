"""Crowd-only runs: what they are recorded as, and how two layouts' runs compare."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("shapely")

from arena_simulation_setup.generative.flowedit.crowd_runs import GROUPS, CrowdRecorder, CrowdRun, delay, group_index, groups_of, pooled, stuck_at  # noqa: E402
from arena_simulation_setup.generative.flowedit.forecast.maps import STANDING, FlowGrid  # noqa: E402

GRID = FlowGrid.from_polygons([[(0.0, 0.0), (20.0, 0.0), (20.0, 4.0), (0.0, 4.0)]])


def _walks(walks: dict[str, tuple[str, float, float, float]], *, seconds: float = 100.0, until: float = 100.0) -> CrowdRun:
    """A run of walkers going along x at 1 m/s: key -> (agent type, arrives, spawns, ends)."""
    rec = CrowdRecorder(GRID, warmup_s=0.0, seconds=seconds)
    ids = {key: i for i, key in enumerate(walks)}
    for tick in range(1, round(until) + 1):
        here = [(key, w) for key, w in walks.items() if w[2] <= tick < w[3]]
        for key, (kind, arrived, spawned, _) in here:
            if tick == spawned:
                rec.spawned(ids[key], key=key, sink="out", agent_type=kind, arrived=arrived, t=float(tick))
        for key, (_, _, _, ended) in walks.items():
            if tick == ended:
                rec.ended(ids[key], float(tick))
        xy = np.array([[0.1 + (tick - w[2]), 2.0] for _, w in here]).reshape(-1, 2)
        rec.sample(float(tick), 1.0, [ids[key] for key, _ in here], xy, np.tile([1.0, 0.0], (len(here), 1)))
    return rec.run()


def test_agent_types_fall_into_walker_groups_by_name_or_file() -> None:
    assert [GROUPS[group_index(t)] for t in ("adult", "child", "wheelchair_electric", "/a/b/blind_white_cane.yaml")] == ["adult", "adult", "wheelchair", "long_cane"]


def test_a_run_holds_each_groups_pedestrian_seconds_after_the_warm_up() -> None:
    rec = CrowdRecorder(GRID, warmup_s=5.0, seconds=10.0)
    rec.spawned(1, key="a#0", sink="s", agent_type="wheelchair_manual", arrived=0.0, t=0.5)
    for k in range(1, 41):
        rec.sample(k * 0.5, 0.5, [1], np.array([[3.2, 1.2]]), np.array([[0.0, 0.0]]))
    run = rec.run()
    assert run.flow[GROUPS.index("wheelchair"), 2, 6, STANDING] == pytest.approx(10.0)
    assert run.flow.sum() == pytest.approx(10.0)
    maps = run.occupancies()
    assert set(maps) == {"wheelchair"} and maps["wheelchair"].present == pytest.approx(1.0)


def test_a_group_without_a_walker_yet_has_an_empty_map_where_one_is_asked_for() -> None:
    run = _walks({"a#0": ("adult", 1, 1, 12)})
    assert set(run.occupancies()) == {"adult"}
    maps = run.occupancies(["adult", "long_cane"])
    assert maps["long_cane"].present == 0.0 and maps["long_cane"].density.shape == maps["adult"].density.shape
    source = {"type": "source", "config": {"agent": {"agent_type": "blind_white_cane"}}}
    assert groups_of({"regions": {"in": source, "out": {"type": "sink"}, "more": {"type": "source"}}}) == ["adult", "long_cane"]


def test_a_run_survives_the_disk(tmp_path: Path) -> None:
    run = _walks({"a#0": ("adult", 1, 1, 12), "b#0": ("blind_white_cane", 2, 3, 200)})
    again = CrowdRun.load(run.save(tmp_path / "run.npz"))
    assert again.grid == run.grid and (again.seconds, again.warmup_s) == (run.seconds, run.warmup_s)
    assert np.allclose(again.flow, run.flow) and again.trips["key"].tolist() == ["a#0", "b#0"]
    assert again.trips["ended"][0] == 12.0 and np.isnan(again.trips["ended"][1])
    assert not list(tmp_path.glob("*.part*"))


def test_a_delay_pairs_the_same_walkers_and_counts_the_wait_to_come_in() -> None:
    before = _walks({"a#0": ("adult", 1, 1, 11), "a#1": ("adult", 5, 5, 15), "w#0": ("wheelchair_manual", 2, 2, 12)})
    after = _walks({"a#0": ("adult", 1, 1, 13), "a#1": ("adult", 5, 9, 19), "w#0": ("wheelchair_manual", 2, 2, 300)})
    found = delay(before, after)
    assert (found["adult"].pairs, found["adult"].reference_s, found["adult"].extra_s) == (2, 10.0, 3.0)
    assert found["adult"].share == pytest.approx(0.3)
    assert (found["wheelchair"].pairs, found["wheelchair"].lost) == (0, 1)
    assert delay(before, after, sources=["w"])["adult"].pairs == 0
    with pytest.raises(ValueError, match="different times"):
        delay(before, _walks({}, seconds=50.0))


def test_a_walker_that_stays_at_a_spot_is_stuck_from_when_it_came_there() -> None:
    track = [(float(t), min(t, 30.0), 0.0) for t in range(200)]
    assert stuck_at(track) == (29.0, 29.0, 0.0)
    assert stuck_at(track[:140]) is None


def test_a_run_jams_when_more_walkers_get_stuck_than_one_in_a_hundred() -> None:
    run = _walks({f"a#{i}": ("adult", 1, 1, 11) for i in range(5)})
    spot = {"key": "a#0", "group": "adult", "t": 1.0, "x": 0.0, "y": 0.0}
    run.stuck.extend([spot] * 3)
    assert not run.jammed
    run.stuck.append(spot)
    assert run.jammed


def test_pooled_runs_hold_their_mean_density() -> None:
    runs = [_walks({"a#0": ("adult", 1, 1, e)}) for e in (11, 21)]
    both = pooled(runs)
    assert both.occupancies()["adult"].present == pytest.approx(np.mean([r.occupancies()["adult"].present for r in runs]))
