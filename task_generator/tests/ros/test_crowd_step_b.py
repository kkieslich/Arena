"""Step B of the layout search on simulated crowds: one answer per layout, against the site as it stands."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("rclpy")
pytest.importorskip("arena_humansim.core.agent_manager")
yaml = pytest.importorskip("yaml")

SITE = "step_b_test"


def _site():  # noqa: ANN202
    """A 24 x 5 m corridor walked from its left end to its right, a narrow passage beside a pillar in the middle."""
    from arena_simulation_setup.generative.flowedit.edit import open_site

    root = Path(os.environ["ARENA_ASSETS_DIR_LOCAL"]) / "worlds" / SITE
    (root / "scenarios" / "crowd").mkdir(parents=True, exist_ok=True)
    corners = [[0.0, 0.0], [24.0, 0.0], [24.0, 5.0], [0.0, 5.0]]
    (root / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [{"id": "0", "zones": [{"name": "hall", "polygon": corners}], "walls": [{"path": [*corners, corners[0]]}]}]}))
    square = lambda x: [{"x": x + dx, "y": 1.0 + dy} for dx, dy in ((0, 0), (2, 0), (2, 3), (0, 3))]  # noqa: E731
    source = {"type": "source", "polygon": square(1), "config": {"rate_profile": [{"t": 0.0, "rate": 0.5}], "max_concurrent": -1, "max_total": -1, "agent": {"agent_type": "adult", "sink_affinity": [{"sink": "right", "weight": 1.0}]}}}
    doc = {"format": "arena-scenario/2", "regions": {"left": source, "right": {"type": "sink", "polygon": square(21), "config": {"capacity": -1}}}}
    (root / "scenarios" / "crowd" / "scenario.yaml").write_text(yaml.safe_dump(doc))
    return open_site(root)


def test_a_layout_is_answered_against_the_site_as_it_stands(tmp_path: Path) -> None:
    import copy

    import attrs
    from arena_simulation_setup.generative.flowedit.crowd_step_b import Simulated
    from arena_simulation_setup.generative.flowedit.optimize import LayoutCandidate
    from arena_simulation_setup.generative.flowedit.place import Layout
    from arena_simulation_setup.shared import Position
    from arena_simulation_setup.tree.World.model import WallPath

    site = _site()
    walled = attrs.evolve(site, world=copy.deepcopy(site.world))
    (level,) = walled.world.levels.values()
    level.walls.append(WallPath([Position(12.0, 0.0), Position(12.0, 3.8)]))
    nothing = Layout.of([])
    step_b = Simulated(site, "crowd", tmp_path, jobs=3, seeds=(1,), warmup_s=5.0, seconds=60.0)
    same, round_it = step_b([LayoutCandidate(site, nothing), LayoutCandidate(walled, nothing)])
    assert same.delay_s_h["adult"] == 0.0
    assert round_it.delay_s_h["adult"] > 20.0
    assert round_it.density["adult"].present > same.density["adult"].present
    assert step_b([LayoutCandidate(walled, nothing)])[0].delay_s_h == round_it.delay_s_h
    assert len(list(tmp_path.glob("*.npz"))) == 2  # the site as it stands and the first candidate are one run
