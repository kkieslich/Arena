"""The route check's geometry: when two maps' routes differ, and whether the robot fits along them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from arena_cflow_planner.route_check import apart, clearance, read_map, route_length, verdict


def _line(*points: tuple[float, float], step: float = 0.05) -> np.ndarray:
    out = []
    for a, b in zip(points, points[1:], strict=False):
        n = max(2, round(float(np.hypot(b[0] - a[0], b[1] - a[1])) / step))
        out.append(np.linspace(a, b, n))
    return np.vstack(out)


SOUTH = _line((1, 5), (1, 1), (9, 1), (9, 5))
NORTH = _line((1, 5), (1, 9), (9, 9), (9, 5))


def test_routes_round_either_side_of_a_block_are_far_apart_and_a_shifted_one_is_not() -> None:
    assert route_length(SOUTH) == pytest.approx(16.0, abs=1e-6)
    assert apart(SOUTH, NORTH) == pytest.approx(np.hypot(4, 4), abs=0.2)
    assert apart(SOUTH, SOUTH + [0.0, 0.3]) == pytest.approx(0.3, abs=0.05)


def test_clearance_is_the_tightest_gap_away_from_the_ends() -> None:
    occupied = np.zeros((200, 200), dtype=bool)
    occupied[:, :1] = True  # a wall at x = 0, 1 m left of the start, not counted over the first metre
    occupied[0:14, 100] = True  # from below up to 0.35 m under the route at x = 5
    occupied[26:60, 100] = True  # and 0.3 m over it
    assert clearance(SOUTH, occupied, 0.05, (0.0, 0.0)) == pytest.approx(0.3, abs=0.06)


def test_an_edit_is_usable_only_when_the_maps_part_the_routes_and_the_robot_fits() -> None:
    routes = {"p_old": [SOUTH, SOUTH[::-1]], "p_hat": [NORTH, NORTH[::-1]]}
    assert verdict(routes, {"p_old": 0.7, "p_hat": 0.7}, "p_old", "p_hat", min_apart=3.5, fits=0.43) == []
    (narrow,) = verdict(routes, {"p_old": 0.3, "p_hat": 0.7}, "p_old", "p_hat", min_apart=3.5, fits=0.43)
    assert narrow.startswith("p_old: 0.30 m beside the route")
    same = verdict({"p_old": routes["p_old"], "p_hat": routes["p_old"]}, {"p_old": 0.7, "p_hat": 0.7}, "p_old", "p_hat", min_apart=3.5, fits=0.43)
    assert len(same) == 2 and all("same route" in s for s in same)


def test_a_map_is_read_from_its_lower_edge(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    pixels = np.full((4, 6), 255, dtype=np.uint8)
    pixels[3, 0] = 0  # lower left
    image.fromarray(pixels).save(tmp_path / "0.png")
    (tmp_path / "0.yaml").write_text(yaml.safe_dump({"image": "0.png", "resolution": 0.05, "origin": [-0.3, -0.2, 0]}))
    occupied, resolution, origin = read_map(tmp_path / "0.yaml")
    assert occupied[0, 0] and occupied.sum() == 1
    assert (resolution, origin) == (0.05, (-0.3, -0.2))
