"""The Stage 2 building pool: the same seed draws the same plan, and the gate counts a second way only when it is one."""

from __future__ import annotations

import random

import numpy as np
import pytest

from arena_simulation_setup.generative.flowedit import settings as S
from arena_simulation_setup.generative.flowedit.buildings import draw, gate
from arena_simulation_setup.generative.flowedit.prefill import load_classes


def test_every_need_of_the_pool_has_a_class_with_a_dwell_and_crowd_settings() -> None:
    table, crowd = load_classes(), S.load(draw.CROWD)
    for family in draw.FAMILIES.values():
        assert 2 <= len(family.needs) <= 3
        for cls, low, high in family.needs:
            assert table[cls].block["satisfies"] and table[cls].dwell["mean"] > 0 and 2 <= low <= high
            assert all(S.need(crowd, need) for need in table[cls].block["satisfies"])


def test_the_pool_holds_every_family_twice_in_a_drawn_order() -> None:
    order = draw.pool("dev")
    assert order == draw.pool("dev")
    assert order != draw.pool("dev2")
    assert sorted(order[:8]) == [(f, 1) for f in sorted(draw.FAMILIES)] and sorted(order[8:]) == [(f, 2) for f in sorted(draw.FAMILIES)]


@pytest.mark.parametrize("family", sorted(draw.FAMILIES))
def test_a_seed_draws_the_same_valid_plan(family: str) -> None:
    for seed in range(20):
        try:
            plans = [draw.layout(draw.FAMILIES[family], "b", random.Random(f"dev:{seed}")) for _ in range(2)]
        except draw.Invalid:
            continue
        assert plans[0].world_doc() == plans[1].world_doc()
        if not plans[0].notes():
            return
    pytest.fail("no valid plan in 20 draws")


def _building(dead_end: bool) -> dict:
    """Two 3 m corridors joined by one at each end round a 14 x 6 m block, a room of two parts at either end; `dead_end`
    shuts the north one in the middle."""
    res = 0.05
    occupied = np.ones((int(13 / res), int(21 / res)), bool)

    def free(x0: float, y0: float, x1: float, y1: float) -> None:
        occupied[int(y0 / res) : int(y1 / res), int(x0 / res) : int(x1 / res)] = False

    free(0.5, 0.5, 20.5, 12.5)
    occupied[int(3.5 / res) : int(9.5 / res), int(3.5 / res) : int(17.5 / res)] = True
    if dead_end:
        occupied[int(9.5 / res) :, int(10.4 / res) : int(10.6 / res)] = True
    rooms = {"west": np.array([(0.5, 5.0), (3.5, 5.0), (3.5, 8.0), (0.5, 8.0)]), "east": np.array([(17.5, 5.0), (20.5, 5.0), (20.5, 8.0), (17.5, 8.0)])}
    return {"name": "b", "occupied": occupied, "res": res, "origin": (0.0, 0.0), "doors": [], "rooms": rooms, "spots": {}, "needs": {}}


@pytest.mark.parametrize("dead_end", [False, True])
def test_a_pair_has_a_second_way_round_the_block_only_while_it_is_open(dead_end: bool) -> None:
    (row,) = gate.pairs(_building(dead_end))
    assert row["clear"] >= gate.FITS_M
    if dead_end:
        assert row["second"] is None
    else:
        assert row["second"]["extra"] < 1.0 and row["second"]["apart"] >= gate.APART_M and row["second"]["around_m2"] > 50


def test_furniture_is_no_wall_to_go_round() -> None:
    f = _building(dead_end=False)
    f["rooms"]["all"] = np.array([(0.0, 0.0), (21.0, 0.0), (21.0, 13.0), (0.0, 13.0)])
    p = gate.Plane(f)
    assert not gate.wall_mask(p, {"all": f["rooms"]["all"]})[int(6.5 / p.res), int(10.5 / p.res)]
