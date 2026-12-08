"""Vertical-connector (elevator, stair, escalator) maintenance outage edits across flow@1, build, edit, generate, read, links and forecast."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from arena_simulation_setup.generative.flowedit import links, walkway
from arena_simulation_setup.generative.flowedit import read as R
from arena_simulation_setup.generative.flowedit import settings as S
from arena_simulation_setup.generative.flowedit.edit import EditType, apply, open_site, save
from arena_simulation_setup.generative.flowedit.forecast import raster as FR
from arena_simulation_setup.generative.flowedit.forecast.maps import FlowGrid
from arena_simulation_setup.generative.flowedit.forecast.model import Params, layers, predict
from arena_simulation_setup.generative.flowedit.forecast.scene import base_people, scene_of
from arena_simulation_setup.generative.flowedit.generate import generate, spare_connectors
from arena_simulation_setup.kg import Scene, write
from arena_simulation_setup.shared import Obstacle
from arena_simulation_setup.tree.World.view import WorldView

pytest.importorskip("scipy")
pytestmark = pytest.mark.usefixtures("local_root")

HOSPITAL = Path(__file__).resolve().parents[2] / "worlds" / "hospital_1"
DISPENSER = {"face": "+x", "bounding_box": [[-0.2, 0.2], [-0.17, 0.17], [0.0, 1.49]]}
LINE = {"type": "line", "params": {"base_step": 1.0, "front_offset": 0.8}}


def _asset(root: Path, model: str, annotation: dict[str, Any]) -> None:
    directory = root / Obstacle.parse({"name": "probe", "model": model, "pose": [0.0, 0.0, 0.0]}).model.relpath()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "annotation.yaml").write_text(yaml.safe_dump(annotation))


def _two_level_elevator_world(tmp_path: Path, *, two_elevators: bool = True) -> Path:
    """Two stacked levels ('0' and '1', level '1' shifted +20 m in x) joined by one or two elevators, fountain on level '1'."""
    root = tmp_path / ("elev_two" if two_elevators else "elev_one")
    _asset(root / "assets", "Common/fountain", DISPENSER)
    elev_0 = [
        {"name": "elev_a", "position": [9.0, 2.0], "size": [2.0, 2.0, 2.4], "door_side": "-x", "destinations": ["elev_a_top"]},
    ]
    elev_1 = [
        {"name": "elev_a_top", "position": [9.0, 2.0], "size": [2.0, 2.0, 2.4], "door_side": "-x", "destinations": ["elev_a"]},
    ]
    zones_0 = [
        {"name": "lobby_0", "polygon": [[0, 0], [8, 0], [8, 9], [0, 9]]},
        {"name": "elev_a_cabin", "polygon": [[8, 1], [10, 1], [10, 3], [8, 3]], "floor": False},
    ]
    zones_1 = [
        {"name": "lobby_1", "polygon": [[0, 0], [8, 0], [8, 9], [0, 9]]},
        {"name": "elev_a_top_cabin", "polygon": [[8, 1], [10, 1], [10, 3], [8, 3]], "floor": False},
    ]
    walls_0 = [{"path": [[0, 0], [8, 0], [8, 1]]}, {"path": [[8, 3], [8, 9], [0, 9], [0, 0]]}]
    if two_elevators:
        elev_0.append({"name": "elev_b", "position": [9.0, 7.0], "size": [2.0, 2.0, 2.4], "door_side": "-x", "destinations": ["elev_b_top"]})
        elev_1.append({"name": "elev_b_top", "position": [9.0, 7.0], "size": [2.0, 2.0, 2.4], "door_side": "-x", "destinations": ["elev_b"]})
        zones_0.append({"name": "elev_b_cabin", "polygon": [[8, 6], [10, 6], [10, 8], [8, 8]], "floor": False})
        zones_1.append({"name": "elev_b_top_cabin", "polygon": [[8, 6], [10, 6], [10, 8], [8, 8]], "floor": False})
        walls_0 = [
            {"path": [[0, 0], [8, 0], [8, 1]]},
            {"path": [[8, 3], [8, 6]]},
            {"path": [[8, 8], [8, 9], [0, 9], [0, 0]]},
        ]
    fountain = {
        "name": "fountain",
        "model": "Common/fountain",
        "pose": [0.4, 2.0, 0.0],
        "humansim": {"type": "fountain", "capacity": 1, "satisfies": {"thirst": 100.0}, "formation": LINE},
    }
    doc = {
        "format": "arena-world/2",
        "levels": [
            {"id": "0", "zones": zones_0, "walls": walls_0, "elevators": elev_0},
            {"id": "1", "elevation": 4.0, "zones": zones_1, "walls": walls_0, "elevators": elev_1, "objects": [fountain]},
        ],
    }
    kg = Scene(["core@2", "space@1", "flow@1"])
    for ent in ("room:lobby_0", "room:lobby_1", "obj:fountain"):
        kg.add_entity(ent)
    kg.add_fact("room:lobby_0", "has_purpose", "purpose:break")
    kg.add_fact("room:lobby_1", "has_purpose", "purpose:work")
    kg.add_fact("obj:fountain", "dwells", 10.0)
    kg.add_fact("obj:fountain", "affords", "interaction:DRINK")
    root.mkdir(parents=True, exist_ok=True)
    (root / "world.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    write(kg, root / "kg.yaml")
    (root / "level_origins.yaml").write_text(yaml.safe_dump({"0": [0.0, 0.0], "1": [20.0, 0.0]}))
    WorldView(root).save(WorldView(root).load())
    return root


def _side_by_side_escalator_world(tmp_path: Path, *, with_backup_stair: bool = True) -> Path:
    """Single-level side-by-side concourse and deck joined by one-way up/down escalators and an optional two-way stair."""
    root = tmp_path / ("esc_with_stair" if with_backup_stair else "esc_only")
    _asset(root / "assets", "Common/fountain", DISPENSER)
    escalators: list[dict[str, Any]] = [
        {
            "name": "esc_up",
            "mouth": [8.0, 2.0],
            "to": "0",
            "rise": 3.0,
            "size": [6.0, 1.2],
            "mouth_side": "-x",
            "direction": "up",
            "speed": 0.5,
        },
        {
            "name": "esc_down",
            "mouth": [8.0, 4.5],
            "to": "0",
            "rise": 3.0,
            "size": [6.0, 1.2],
            "mouth_side": "-x",
            "direction": "down",
            "speed": 0.5,
        },
    ]
    stairs: list[dict[str, Any]] = []
    if with_backup_stair:
        stairs.append(
            {
                "name": "stair_bak",
                "mouth": [8.0, 7.0],
                "to": "0",
                "rise": 3.0,
                "size": [6.0, 1.4],
                "mouth_side": "-x",
            }
        )
    fountain = {
        "name": "fountain",
        "model": "Common/fountain",
        "pose": [21.5, 2.0, math.pi],
        "humansim": {"type": "fountain", "capacity": 1, "satisfies": {"thirst": 100.0}, "formation": LINE},
    }
    level = {
        "id": "0",
        "zones": [
            {"name": "concourse", "polygon": [[0, 0], [8, 0], [8, 9], [0, 9]]},
            {"name": "deck", "polygon": [[14, 0], [22, 0], [22, 9], [14, 9]]},
        ],
        "walls": [
            {"path": [[0, 0], [8, 0]]},
            {"path": [[8, 9], [0, 9], [0, 0]]},
            {"path": [[14, 0], [22, 0], [22, 9], [14, 9]]},
        ],
        "escalators": escalators,
        **({"stairs": stairs} if stairs else {}),
        "objects": [fountain],
    }
    kg = Scene(["core@2", "space@1", "flow@1"])
    for ent in ("room:concourse", "room:deck", "obj:fountain"):
        kg.add_entity(ent)
    kg.add_fact("room:concourse", "has_purpose", "purpose:break")
    kg.add_fact("room:deck", "has_purpose", "purpose:work")
    kg.add_fact("obj:fountain", "dwells", 10.0)
    kg.add_fact("obj:fountain", "affords", "interaction:DRINK")
    root.mkdir(parents=True, exist_ok=True)
    (root / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [level]}, sort_keys=False))
    write(kg, root / "kg.yaml")
    WorldView(root).save(WorldView(root).load())
    return root


def test_elevator_outage_edit_roundtrips_and_rejects_total_floor_disconnection(tmp_path: Path) -> None:
    site = open_site(_two_level_elevator_world(tmp_path, two_elevators=True))
    assert spare_connectors(site) == ["elevator:elev_a", "elevator:elev_a_top", "elevator:elev_b", "elevator:elev_b_top"]

    edited = apply(site, EditType.ACCESS, "elevator:elev_a", {"locked": True})
    assert any(f.subject == "elevator:elev_a" and f.verb == "gated" and f.object is True for f in edited.graph.facts)
    elev_a = next(e for e in edited.world.levels["0"].elevators if e.name == "elev_a")
    assert elev_a.accept_outside_calls is False

    # Gating the sole remaining open elevator between Floor 0 and Floor 1 is refused.
    with pytest.raises(ValueError, match="disconnects active routes"):
        apply(edited, EditType.ACCESS, "elevator:elev_b", {"locked": True})

    # Round-trip save -> open_site -> WorldView.load -> ungate.
    saved = save(edited)
    WorldView(saved).load()
    reopened = open_site(saved)
    assert any(f.subject == "elevator:elev_a" and f.verb == "gated" and f.object is True for f in reopened.graph.facts)
    restored = apply(reopened, EditType.ACCESS, "elevator:elev_a", {"remove": True})
    assert not any(f.subject == "elevator:elev_a" and f.verb == "gated" for f in restored.graph.facts)
    assert next(e for e in restored.world.levels["0"].elevators if e.name == "elev_a").accept_outside_calls is True

    # read.py compiles closed elevator cabins (`open: False, belt: 0.0`) while keeping backup elevator open.
    result = R.read(edited, {"count": 4, "entrances": {"rate": 0.0}}, seed=1, base=site)
    tz = {z["name"]: z for z in result.teleport_zones}
    assert tz["elev_a"]["open"] is False and tz["elev_a"]["belt"] == 0.0
    assert tz["elev_a_top"]["open"] is False and tz["elev_a_top"]["belt"] == 0.0
    assert tz["elev_b"]["open"] is True and tz["elev_b_top"]["open"] is True


def test_escalator_outage_respects_directed_reachability_and_emits_closed_zones(tmp_path: Path) -> None:
    # Without a backup stair, closing the sole up-escalator disconnects concourse -> deck even though esc_down runs back.
    one_way_only = open_site(_side_by_side_escalator_world(tmp_path, with_backup_stair=False))
    assert spare_connectors(one_way_only) == []
    with pytest.raises(ValueError, match="disconnects active routes"):
        apply(one_way_only, EditType.ACCESS, "stair:esc_up_bottom", {"locked": True})

    # With a backup two-way staircase, closing esc_up_bottom is valid and sampled by `generate`.
    site = open_site(_side_by_side_escalator_world(tmp_path, with_backup_stair=True))
    assert "stair:esc_up_bottom" in spare_connectors(site)
    chains = generate(site, seed=0, per_type=3, types=[EditType.ACCESS])
    assert chains and all(c.site.edits[0].target.startswith("stair:") for c in chains)

    edited = apply(site, EditType.ACCESS, "stair:esc_up_bottom", {"locked": True})
    saved = save(edited)
    WorldView(saved).load()
    reopened = open_site(saved)
    assert any(f.subject == "stair:esc_up_bottom" and f.verb == "gated" and f.object is True for f in reopened.graph.facts)

    # links.site_links & walkway.links_of close both halves of the gated escalator and route over stair_bak + esc_down.
    slinks = {z["name"]: z for z in links.site_links(reopened, "0")}
    assert slinks["esc_up_bottom"]["open"] is False and slinks["esc_up_bottom"]["belt"] == 0.0
    assert slinks["esc_up_top"]["open"] is False and slinks["esc_up_top"]["belt"] == 0.0
    assert slinks["stair_bak_bottom"]["open"] is True and slinks["esc_down_top"]["open"] is True
    active_rides = {lnk.name for lnk in walkway.links_of(slinks.values())}
    assert "esc_up_bottom>esc_up_top" not in active_rides
    assert {"esc_down_top>esc_down_bottom", "stair_bak_bottom>stair_bak_top", "stair_bak_top>stair_bak_bottom"} <= active_rides

    # read.py emits the t=0 escalator stop timeline and renders valid format-2 scenario YAML.
    result = R.read(reopened, {"count": 4, "entrances": {"rate": 0.0}}, seed=0, base=site)
    assert result.doc["timeline"] == [
        {
            "at": 0.0,
            "set": [
                {"entity": "esc_up_bottom", "field": "running", "value": "false"},
                {"entity": "esc_up_top", "field": "running", "value": "false"},
            ],
        }
    ]
    tz = {z["name"]: z for z in result.teleport_zones}
    assert tz["esc_up_bottom"]["open"] is False and tz["esc_up_bottom"]["belt"] == 0.0
    rendered = R.render(result, "flowedit_outage")
    assert "running" in rendered["scenario.yaml"]


def test_scenario_teleport_zones_compile_with_open_false_and_zero_belt_when_gated(tmp_path: Path) -> None:
    root = tmp_path / "tz_world"
    _asset(root / "assets", "Common/fountain", DISPENSER)
    level = {
        "id": "0",
        "zones": [
            {"name": "west", "polygon": [[0, 0], [6, 0], [6, 6], [0, 6]]},
            {"name": "east", "polygon": [[12, 0], [18, 0], [18, 6], [12, 6]]},
        ],
        "walls": [
            {"path": [[0, 0], [6, 0], [6, 6], [0, 6]], "closed": True},
            {"path": [[12, 0], [18, 0], [18, 6], [12, 6]], "closed": True},
        ],
    }
    (root / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [level]}))
    tz = [
        {
            "name": "esc_a_in",
            "kind": "escalator",
            "destinations": ["esc_a_out"],
            "entry": {"x": 5.2, "y": 1.5, "theta": 0.0},
            "wait": {"x": 4.6, "y": 1.5, "theta": 0.0},
            "hold": {"x": 5.6, "y": 1.5, "theta": 0.0},
            "footprint": [{"x": 5.0, "y": 1.0}, {"x": 5.95, "y": 1.0}, {"x": 5.95, "y": 2.0}, {"x": 5.0, "y": 2.0}],
            "open": True,
            "belt": 0.5,
        },
        {
            "name": "esc_a_out",
            "kind": "escalator",
            "destinations": ["esc_a_in"],
            "entry": {"x": 12.8, "y": 1.5, "theta": 3.14159},
            "wait": {"x": 13.4, "y": 1.5, "theta": 3.14159},
            "hold": {"x": 12.4, "y": 1.5, "theta": 3.14159},
            "footprint": [{"x": 12.05, "y": 1.0}, {"x": 13.0, "y": 1.0}, {"x": 13.0, "y": 2.0}, {"x": 12.05, "y": 2.0}],
            "open": True,
            "belt": 0.5,
        },
        {
            "name": "stair_b_in",
            "kind": "stairs",
            "destinations": ["stair_b_out"],
            "entry": {"x": 5.2, "y": 4.5, "theta": 0.0},
            "wait": {"x": 4.6, "y": 4.5, "theta": 0.0},
            "hold": {"x": 5.6, "y": 4.5, "theta": 0.0},
            "footprint": [{"x": 5.0, "y": 4.0}, {"x": 5.95, "y": 4.0}, {"x": 5.95, "y": 5.0}, {"x": 5.0, "y": 5.0}],
            "open": True,
            "belt": 0.0,
        },
        {
            "name": "stair_b_out",
            "kind": "stairs",
            "destinations": ["stair_b_in"],
            "entry": {"x": 12.8, "y": 4.5, "theta": 3.14159},
            "wait": {"x": 13.4, "y": 4.5, "theta": 3.14159},
            "hold": {"x": 12.4, "y": 4.5, "theta": 3.14159},
            "footprint": [{"x": 12.05, "y": 4.0}, {"x": 13.0, "y": 4.0}, {"x": 13.0, "y": 5.0}, {"x": 12.05, "y": 5.0}],
            "open": True,
            "belt": 0.0,
        },
    ]
    (root / "scenarios" / "twin").mkdir(parents=True)
    (root / "scenarios" / "twin" / "scenario.yaml").write_text(yaml.safe_dump({"format": "arena-scenario/2", "teleport_zones": tz}))
    WorldView(root).save(WorldView(root).load())

    site = open_site(root, "twin")
    edited = apply(site, EditType.ACCESS, "stair:esc_a_in", {"locked": True})
    result = R.read(edited, {"count": 2, "entrances": {"rate": 0.0}}, seed=0, base=site)
    compiled = {z["name"]: z for z in result.doc["teleport_zones"]}
    assert compiled["esc_a_in"]["open"] is False and compiled["esc_a_in"]["belt"] == 0.0
    assert compiled["stair_b_in"]["open"] is True


def test_forecaster_reroutes_around_gated_connector_and_preserves_27_channel_single_floor_invariance(tmp_path: Path) -> None:
    # 1. Exact channel count (13 + 5 + 9 = 27) and clean single-floor behavior on hospital_1.
    assert len(FR.CHANNELS) == 13 and len(FR.NEED_CHANNELS) == 5
    h_site = open_site(HOSPITAL, "queue")
    cfg = S.load({"count": 6, "entrances": {"rate": 0.0}})
    h_grid = FlowGrid.from_world(HOSPITAL)
    h_people = base_people(h_site, cfg, crowd_seeds=(1000, 1001))
    h_scene = scene_of(h_site, cfg, 120.0, grid=h_grid, people=h_people)
    assert h_scene.links == ()
    h_raster = FR.raster(h_site, h_scene, cfg)
    h_pred = predict(layers(h_scene), Params())
    assert h_raster.channels.shape[0] + h_raster.need_channels.shape[1] + h_pred.shape[2] == 27
    expected_doors = tuple(d.name for d in h_site.world.levels["0"].doors)
    assert h_raster.nodes["door"].names == expected_doors

    # 2. Connector outage rerouting on the 2-level elevator world (elev_a near fountain at y=2, elev_b backup at y=7).
    base = open_site(_two_level_elevator_world(tmp_path, two_elevators=True))
    edited = apply(base, EditType.ACCESS, "elevator:elev_a", {"locked": True})
    grid = FlowGrid.from_world(base.root)
    people = base_people(base, cfg, crowd_seeds=(1000, 1001))

    sc_before = scene_of(base, cfg, 180.0, grid=grid, people=people)
    sc_after = scene_of(edited, cfg, 180.0, grid=grid, people=people)
    assert any(lnk.name.startswith("elev_a>") for lnk in sc_before.links)
    assert not any(lnk.name.startswith("elev_a>") for lnk in sc_after.links)
    assert any(lnk.name.startswith("elev_b>") for lnk in sc_after.links)

    ras_before = FR.raster(base, sc_before, cfg)
    ras_after = FR.raster(edited, sc_after, cfg)
    assert ras_after.channels.shape[0] == 13 and ras_after.need_channels.shape[1] == 5
    door_idx = ras_after.nodes["door"].names.index("elev_a")
    assert tuple(ras_before.nodes["door"].x[door_idx, :2].tolist()) == (1.0, 0.0)
    assert tuple(ras_after.nodes["door"].x[door_idx, :2].tolist()) == (0.0, 1.0)

    locked_ch = FR.CHANNELS.index("locked")
    door_ch = FR.CHANNELS.index("door")
    assert float(ras_after.channels[locked_ch].sum()) > float(ras_before.channels[locked_ch].sum())
    assert float(ras_after.channels[door_ch].sum()) < float(ras_before.channels[door_ch].sum())

    # Walking distance to fountain (`near` = exp(-d / NEAR_M)) near elev_a's doorway on Floor 0 drops when elev_a closes.
    near_ch = FR.NEED_CHANNELS.index("near")
    i0, j0, ok = grid.index(7.0, 2.0)
    assert bool(ok)
    assert float(ras_after.need_channels[0, near_ch, int(i0), int(j0)]) < float(ras_before.need_channels[0, near_ch, int(i0), int(j0)])

    # Demand-model forecast shifts flow mass away from elev_a's approach (y <= 4.5) towards elev_b's approach (y > 4.5).
    pred_before = predict(layers(sc_before), Params())
    pred_after = predict(layers(sc_after), Params())
    xs, ys = grid.centres()
    near_b = (xs >= 5.0) & (xs <= 8.5) & (ys >= 5.0)
    assert float(pred_after[:, :, :-1][near_b].sum()) > float(pred_before[:, :, :-1][near_b].sum())
    assert not np.allclose(pred_before, pred_after)
