"""Edit Generator v4 checks (`#178`): doorway-throat queues, narrow < 0.9 m pockets, robot endpoint clearance, and costmap stamping."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import PIL.Image
import pytest
import yaml
from arena_simulation_setup.generative.flowedit.edit import EditType, Site, apply, open_site, save
from arena_simulation_setup.generative.flowedit.generate import Spots, generate, queue_refusal, refusal
from arena_simulation_setup.shared import Obstacle
from arena_simulation_setup.tree.World.view import WorldView

pytest.importorskip("scipy")
pytestmark = pytest.mark.usefixtures("local_root")

DISPENSER = {"face": "+x", "bounding_box": [[-0.2, 0.2], [-0.17, 0.17], [0.0, 1.49]]}
DESK = {"bounding_box": [[-0.6, 0.6], [-0.5, 0.5], [0.0, 0.8]]}
LINE = {"type": "line", "params": {"base_step": 1.0, "front_offset": 0.8}}


def _asset(root: Path, model: str, annotation: dict[str, Any]) -> None:
    directory = root / Obstacle.parse({"name": "probe", "model": model, "pose": [0.0, 0.0, 0.0]}).model.relpath()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "annotation.yaml").write_text(yaml.safe_dump(annotation))


def _world(
    tmp_path: Path,
    *,
    extra_walls: list[list[list[float]]] | None = None,
    robots: list[dict[str, Any]] | None = None,
) -> Site:
    root = tmp_path / "v4_world"
    _asset(root / "assets", "Common/fountain", DISPENSER)
    _asset(root / "assets", "Common/desk", DESK)
    walls = [
        {"path": [[0, 0], [14, 0], [14, 8], [0, 8]], "closed": True},
        {"path": [[6, 0], [6, 8]]},
        *({"path": w} for w in (extra_walls or [])),
    ]
    doors = [
        {"name": "south_door", "span": [[6, 1.2], [6, 2.6]]},
        {"name": "north_door", "span": [[6, 5.4], [6, 6.8]]},
    ]
    level = {
        "id": "0",
        "zones": [
            {"name": "west_room", "polygon": [[0, 0], [6, 0], [6, 8], [0, 8]]},
            {"name": "east_hall", "polygon": [[6, 0], [14, 0], [14, 8], [6, 8]]},
        ],
        "walls": walls,
        "doors": doors,
        "objects": [{"name": "desk_1", "model": "Common/desk", "pose": [12.0, 1.5, 0.0]}],
    }
    fountain = {
        "name": "fountain",
        "model": "Common/fountain",
        "pose": [13.75, 6.0, math.pi],
        "humansim": {"type": "fountain", "capacity": 1, "satisfies": {"thirst": 100.0}, "formation": LINE},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [level]}, sort_keys=False))
    (root / "scenarios" / "demand").mkdir(parents=True)
    scenario: dict[str, Any] = {"format": "arena-scenario/2", "objects": [fountain]}
    if robots:
        scenario["robots"] = robots
    (root / "scenarios" / "demand" / "scenario.yaml").write_text(yaml.safe_dump(scenario, sort_keys=False))
    WorldView(root).save(WorldView(root).load())
    return open_site(root, "demand")


def _pixel_at(map_dir: Path, level_id: str, x: float, y: float) -> int:
    meta = yaml.safe_load((map_dir / f"{level_id}.yaml").read_text())
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    with PIL.Image.open(map_dir / f"{level_id}.png") as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    H, W = arr.shape
    col = min(max(int((x - ox) / res), 0), W - 1)
    row = min(max(H - 1 - int((y - oy) / res), 0), H - 1)
    return int(arr[row, col])


def test_queue_crossing_doorway_throat_is_refused(tmp_path: Path) -> None:
    site = _world(tmp_path)
    # Fountain body at (4.5, 1.9, yaw=0) sits 1.5 m from south_door ([[6, 1.2], [6, 2.6]]), so body clearance passes,
    # while its queue line extends east to (7.3, 1.9) straight through south_door's throat.
    edited = apply(site, EditType.MOVE, "obj:fountain", {"x": 4.5, "y": 1.9, "yaw": 0.0})
    why = refusal(site, edited, {"fountain"})
    assert why is not None and "door:south_door throat" in why

    # Turning the fountain north (yaw = pi/2) away from the doorway throat passes.
    safe = apply(site, EditType.MOVE, "obj:fountain", {"x": 0.3, "y": 4.0, "yaw": 0.0})
    assert refusal(site, safe, {"fountain"}) is None


def test_queue_head_in_narrow_sub_09m_pocket_is_refused(tmp_path: Path) -> None:
    # A 0.82 m (< 0.9 m) pocket between the west wall (x=0) and a pillar/partition at x=0.82 beside the queue head (0.41, 3.60)
    # is flagged by `queue_refusal` and refused by `refusal`, whereas an open >= 0.9 m wall placement passes both.
    site = _world(tmp_path, extra_walls=[[[0.82, 3.58], [0.82, 3.62]]])
    edited = apply(site, EditType.MOVE, "obj:fountain", {"x": 0.41, "y": 2.8, "yaw": math.pi / 2})
    q_why = queue_refusal(edited, "fountain")
    assert q_why is not None and "pocket (< 0.9 m)" in q_why
    assert refusal(site, edited, {"fountain"}) is not None

    open_wall = apply(_world(tmp_path / "open"), EditType.MOVE, "obj:fountain", {"x": 0.25, "y": 2.8, "yaw": math.pi / 2})
    assert queue_refusal(open_wall, "fountain") is None
    assert refusal(_world(tmp_path / "open_base"), open_wall, {"fountain"}) is None


def test_robot_start_and_goal_endpoints_keep_half_meter_clearance(tmp_path: Path) -> None:
    robots = [{"start": [1.0, 4.0, 0.0], "phases": [{"goto": [10.0, 4.0, 0.0]}]}]
    site = _world(tmp_path, robots=robots)
    zone = next(z for z in site.world.levels["0"].zones if z.name == "west_room")
    spots = Spots(site, "0")
    assert not spots.valid("Common/desk", zone, 1.0, 4.0, 0.0)

    near_start = apply(site, EditType.MOVE, "obj:desk_1", {"x": 1.1, "y": 4.0, "yaw": 0.0})
    why = refusal(site, near_start, {"desk_1"})
    assert why is not None and "robot endpoint (1.00, 4.00)" in why

    # Explicit endpoints passed to `refusal` / `generate` also protect external closed-loop robot tasks.
    near_custom = apply(site, EditType.MOVE, "obj:desk_1", {"x": 3.0, "y": 6.5, "yaw": 0.0})
    why_custom = refusal(site, near_custom, {"desk_1"}, endpoints=[(3.1, 6.5)])
    assert why_custom is not None and "robot endpoint (3.10, 6.50)" in why_custom

    chains = generate(site, seed=0, per_type=3, types=[EditType.MOVE, EditType.INSERT], endpoints=[(0.35, 4.0)])
    assert chains
    for chain in chains:
        p = chain.site.edits[-1].params
        assert math.dist((float(p["x"]), float(p["y"])), (1.0, 4.0)) >= 0.5
        assert math.dist((float(p["x"]), float(p["y"])), (0.35, 4.0)) >= 0.5


def test_saved_world_stamps_furniture_and_locked_doors_into_costmap_png(tmp_path: Path) -> None:
    site = _world(tmp_path)
    # Move desk_1 to (3.0, 4.0) and lock south_door while leaving north_door unlocked.
    moved = apply(site, EditType.MOVE, "obj:desk_1", {"x": 3.0, "y": 4.0, "yaw": 0.0})
    locked = apply(moved, EditType.ACCESS, "door:south_door", {"locked": True})
    saved = save(locked)
    map_dir = saved / "map"

    # Moved desk footprint at (3.0, 4.0) and scenario fountain at (13.75, 6.0) are stamped occupied (0), old desk spot (12.0, 1.5) is free (255).
    assert _pixel_at(map_dir, "0", 3.0, 4.0) == 0
    assert _pixel_at(map_dir, "0", 13.75, 6.0) == 0
    assert _pixel_at(map_dir, "0", 12.0, 1.5) == 255

    # Locked south_door (6.0, 1.9) is stamped occupied (0), unlocked north_door (6.0, 6.1) remains free (255).
    assert _pixel_at(map_dir, "0", 6.0, 1.9) == 0
    assert _pixel_at(map_dir, "0", 6.0, 6.1) == 255

    # Unlocking a base-locked door via `EditType.ACCESS` re-opens `map/0.png`, while `WorldView.save` also stamps base-locked doors.
    reopened = save(apply(locked, EditType.ACCESS, "door:south_door", {"locked": False}))
    assert _pixel_at(reopened / "map", "0", 6.0, 1.9) == 255
    base_locked_dir = tmp_path / "base_locked_world"
    raw_doc = yaml.safe_load((site.root / "world.yaml").read_text())
    raw_doc["levels"][0]["doors"][0]["semantics"] = [{"preset": "gate", "params": {"locked": True}}]
    base_locked_dir.mkdir(parents=True, exist_ok=True)
    (base_locked_dir / "world.yaml").write_text(yaml.safe_dump(raw_doc, sort_keys=False))
    WorldView(base_locked_dir).save(WorldView(base_locked_dir).load())
    assert _pixel_at(base_locked_dir / "map", "0", 6.0, 1.9) == 0
    assert _pixel_at(base_locked_dir / "map", "0", 6.0, 6.1) == 255


def test_refusal_runs_fast_geometric_checks_before_site_findings_with_identical_verdicts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arena_simulation_setup.generative.flowedit.generate as gen_mod
    import arena_simulation_setup.metrics.use_points as up_mod

    robots = [{"start": [1.0, 4.0, 0.0], "phases": [{"goto": [10.0, 4.0, 0.0]}]}]
    site = _world(tmp_path, extra_walls=[[[0.82, 3.58], [0.82, 3.62]]], robots=robots)
    real_check = up_mod.check
    calls: list[str] = []

    def _counted_check(*args: Any, **kwargs: Any) -> Any:
        calls.append("check")
        return real_check(*args, **kwargs)

    def _legacy_refusal(base: Site, cand: Site, touched: set[str]) -> str | None:
        before = {(f.object, f.point) for f in gen_mod.site_findings(base)}
        for finding in gen_mod.site_findings(cand):
            if finding.point != "model" and (finding.object in touched or (finding.object, finding.point) not in before):
                return str(finding)
        for name in sorted(touched):
            for fn in (
                lambda n: gen_mod.dock_in_wall(cand, n),
                lambda n: gen_mod.endpoint_refusal(cand, n),
                lambda n: gen_mod.queue_refusal(cand, n),
            ):
                if (why := fn(name)) is not None:
                    return why
        return None

    # Fast-rejected poses (doorway throat, <0.9 m pocket, robot endpoint) must never invoke expensive `use_points.check`.
    fast_rejects = [
        apply(site, EditType.MOVE, "obj:fountain", {"x": 4.5, "y": 1.9, "yaw": 0.0}),
        apply(site, EditType.MOVE, "obj:fountain", {"x": 0.41, "y": 2.8, "yaw": math.pi / 2}),
        apply(site, EditType.MOVE, "obj:fountain", {"x": 1.1, "y": 4.0, "yaw": 0.0}),
    ]
    gen_mod._FINDINGS.clear()
    monkeypatch.setattr(up_mod, "check", _counted_check)
    for cand in fast_rejects:
        assert refusal(site, cand, {"fountain"}) is not None
    assert calls == []

    # Valid poses and `use_points`-rejected poses preserve 100% identical boolean refusal semantics against legacy order.
    probe_poses = [
        (4.5, 1.9, 0.0),
        (0.41, 2.8, math.pi / 2),
        (1.1, 4.0, 0.0),
        (0.3, 6.2, 0.0),
        (13.7, 6.0, math.pi),
        (13.7, 6.0, 0.0),
    ]
    for x, y, yaw in probe_poses:
        cand = apply(site, EditType.MOVE, "obj:fountain", {"x": x, "y": y, "yaw": yaw})
        assert (refusal(site, cand, {"fountain"}) is None) == (_legacy_refusal(site, cand, {"fountain"}) is None)
