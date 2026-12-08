from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import pytest
import yaml
from arena_simulation_setup.generative.flowedit import movable as MV
from arena_simulation_setup.generative.flowedit import place, search
from arena_simulation_setup.generative.flowedit.edit import Site, open_site, write_costmap
from arena_simulation_setup.generative.flowedit.search import Occupancy
from arena_simulation_setup.generative.flowedit.walkway import WalkerDemand
from flowedit_docks import write_docked_assets

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
shapely = pytest.importorskip("shapely")


def _write_test_assets(root: Path) -> None:
    write_docked_assets(root)
    assets: dict[str, dict[str, Any]] = {
        "corridor_bench": {
            "face": "+x",
            "bounding_box": [[-0.25, 0.25], [-0.70, 0.70], [0.0, 0.85]],
            "tags": ["domain::common", "kind::bench", "mount::floor", "hoi::sit"],
            "desc": "Freestanding wooden corridor bench",
        },
        "trash_bin": {
            "face": "+x",
            "bounding_box": [[-0.20, 0.20], [-0.20, 0.20], [0.0, 0.75]],
            "tags": ["domain::common", "kind::bin", "mount::floor"],
            "desc": "Recycling trash bin",
        },
        "wayfinding_sign": {
            "face": "+x",
            "bounding_box": [[-0.18, 0.18], [-0.30, 0.30], [0.0, 1.35]],
            "tags": ["domain::common", "kind::sign", "mount::floor"],
            "desc": "Freestanding wayfinding sign stand",
        },
        "water_dispenser": {
            "face": "+x",
            "bounding_box": [[-0.25, 0.25], [-0.25, 0.25], [0.0, 1.25]],
            "tags": ["domain::common", "kind::dispenser", "mount::floor"],
            "desc": "Corridor water dispenser",
        },
        "concrete_pillar": {
            "face": "+x",
            "bounding_box": [[-0.35, 0.35], [-0.35, 0.35], [0.0, 3.20]],
            "tags": ["domain::common", "kind::structure", "mount::floor"],
            "desc": "Structural concrete support pillar",
        },
        "wall_hose_cabinet": {
            "face": "+x",
            "bounding_box": [[-0.12, 0.12], [-0.35, 0.35], [0.0, 1.00]],
            "tags": ["domain::common", "kind::safety", "mount::wall"],
            "desc": "Wall-mounted fire hose cabinet and power outlet",
        },
        "splat_unknown_bench": {
            "face": "+x",
            "bounding_box": [[-0.25, 0.25], [-0.60, 0.60], [0.0, 0.80]],
            "tags": [],
        },
        "full_level_scan": {
            "face": "+x",
            "tags": [],
        },
        "oversized_partition": {
            "face": "+x",
            "bounding_box": [[-2.8, 2.8], [-0.2, 0.2], [0.0, 2.2]],
            "tags": ["domain::common", "kind::barrier", "mount::floor"],
        },
    }
    for name, ann in assets.items():
        d = root / "Common" / "Object" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "annotation.yaml").write_text(yaml.safe_dump(ann))


def _build_corridor_world(root: Path) -> Path:
    """An L-shaped / alcove corridor:
    - Main south shoreline corridor from x=0..20, y=0..4.2 (south wall y=0 carries heavy white-cane shoreline traffic).
    - North alcove bay from x=6..14, y=4.2..8.0 (part of the same `concourse` zone, wide and off the south cane shoreline),
      plus a separate `side_room` zone x=15..20, y=4.2..8.0 connected by a door (to test room/zone retention!).
    - Narrow throat in `narrow_neck` x=20..24, y=0..1.9 (only 1.9 m wide, so placing a 0.5 m deep bench there leaves < 1.8 m two-way!).
    """
    from arena_simulation_setup.tree.World import FORMAT

    wdir = root / "worlds" / "cane_corridor"
    (wdir / "scenarios" / "study").mkdir(parents=True, exist_ok=True)
    concourse_poly = [
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 4.2],
        [14.0, 4.2],
        [14.0, 8.0],
        [6.0, 8.0],
        [6.0, 4.2],
        [0.0, 4.2],
    ]
    side_room_poly = [[15.0, 4.2], [20.0, 4.2], [20.0, 8.0], [15.0, 8.0]]
    world_doc = {
        "format": FORMAT,
        "levels": [
            {
                "id": "0",
                "zones": [
                    {"name": "concourse", "polygon": concourse_poly},
                    {"name": "side_room", "polygon": side_room_poly},
                ],
                "walls": [
                    {"path": [[0.0, 0.0], [20.0, 0.0]]},
                    {"path": [[20.0, 0.0], [20.0, 8.0]]},
                    {"path": [[20.0, 8.0], [15.0, 8.0], [15.0, 4.2]]},
                    {"path": [[15.0, 4.2], [14.0, 4.2], [14.0, 8.0], [6.0, 8.0], [6.0, 4.2], [0.0, 4.2], [0.0, 0.0]]},
                ],
                "doors": [
                    {"name": "side_door", "start": [16.5, 4.2], "end": [18.0, 4.2], "kind": "sliding"},
                ],
                "objects": [
                    # Bench protruding directly into the south white-cane wall shoreline at x=10, y=0.35!
                    {"name": "south_bench", "model": "Common/Object/corridor_bench", "pose": [10.0, 0.36, 0.0, 0.0, 0.0, 1.5708]},
                    # Wayfinding sign also sitting on the south shoreline at x=13.5, y=0.30!
                    {"name": "south_sign", "model": "Common/Object/wayfinding_sign", "pose": [13.5, 0.30, 0.0, 0.0, 0.0, 1.5708]},
                    # Trash bin with humansim metadata to verify 0d90ce6e takeover preserves humansim
                    {
                        "name": "south_bin",
                        "model": "Common/Object/trash_bin",
                        "pose": [7.5, 0.31, 0.0, 0.0, 0.0, 1.5708],
                        "humansim": {"type": "bin", "capacity": 1},
                    },
                    # Fixed architectural objects that MUST NEVER be classified movable
                    {"name": "pillar_1", "model": "Common/Object/concrete_pillar", "pose": [4.5, 2.1, 0.0, 0.0, 0.0, 0.0]},
                    {"name": "hose_outlet", "model": "Common/Object/wall_hose_cabinet", "pose": [3.0, 4.05, 0.0, 0.0, 0.0, -1.5708]},
                    {"name": "ceiling_lamp", "model": "Common/Object/wayfinding_sign", "pose": [8.0, 2.0, 2.6, 0.0, 0.0, 0.0]},
                    {"name": "site_3dgs_mesh", "model": "Common/Object/full_level_scan", "pose": [10.0, 4.0, 0.0, 0.0, 0.0, 0.0]},
                ],
            }
        ],
    }
    (wdir / "world.yaml").write_text(yaml.safe_dump(world_doc, sort_keys=False))
    scen_doc = {
        "format": "arena-scenario/2",
        "regions": {
            "west_entry": {
                "type": "source",
                "polygon": [{"x": 0.4, "y": 0.6}, {"x": 1.8, "y": 0.6}, {"x": 1.8, "y": 3.4}, {"x": 0.4, "y": 3.4}],
                "config": {
                    "rate_profile": [{"t": 0.0, "rate": 0.25}],
                    "agent": {"agent_type": "blind_white_cane", "sink_affinity": [{"sink": "east_exit", "weight": 1.0}]},
                },
            },
            "east_entry": {
                "type": "source",
                "polygon": [{"x": 18.2, "y": 0.6}, {"x": 19.6, "y": 0.6}, {"x": 19.6, "y": 3.4}, {"x": 18.2, "y": 3.4}],
                "config": {
                    "rate_profile": [{"t": 0.0, "rate": 0.25}],
                    "agent": {"agent_type": "adult", "sink_affinity": [{"sink": "west_exit", "weight": 1.0}]},
                },
            },
            "west_exit": {
                "type": "sink",
                "polygon": [{"x": 0.4, "y": 0.6}, {"x": 1.8, "y": 0.6}, {"x": 1.8, "y": 3.4}, {"x": 0.4, "y": 3.4}],
            },
            "east_exit": {
                "type": "sink",
                "polygon": [{"x": 18.2, "y": 0.6}, {"x": 19.6, "y": 0.6}, {"x": 19.6, "y": 3.4}, {"x": 18.2, "y": 3.4}],
            },
        },
        "humans": [],
    }
    (wdir / "scenarios" / "study" / "scenario.yaml").write_text(yaml.safe_dump(scen_doc, sort_keys=False))
    return wdir


def _group_occupancies() -> dict[str, Occupancy]:
    """Synthetic group occupancies where `long_cane` walkers heavily shoreline along the south wall (`y in [0.0, 1.2]`),
    while the north alcove (`y in [4.5, 8.0]`) has near-zero `long_cane` traffic."""
    cell_m = 0.5
    nx, ny = 42, 18
    adult = np.full((ny, nx), 0.02, dtype=float)
    wheelchair = np.full((ny, nx), 0.01, dtype=float)
    long_cane = np.full((ny, nx), 0.001, dtype=float)
    # Heavy white-cane shoreline stream along y in [0.0, 1.0] (rows 0..2), x in [1.0, 19.0]
    long_cane[0:3, 2:38] = 0.35
    # Moderate two-way main corridor stream y in [1.0, 3.5]
    adult[2:7, 2:38] = 0.08
    wheelchair[2:7, 2:38] = 0.03
    # North alcove (y >= 4.5 -> rows 9..16) is calm
    adult[9:16, 12:28] = 0.005
    wheelchair[9:16, 12:28] = 0.002
    long_cane[9:16, 12:28] = 0.0002
    return {
        "adult": Occupancy(0.0, 0.0, cell_m, adult),
        "wheelchair": Occupancy(0.0, 0.0, cell_m, wheelchair),
        "long_cane": Occupancy(0.0, 0.0, cell_m, long_cane),
    }


def test_semantic_open_vocab_and_bbox_classifier_separates_fixed_and_movable(local_root: Path) -> None:
    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    site = open_site(wdir)

    classified = {c.name: c for c in MV.classify_site(site)}
    assert classified["south_bench"].category is MV.MovableCategory.MOVABLE_FURNITURE
    assert classified["south_bench"].is_movable
    assert classified["south_bench"].home_zone == "concourse"

    assert classified["south_sign"].category is MV.MovableCategory.MOVABLE_SIGNAGE
    assert classified["south_sign"].is_movable

    assert classified["south_bin"].category is MV.MovableCategory.MOVABLE_AMENITY
    assert classified["south_bin"].is_movable

    # Architectural pillar (tall height > 2.8m & kind::structure), wall-mounted outlet/cabinet (mount::wall),
    # ceiling-hung fixture (z=2.6m), and full-site 3DGS scan mesh (no finite collider footprint) are ALL fixed_architecture!
    for fixed_name in ("pillar_1", "hose_outlet", "ceiling_lamp", "site_3dgs_mesh"):
        assert classified[fixed_name].category is MV.MovableCategory.FIXED_ARCHITECTURE
        assert not classified[fixed_name].is_movable

    # Oversized footprint (> 4.5 m span) is also locked as fixed_architecture even if tagged kind::barrier
    oversized_check = MV.classify_site(
        site,
        local_footprints={"south_sign": shapely.box(-2.8, -0.2, 2.8, 0.2)},
    )
    by_n = {c.name: c for c in oversized_check}
    assert by_n["south_sign"].category is MV.MovableCategory.FIXED_ARCHITECTURE
    assert "oversized_bbox" in by_n["south_sign"].why

    # Open-vocabulary prompt / 3DGS caption matching without ASA tags
    assert MV.classify_by_semantics("3dgs/cluster_07", label="freestanding promotional A-frame signboard")[0] is MV.MovableCategory.MOVABLE_SIGNAGE
    assert MV.classify_by_semantics("3dgs/cluster_12", label="wooden waiting bench")[0] is MV.MovableCategory.MOVABLE_FURNITURE
    assert MV.classify_by_semantics("3dgs/cluster_19", label="cold drinks vending machine")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("3dgs/cluster_02", label="structural concrete column")[0] is MV.MovableCategory.FIXED_ARCHITECTURE
    assert MV.classify_by_semantics("3dgs/cluster_03", label="escalator landing balustrade")[0] is MV.MovableCategory.FIXED_ARCHITECTURE
    assert MV.classify_by_semantics("3dgs/mystery_blob_99")[0] is MV.MovableCategory.FIXED_ARCHITECTURE


def test_white_cane_shoreline_clearance_room_retention_and_147_flow_width(local_root: Path) -> None:
    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    site = open_site(wdir)
    groups = _group_occupancies()
    walkers = WalkerDemand.load(wdir / "scenarios" / "study")
    facts = place.SiteFacts(
        entrances=(
            place.Entrance("west", "building", ((1.0, 2.0),), recipients=True),
            place.Entrance("east", "building", ((19.0, 2.0),), recipients=True),
        ),
        courier_access=(2.0, 4.05),
        walkers=walkers,
    )

    classified = {c.name: c for c in MV.classify_site(site)}
    bench = classified["south_bench"]
    assert bench.footprint is not None
    before = MV.shoreline_exposure(site, bench.level, bench.footprint, long_cane=groups["long_cane"])
    assert before.obstructs_shoreline
    assert before.cane_exposure_s_h > 25.0

    relocs = MV.candidate_relocations(site, bench, facts=facts, long_cane=groups["long_cane"])
    valid = [r for r in relocs if r.valid]
    assert valid
    # Room/zone retention: every candidate stays strictly in `concourse` (never crosses into `side_room`)
    assert {r.zone for r in valid} == {"concourse"}
    # Alcove relocations clear the south white-cane shoreline by > 90% while passing #147 1.8m/0.9m checks
    best = min(valid, key=lambda r: r.shoreline.cane_exposure_s_h)
    assert best.shoreline.cane_exposure_s_h < before.cane_exposure_s_h * 0.1
    assert not best.clearance_gaps
    assert not best.narrowings

    # Verify #147 1.8m two-way guard rejects a bench in a narrow 1.9m corridor (1.9 - 0.5 = 1.4m < 1.8m!)
    from arena_simulation_setup.tree.World import FORMAT

    narrow_dir = local_root / "worlds" / "narrow_corridor"
    narrow_dir.mkdir(parents=True, exist_ok=True)
    (narrow_dir / "world.yaml").write_text(
        yaml.safe_dump(
            {
                "format": FORMAT,
                "levels": [
                    {
                        "id": "0",
                        "zones": [{"name": "pinch_hall", "polygon": [[0.0, 0.0], [10.0, 0.0], [10.0, 1.9], [0.0, 1.9]]}],
                        "walls": [{"path": [[0.0, 0.0], [10.0, 0.0], [10.0, 1.9], [0.0, 1.9]], "closed": True}],
                        "objects": [{"name": "tight_bench", "model": "Common/Object/corridor_bench", "pose": [2.0, 0.36, 0.0, 0.0, 0.0, 1.5708]}],
                    }
                ],
            }
        )
    )
    narrow_site = open_site(narrow_dir)
    tight_bench = MV.classify_site(narrow_site)[0]
    narrow_spots = MV.candidate_relocations(narrow_site, tight_bench)
    mid_corridor_spots = [sp for sp in narrow_spots if 2.6 < sp.x < 7.4]
    assert mid_corridor_spots
    assert all("clearance_147" in sp.problems for sp in mid_corridor_spots)


def test_joint_vs_stations_only_search_step_b_surrogate_and_takeover_costmap_emission(local_root: Path) -> None:
    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    site = open_site(wdir)
    groups = _group_occupancies()
    keep_out = MV.IN.keep_out(wdir / "scenarios" / "study" / "scenario.yaml")
    facts = place.SiteFacts(
        entrances=(
            place.Entrance("west", "building", ((1.0, 2.0),), recipients=True),
            place.Entrance("east", "building", ((19.0, 2.0),), recipients=True),
        ),
        courier_access=(2.5, 4.05),
    )
    loading_spot = next(s for s in place.candidate_spots(site, "loading_point") if s.valid and s.zone == "concourse" and not any(s.keep_clear.intersects(k) for k in keep_out))

    # 1. Backward-compatible default `stations_only` mode leaves all world objects untouched
    stations_only = MV.joint_movable_search(
        site,
        groups,
        mode="stations_only",
        rate_per_h=12.0,
        top=3,
        loading=loading_spot,
        keep_out=keep_out,
        facts=facts,
    )
    assert stations_only
    assert all(p.mode is MV.SearchMode.STATIONS_ONLY and not p.relocations for p in stations_only)
    ref_direct = search.joint_exposure(
        search.Search(site, loading=loading_spot, keep_out=keep_out, facts=facts),
        groups,
        rate_per_h=12.0,
        top=3,
        max_travel_m=search.travel_cap(search.robot_only(search.Search(site, loading=loading_spot, keep_out=keep_out, facts=facts))),
    )
    assert [p.scored.layout_id for p in stations_only] == [s.layout_id for s in ref_direct]

    # 2. `joint` mode relocates shoreline-blocking movable objects into the north alcove, slashing `long_cane` exposure!
    joint_picks = MV.joint_movable_search(
        site,
        groups,
        mode="joint",
        rate_per_h=12.0,
        top=3,
        max_relocations=3,
        max_plans=3,
        step_m=2.0,
        loading=loading_spot,
        keep_out=keep_out,
        facts=facts,
    )
    assert joint_picks
    top_plan = joint_picks[0]
    assert top_plan.mode is MV.SearchMode.JOINT
    assert top_plan.relocations
    assert top_plan.shoreline_after_s_h < top_plan.shoreline_before_s_h
    relocated_names = {r.name for r in top_plan.relocations}
    assert relocated_names <= {"south_bench", "south_sign", "south_bin"}
    assert not (relocated_names & {"pillar_1", "hose_outlet", "ceiling_lamp", "site_3dgs_mesh"})
    for rel in top_plan.relocations:
        assert rel.zone == "concourse"
        assert rel.to_y > 3.0  # moved off the south y=0 shoreline into the calmer north/alcove walls

    # 3. Step B FlowNet v3 9-channel directional surrogate tensor hook
    surrogate_calls: list[int] = []

    def fake_flownet_v3(site_after: Site, layout: place.Layout, rels: tuple[MV.ObjectRelocation, ...]) -> dict[str, object]:
        surrogate_calls.append(len(rels))
        tensor = np.full((18, 42, 9), 0.05, dtype=float)
        if not rels:
            tensor[0:3, 2:38, :] = 4.0  # penalize un-relocated south shoreline congestion
        return {"flow_tensor": tensor, "x0": 0.0, "y0": 0.0, "cell": 0.5, "seconds": 300.0}

    with_surrogate = MV.joint_movable_search(
        site,
        groups,
        mode="joint",
        rate_per_h=12.0,
        top=2,
        max_relocations=2,
        max_plans=2,
        step_m=2.0,
        loading=loading_spot,
        keep_out=keep_out,
        facts=facts,
        surrogate=fake_flownet_v3,
    )
    assert surrogate_calls
    assert with_surrogate[0].step_b_score is not None
    assert with_surrogate[0].relocations

    # 4. Scenario-object takeover (0d90ce6e) + updated Nav2 static costmap emission
    # First stamp the base world's static costmap (`map/0.png` + `map/0.yaml`) so south_bench/sign/bin occupy pixels at their old poses
    write_costmap(site, wdir)
    base_png = cv2.imread(str(wdir / "map" / "0.png"), cv2.IMREAD_GRAYSCALE)
    assert base_png is not None
    base_meta = yaml.safe_load((wdir / "map" / "0.yaml").read_text())

    def pixel_at(img: np.ndarray, meta: Mapping[str, Any], x: float, y: float) -> int:
        res = float(meta["resolution"])
        ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
        col = int(math.floor((x - ox) / res))
        row = img.shape[0] - 1 - int(math.floor((y - oy) / res))
        return int(img[row, col])

    first_rel = top_plan.relocations[0]
    assert pixel_at(base_png, base_meta, first_rel.from_x, first_rel.from_y) == 0

    saved_copy = MV.save_joint_layout(site, top_plan, wdir / "scenarios" / "study")
    assert saved_copy.is_dir()

    # Check 0d90ce6e same-name takeover entries in emitted scenario.yaml
    emitted_scen = yaml.safe_load((saved_copy / "scenarios" / "study" / "scenario.yaml").read_text())
    by_name = {o["name"]: o for o in emitted_scen.get("objects") or []}
    for rel in top_plan.relocations:
        assert rel.name in by_name
        assert by_name[rel.name]["model"] == rel.model
        pose = by_name[rel.name]["pose"]
        assert pose[0] == pytest.approx(rel.to_x, abs=1e-3)
        assert pose[1] == pytest.approx(rel.to_y, abs=1e-3)
        if rel.name == "south_bin":
            assert by_name["south_bin"]["humansim"] == {"type": "bin", "capacity": 1}

    # Check Nav2 static costmap on saved copy + in-place scan map clearing (`preserve_existing_map=True`)
    new_png = cv2.imread(str(saved_copy / "map" / "0.png"), cv2.IMREAD_GRAYSCALE)
    new_meta = yaml.safe_load((saved_copy / "map" / "0.yaml").read_text())
    assert new_png is not None
    assert pixel_at(new_png, new_meta, first_rel.from_x, first_rel.from_y) >= 250
    assert pixel_at(new_png, new_meta, first_rel.to_x, first_rel.to_y) == 0

    # Also test preserve_existing_map=True directly on a copy of base map/0.png (simulating a pre-baked 3DGS/LiDAR scan map)
    scan_dir = local_root / "scan_map_test"
    (scan_dir / "map").mkdir(parents=True, exist_ok=True)
    (scan_dir / "map" / "0.png").write_bytes((wdir / "map" / "0.png").read_bytes())
    (scan_dir / "map" / "0.yaml").write_text((wdir / "map" / "0.yaml").read_text())
    MV.update_relocation_costmap(top_plan.site_after, top_plan.relocations, scan_dir, preserve_existing_map=True)
    scan_png = cv2.imread(str(scan_dir / "map" / "0.png"), cv2.IMREAD_GRAYSCALE)
    assert scan_png is not None
    assert pixel_at(scan_png, base_meta, first_rel.from_x, first_rel.from_y) >= 250
    assert pixel_at(scan_png, base_meta, first_rel.to_x, first_rel.to_y) == 0


def test_infra_cli_search_mode_defaults_to_stations_only_and_accepts_joint() -> None:
    from arena_simulation_setup.generative.flowedit.cli import _parser

    parser = _parser()
    default_args = parser.parse_args(["infra", "layouts", "--dry-run"])
    assert default_args.search_mode == "stations_only"
    assert default_args.max_relocations == 3

    joint_args = parser.parse_args(["infra", "layouts", "--dry-run", "--search-mode", "joint", "--max-relocations", "2"])
    assert joint_args.search_mode == "joint"
    assert joint_args.max_relocations == 2
