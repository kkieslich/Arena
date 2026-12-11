from __future__ import annotations

import copy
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

    seq_args = parser.parse_args(["infra", "layouts", "--dry-run", "--search-mode", "sequential", "--max-relocations", "2"])
    assert seq_args.search_mode == "sequential"
    assert seq_args.max_relocations == 2

    joint_args = parser.parse_args(["infra", "layouts", "--dry-run", "--search-mode", "joint", "--max-relocations", "2"])
    assert joint_args.search_mode == "joint"
    assert joint_args.max_relocations == 2

    es_default = parser.parse_args(["infra", "search"])
    assert es_default.search_mode == "stations_only"
    es_joint = parser.parse_args(["infra", "search", "--search-mode", "joint", "--max-relocations", "2"])
    assert es_joint.search_mode == "joint"
    assert es_joint.max_relocations == 2


def test_score_parity_sequential_mode_non_shoreline_pockets_and_zero_gain_filter(local_root: Path) -> None:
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

    # 1. Exact score parity when 0 relocations are allowed across stations_only, sequential, and joint
    st0 = MV.joint_movable_search(site, groups, mode="stations_only", top=3, loading=loading_spot, keep_out=keep_out, facts=facts)
    sq0 = MV.joint_movable_search(site, groups, mode="sequential", max_relocations=0, top=3, loading=loading_spot, keep_out=keep_out, facts=facts)
    jt0 = MV.joint_movable_search(site, groups, mode="joint", max_relocations=0, top=3, loading=loading_spot, keep_out=keep_out, facts=facts)
    assert st0[0].shoreline_before_s_h > 25.0
    assert st0[0].shoreline_after_s_h == pytest.approx(st0[0].shoreline_before_s_h)
    assert st0[0].scored.score == pytest.approx(sq0[0].scored.score)
    assert st0[0].scored.score == pytest.approx(jt0[0].scored.score)
    assert (st0[0].scored.exposure or {})["long_cane"] == pytest.approx((jt0[0].scored.exposure or {})["long_cane"])

    classified = {c.name: c for c in MV.classify_site(site)}
    bin_spots = [sp for sp in MV.candidate_relocations(site, classified["south_bin"], facts=facts, long_cane=groups["long_cane"], step_m=1.0) if sp.valid]
    pocket_spots = [sp for sp in bin_spots if sp.piece == -1]
    assert pocket_spots
    assert all(sp.shoreline.band_area_m2 == 0.0 and sp.shoreline.cane_exposure_s_h == 0.0 for sp in pocket_spots)

    sq = MV.joint_movable_search(site, groups, mode="sequential", max_relocations=3, step_m=1.5, top=3, loading=loading_spot, keep_out=keep_out, facts=facts)
    jt = MV.joint_movable_search(site, groups, mode="joint", max_relocations=3, max_plans=5, step_m=1.5, top=3, loading=loading_spot, keep_out=keep_out, facts=facts)
    # joint weighs the furniture moves against the stations and gains. Sequential clears the shoreline first, whatever the
    # stations then do: here the freed floor shortens the robot-only route, so the travel cap leaves out the quiet chargers
    # and the robots park where the white-cane users walk
    assert st0[0].scored.score > jt[0].scored.score + 1.0
    assert sq[0].shoreline_after_s_h < st0[0].shoreline_after_s_h - 1.0
    assert sq[0].scored.score >= jt[0].scored.score - 1e-6

    no_south_cane = np.zeros((18, 42), dtype=float)
    no_south_cane[12:16, 14:26] = 0.05
    zero_cane_groups = {
        "adult": groups["adult"],
        "wheelchair": groups["wheelchair"],
        "long_cane": Occupancy(0.0, 0.0, 0.5, no_south_cane),
    }
    sq_zero = MV.joint_movable_search(site, zero_cane_groups, mode="sequential", max_relocations=3, step_m=2.0, top=2, loading=loading_spot, keep_out=keep_out, facts=facts)
    assert not sq_zero[0].relocations


def test_rigid_support_parent_co_relocation_and_clinical_office_vocab(local_root: Path) -> None:
    from arena_simulation_setup.tree.World import FORMAT

    _write_test_assets(local_root)
    place.clear_cache()

    assert MV.classify_by_semantics("Hospital/IV_Stand")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("Hospital/Vital_Signal_Station")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("Hospital/Biohazard_Container")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("Hospital/SM_MopSet_01a")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("Hospital/SM_Scale_01a")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("Office/SM_Extinguisher")[0] is MV.MovableCategory.MOVABLE_AMENITY
    assert MV.classify_by_semantics("Hospital/Exam_Table")[0] is MV.MovableCategory.FIXED_ARCHITECTURE

    for mname, ann in (
        ("work_table", {"face": "+x", "bounding_box": [[-0.35, 0.35], [-0.65, 0.65], [0.0, 0.74]], "tags": ["domain::office", "kind::table", "mount::floor"]}),
        ("huge_secretary_desk", {"face": "+x", "bounding_box": [[-0.40, 0.40], [-1.40, 1.40], [0.0, 0.75]], "tags": ["domain::office", "kind::desk", "mount::floor"]}),
        ("pc_monitor", {"face": "+x", "bounding_box": [[-0.10, 0.10], [-0.25, 0.25], [0.0, 0.40]], "tags": ["domain::office", "mount::floor"]}),
        ("pc_keyboard", {"face": "+x", "bounding_box": [[-0.08, 0.08], [-0.20, 0.20], [0.0, 0.04]], "tags": ["domain::office", "mount::floor"]}),
    ):
        d = local_root / "Common" / "Object" / mname
        d.mkdir(parents=True, exist_ok=True)
        (d / "annotation.yaml").write_text(yaml.safe_dump(ann))

    wdir = local_root / "worlds" / "desk_support_world"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "world.yaml").write_text(
        yaml.safe_dump(
            {
                "format": FORMAT,
                "levels": [
                    {
                        "id": "0",
                        "zones": [{"name": "office_hall", "polygon": [[0.0, 0.0], [14.0, 0.0], [14.0, 8.0], [0.0, 8.0]]}],
                        "walls": [{"path": [[0.0, 0.0], [14.0, 0.0], [14.0, 8.0], [0.0, 8.0]], "closed": True}],
                        "objects": [
                            {"name": "sec_table", "model": "Common/Object/work_table", "pose": [6.0, 0.45, 0.0, 0.0, 0.0, 1.5708]},
                            {"name": "mon_1", "model": "Common/Object/pc_monitor", "pose": [6.15, 0.40, 0.74, 0.0, 0.0, 1.5708]},
                            {"name": "kbd_1", "model": "Common/Object/pc_keyboard", "pose": [5.85, 0.55, 0.74, 0.0, 0.0, 1.5708]},
                            {"name": "exec_desk", "model": "Common/Object/huge_secretary_desk", "pose": [11.0, 4.0, 0.0, 0.0, 0.0, 0.0]},
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
    )
    site = open_site(wdir)
    cls_map = {c.name: c for c in MV.classify_site(site)}
    assert cls_map["exec_desk"].category is MV.MovableCategory.FIXED_ARCHITECTURE
    assert "oversized_desk" in cls_map["exec_desk"].why

    assert cls_map["sec_table"].is_movable
    assert cls_map["sec_table"].rigid_children == ("kbd_1", "mon_1")
    assert cls_map["mon_1"].support_parent == "sec_table"
    assert cls_map["kbd_1"].support_parent == "sec_table"

    cane_arr = np.full((18, 30), 0.001, dtype=float)
    cane_arr[0:3, :] = 0.40
    cane_occ = Occupancy(0.0, 0.0, 0.5, cane_arr)
    spots = [sp for sp in MV.candidate_relocations(site, cls_map["sec_table"], long_cane=cane_occ, step_m=1.0) if sp.valid]
    best = min(spots, key=lambda sp: sp.shoreline.cane_exposure_s_h)
    kids = MV._build_child_relocations(site, cls_map["sec_table"], best.x, best.y, best.yaw)
    assert len(kids) == 2
    rel = MV.ObjectRelocation(
        name="sec_table",
        model=cls_map["sec_table"].model,
        category=cls_map["sec_table"].category,
        level="0",
        zone="office_hall",
        from_x=cls_map["sec_table"].x,
        from_y=cls_map["sec_table"].y,
        from_yaw=cls_map["sec_table"].yaw,
        to_x=best.x,
        to_y=best.y,
        to_yaw=best.yaw,
        z=0.0,
        old_footprint=cls_map["sec_table"].footprint,  # type: ignore[arg-type]
        new_footprint=best.footprint,
        shoreline_before_s_h=30.0,
        shoreline_after_s_h=best.shoreline.cane_exposure_s_h,
        child_relocations=kids,
    )
    moved_site = MV.apply_relocations(site, [rel])
    objs_after = {o.name: o for o in moved_site.world.levels["0"].objects}
    parent_fp = place._placed(cls_map["sec_table"].local_footprint, best.x, best.y, best.yaw)  # type: ignore[arg-type]
    for cname in ("mon_1", "kbd_1"):
        co = objs_after[cname]
        assert co.pose.position.z == pytest.approx(0.74)
        assert parent_fp.buffer(0.05).covers(shapely.Point(co.pose.position.x, co.pose.position.y))
    takeovers = {t["name"]: t for t in MV.relocation_takeover_objects(site, [rel])}
    assert {"sec_table", "mon_1", "kbd_1"} <= set(takeovers)
    assert takeovers["mon_1"]["pose"][2] == pytest.approx(0.74)


def test_load_occupancy_auto_and_joint_entrance_search(local_root: Path) -> None:
    import pandas as pd
    from arena_simulation_setup.generative.flowedit import demand as DE

    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    site = open_site(wdir)
    groups = _group_occupancies()

    grp_pq = local_root / "infra_occupancy.parquet"
    pd.DataFrame(
        [
            {"world": site.key, "group": "adult", "planner": "p", "stage": "s1", "x": 5.25, "y": 2.25, "cell_m": 0.5, "ped_seconds": 120.0},
            {"world": site.key, "group": "long_cane", "planner": "p", "stage": "s1", "x": 10.25, "y": 0.25, "cell_m": 0.5, "ped_seconds": 240.0},
        ]
    ).to_parquet(grp_pq)
    flow_pq = local_root / "flow_cells.parquet"
    pd.DataFrame(
        [
            {"flow_world": site.key, "planner": "p", "stage": "s1", "x": 5.25, "y": 2.25, "cell_m": 0.5, "ped_seconds": 180.0},
        ]
    ).to_parquet(flow_pq)

    g_auto, occ_none = MV.load_occupancy_auto(grp_pq, site.key, 300.0)
    assert g_auto is not None and occ_none is None and set(g_auto) == {"adult", "long_cane"}
    g_none, occ_auto = MV.load_occupancy_auto(flow_pq, site.key, 300.0)
    assert g_none is None and occ_auto is not None and occ_auto.present > 0.0

    keep_out = MV.IN.keep_out(wdir / "scenarios" / "study" / "scenario.yaml")
    entrances = (
        place.Entrance("west", "building", ((1.0, 2.0),), recipients=True),
        place.Entrance("east", "building", ((19.0, 2.0),), recipients=True),
    )
    facts = place.SiteFacts(entrances=entrances, courier_access=(2.5, 4.05))
    loading_spot = next(s for s in place.candidate_spots(site, "loading_point") if s.valid and s.zone == "concourse" and not any(s.keep_clear.intersects(k) for k in keep_out))
    base_sp = search.Search(site, loading=loading_spot, keep_out=keep_out, facts=facts, elements={"locker": DE.locker_element(outlet=False)})
    dem = DE.Demand(rate_per_h=3.0)
    cost = DE.Cost(exposure={"adult": 1.0, "wheelchair": 1.0, "long_cane": 1.0}, band_m=2.0)

    _, r_st, m_st = MV.joint_entrance_search(base_sp, entrances, costs=[cost], reaches=[25.0], margins=[1.2], demand=dem, groups=groups, mode="stations_only", step_m=2.0)
    _, r_sq, m_sq = MV.joint_entrance_search(base_sp, entrances, costs=[cost], reaches=[25.0], margins=[1.2], demand=dem, groups=groups, mode="sequential", step_m=2.0)
    _, r_jt, m_jt = MV.joint_entrance_search(base_sp, entrances, costs=[cost], reaches=[25.0], margins=[1.2], demand=dem, groups=groups, mode="joint", step_m=2.0)
    assert m_st["shoreline_before_s_h"] == pytest.approx(m_jt["shoreline_before_s_h"])
    pa_st = next(x for x in r_st[0]["layouts"] if x["role"] == "pedestrian_aware")
    pa_sq = next(x for x in r_sq[0]["layouts"] if x["role"] == "pedestrian_aware")
    pa_jt = next(x for x in r_jt[0]["layouts"] if x["role"] == "pedestrian_aware")
    assert pa_st["cost"]["long_cane"] > pa_sq["cost"]["long_cane"] + 25.0
    assert pa_st["value"] > pa_sq["value"] + 1.0
    assert pa_sq["value"] >= pa_jt["value"] - 1e-6
    assert pa_jt["relocations"]

    # the record with moved furniture is a layout of its own, not its stations' one, and is written with the furniture moved
    from arena_simulation_setup.generative.flowedit import recipients as RC

    records = RC.layout_records([r_st, r_jt])
    assert pa_jt["layout_id"] != pa_jt["stations_id"] and "stations_id" not in pa_st and {pa_st["layout_id"], pa_jt["layout_id"]} <= set(records)
    moves = MV.relocations_of(site, pa_jt)
    assert [r.record() for r in moves] == pa_jt["relocations"] or {r.name for r in moves} == {r["name"] for r in pa_jt["relocations"]}
    assert MV.relocations_of(site, pa_st) == () and MV.relocated_search(base_sp, ()) is base_sp
    moved_sp = MV.relocated_search(base_sp, moves)
    layout = RC.layout_of(moved_sp, pa_jt)
    path = RC.save_layout(site, layout, wdir / "scenarios" / "study", {}, relocations=moves)
    assert path == RC.copy_path(site, layout, moves) and path.name == f"{site.key}__layout_{pa_jt['layout_id']}"
    poses = {o.name: (o.pose.position.x, o.pose.position.y) for lv in open_site(path).world.levels.values() for o in lv.objects}
    for rel in moves:
        assert poses[rel.name] == pytest.approx((rel.to_x, rel.to_y), abs=1e-3)
    assert RC.save_layout(site, layout, wdir / "scenarios" / "study", {}, relocations=moves) == path  # kept when it is the same copy
    stale = {**pa_jt, "relocations": [{**pa_jt["relocations"][0], "from_pose": [0.0, 0.0, 0.0]}]}
    with pytest.raises(ValueError, match="comes from another world"):
        MV.relocations_of(site, stale)
    with pytest.raises(ValueError, match="has no object"):
        MV.relocations_of(site, {**stale, "relocations": [{**stale["relocations"][0], "name": "nothing"}]})
    with pytest.raises(ValueError, match="reported twice"):
        RC.layout_records([pa_jt, {**pa_jt, "relocations": []}])


def test_tactile_path_world_schema_round_trip_and_rule_tactile_path(local_root: Path) -> None:
    from arena_simulation_setup.tree.World import FORMAT, TactilePath, parse_world, write_world

    _write_test_assets(local_root)
    place.clear_cache()

    assert place.Rule.TACTILE_PATH in place.FACT_RULES
    assert place.Rule.TACTILE_PATH not in place.NO_DATA_RULES
    assert place.TACTILE_MARGIN_M == pytest.approx(0.6)

    # 1. Empty tactile_paths is omitted on dump; populated tactile_paths round-trips cleanly
    plain_raw = {
        "format": FORMAT,
        "levels": [
            {
                "id": "0",
                "zones": [{"name": "hall", "polygon": [[0.0, 0.0], [12.0, 0.0], [12.0, 6.0], [0.0, 6.0]]}],
                "walls": [{"path": [[0.0, 0.0], [12.0, 0.0], [12.0, 6.0], [0.0, 6.0]], "closed": True}],
            }
        ],
    }
    plain_world = parse_world(plain_raw)
    assert plain_world.levels["0"].tactile_paths == []
    dumped_plain = write_world(plain_world)
    assert "tactile_paths" not in dumped_plain

    with_tp_raw = {
        "format": FORMAT,
        "levels": [
            {
                **plain_raw["levels"][0],
                "tactile_paths": [
                    {"name": "main_strip", "path": [[1.0, 2.5], [6.0, 2.5], [11.0, 2.5]]},
                    {"name": "wide_branch", "path": [[6.0, 2.5], [6.0, 5.0]], "width": 0.4},
                ],
            }
        ],
    }
    tp_world = parse_world(with_tp_raw)
    tps = tp_world.levels["0"].tactile_paths
    assert len(tps) == 2
    assert isinstance(tps[0], TactilePath)
    assert tps[0].name == "main_strip" and tps[0].width == pytest.approx(0.30)
    assert len(tps[0].segments()) == 2
    assert tps[0].shape().area == pytest.approx(10.0 * 0.30, rel=1e-2)
    assert tps[1].width == pytest.approx(0.40)

    round_tripped = parse_world(yaml.safe_load(write_world(tp_world)))
    assert len(round_tripped.levels["0"].tactile_paths) == 2
    assert round_tripped.levels["0"].tactile_paths[0].name == "main_strip"
    assert round_tripped.levels["0"].tactile_paths[1].width == pytest.approx(0.40)
    shifted = round_tripped.levels["0"].shifted(2.0, -1.0)
    assert shifted.tactile_paths[0].path[0].x == pytest.approx(3.0)
    assert shifted.tactile_paths[0].path[0].y == pytest.approx(1.5)

    no_tp_dir = local_root / "worlds" / "tp_unknown"
    no_tp_dir.mkdir(parents=True, exist_ok=True)
    (no_tp_dir / "world.yaml").write_text(yaml.safe_dump(plain_raw, sort_keys=False))
    site_no_tp = open_site(no_tp_dir)
    spots_unknown = place.candidate_spots(site_no_tp, "bay_pair")
    assert {s.verdict[place.Rule.TACTILE_PATH] for s in spots_unknown} == {place.Verdict.UNKNOWN}

    south_spot = next(s for s in spots_unknown if s.frame.n[1] > 0.99 and 4.0 < s.objects[0].x < 8.0)
    front_y = max(float(g.bounds[3]) for o in south_spot.objects for g in (o.footprint, o.dock))

    fail_strip = TactilePath(path=[[0.5, front_y + 0.15 + 0.45], [11.5, front_y + 0.15 + 0.45]], name="close", width=0.30).shape()
    pass_strip = TactilePath(path=[[0.5, front_y + 0.15 + 0.65], [11.5, front_y + 0.15 + 0.65]], name="clear", width=0.30).shape()

    spots_fail = place.candidate_spots(site_no_tp, "bay_pair", facts=place.SiteFacts(tactile_paths=fail_strip))
    matched_fail = next(s for s in spots_fail if s.id == south_spot.id)
    assert matched_fail.verdict[place.Rule.TACTILE_PATH] is place.Verdict.FAIL

    spots_pass = place.candidate_spots(site_no_tp, "bay_pair", facts=place.SiteFacts(tactile_paths=pass_strip))
    matched_pass = next(s for s in spots_pass if s.id == south_spot.id)
    assert matched_pass.verdict[place.Rule.TACTILE_PATH] is place.Verdict.PASS

    auto_tp_dir = local_root / "worlds" / "tp_auto"
    auto_tp_dir.mkdir(parents=True, exist_ok=True)
    auto_doc = copy.deepcopy(plain_raw)
    auto_doc["levels"][0]["tactile_paths"] = [{"name": "close", "path": [[0.5, round(front_y + 0.60, 4)], [11.5, round(front_y + 0.60, 4)]], "width": 0.30}]
    (auto_tp_dir / "world.yaml").write_text(yaml.safe_dump(auto_doc, sort_keys=False))
    spots_auto = place.candidate_spots(open_site(auto_tp_dir), "bay_pair")
    matched_auto = next(s for s in spots_auto if s.id == south_spot.id)
    assert matched_auto.verdict[place.Rule.TACTILE_PATH] is place.Verdict.FAIL


def test_movable_tactile_clearance_and_demand_aware_relocation(local_root: Path) -> None:
    from arena_simulation_setup.tree.World import FORMAT

    _write_test_assets(local_root)
    disp_dir = local_root / "Common" / "Object" / "water_cooler"
    disp_dir.mkdir(parents=True, exist_ok=True)
    (disp_dir / "annotation.yaml").write_text(
        yaml.safe_dump(
            {
                "face": "+x",
                "bounding_box": [[-0.25, 0.25], [-0.25, 0.25], [0.0, 1.25]],
                "tags": ["domain::common", "kind::dispenser", "mount::floor"],
                "desc": "freestanding chilled water dispenser",
            }
        )
    )

    place.clear_cache()
    wdir = local_root / "worlds" / "tactile_demand_world"
    (wdir / "scenarios" / "study").mkdir(parents=True, exist_ok=True)
    world_doc = {
        "format": FORMAT,
        "levels": [
            {
                "id": "0",
                "zones": [{"name": "concourse", "polygon": [[0.0, 0.0], [24.0, 0.0], [24.0, 6.0], [0.0, 6.0]]}],
                "walls": [{"path": [[0.0, 0.0], [24.0, 0.0], [24.0, 6.0], [0.0, 6.0]], "closed": True}],
                "tactile_paths": [{"name": "south_guide", "path": [[0.5, 1.35], [23.5, 1.35]], "width": 0.30}],
                "objects": [
                    {"name": "encroaching_sign", "model": "Common/Object/wayfinding_sign", "pose": [5.0, 0.78, 0.0, 0.0, 0.0, 1.5708]},
                    {"name": "cooler_1", "model": "Common/Object/water_cooler", "pose": [3.5, 0.35, 0.0, 0.0, 0.0, 1.5708]},
                ],
            }
        ],
    }
    (wdir / "world.yaml").write_text(yaml.safe_dump(copy.deepcopy(world_doc), sort_keys=False))
    (wdir / "scenarios" / "study" / "scenario.yaml").write_text(
        yaml.safe_dump(
            {
                "format": "arena-scenario/2",
                "regions": {
                    "src_w": {
                        "type": "source",
                        "polygon": [{"x": 0.5, "y": 2.4}, {"x": 1.8, "y": 2.4}, {"x": 1.8, "y": 3.8}, {"x": 0.5, "y": 3.8}],
                        "config": {"rate_profile": [{"t": 0.0, "rate": 0.25}], "agent": {"agent_type": "adult", "sink_affinity": [{"sink": "snk_e", "weight": 1.0}]}},
                    },
                    "snk_e": {
                        "type": "sink",
                        "polygon": [{"x": 22.2, "y": 2.4}, {"x": 23.5, "y": 2.4}, {"x": 23.5, "y": 3.8}, {"x": 22.2, "y": 3.8}],
                    },
                },
            },
            sort_keys=False,
        )
    )

    site = open_site(wdir)
    cls_by_name = {c.name: c for c in MV.classify_site(site)}
    sign_c = cls_by_name["encroaching_sign"]
    cooler_c = cls_by_name["cooler_1"]

    assert sign_c.demand_class == "inert" and not sign_c.has_demand and not sign_c.powered
    assert cooler_c.demand_class == "fountain" and cooler_c.has_demand and cooler_c.powered

    facts = place.SiteFacts(
        entrances=(place.Entrance("west_in", "building", ((1.5, 3.0),), recipients=True),),
        courier_access=(22.5, 5.4),
        outlets=((3.0, 5.9), (8.5, 5.9)),
    )
    tactile_geom = place.level_tactile_paths(site.world.levels["0"], facts)
    assert tactile_geom is not None

    sign_before = MV.shoreline_exposure(site, "0", sign_c.footprint, facts=facts)  # type: ignore[arg-type]
    assert sign_before.cane_exposure_s_h > 0.5
    sign_cands = MV.candidate_relocations(site, sign_c, facts=facts, step_m=1.0, max_relocation_m=8.0)
    assert any("tactile_path" in sp.problems for sp in sign_cands)
    valid_sign = [sp for sp in sign_cands if sp.valid]
    assert valid_sign
    assert all(float(tactile_geom.distance(sp.footprint)) >= place.TACTILE_MARGIN_M - 1e-6 for sp in valid_sign)

    cooler_cands = MV.candidate_relocations(site, cooler_c, facts=facts, step_m=1.0, max_relocation_m=20.0)
    south_cooler_cands = [sp for sp in cooler_cands if sp.y < 1.0]
    assert south_cooler_cands
    assert all("tactile_path" in sp.problems for sp in south_cooler_cands)
    far_east_cands = [sp for sp in cooler_cands if sp.y > 5.0 and sp.x > 19.5]
    assert far_east_cands
    assert all("outlet_cable" in sp.problems for sp in far_east_cands)
    valid_cooler = [sp for sp in cooler_cands if sp.valid]
    assert valid_cooler
    for sp in valid_cooler:
        assert sp.y >= 2.2
        assert sp.cable_run_m is not None and sp.cable_run_m <= place.OUTLET_CABLE_M + 1e-6
        assert sp.service_zone is not None and float(tactile_geom.distance(sp.service_zone)) >= place.TACTILE_MARGIN_M - 1e-6
    # the cooler runs where it stands today: its present place has power, also where the site lists no outlet near it
    unlisted = place.SiteFacts(entrances=facts.entrances, courier_access=facts.courier_access, outlets=((23.0, 5.9),))
    near = MV.candidate_relocations(site, cooler_c, facts=unlisted, step_m=1.0, max_relocation_m=20.0)
    assert any(sp.valid for sp in near) and all(math.hypot(sp.x - 3.5, sp.y - 0.35) <= place.OUTLET_CABLE_M + 1.0 for sp in near if sp.valid and sp.x < 12.0)
    assert any("outlet_cable" in sp.problems for sp in near if 14.5 < sp.x < 17.0)

    nx, ny = 50, 14
    cane_grid = np.zeros((ny, nx), dtype=float)
    cane_grid[0:4, :] = 0.18
    groups = {
        "adult": search.Occupancy(0.0, 0.0, 0.5, np.full((ny, nx), 0.03, dtype=float)),
        "long_cane": search.Occupancy(0.0, 0.0, 0.5, cane_grid),
    }
    load_sp = next(s for s in place.candidate_spots(site, "loading_point", facts=facts) if s.valid)
    jt = MV.joint_movable_search(
        site,
        groups,
        mode="joint",
        rate_per_h=6.0,
        top=3,
        max_relocations=2,
        max_plans=4,
        step_m=1.5,
        max_relocation_m=8.0,
        loading=load_sp,
        facts=facts,
    )
    assert jt and jt[0].relocations
    assert jt[0].shoreline_after_s_h < jt[0].shoreline_before_s_h - 5.0
    by_rel = {r.name: r for r in jt[0].relocations}
    assert "cooler_1" in by_rel
    assert by_rel["cooler_1"].demand_class == "fountain"
    assert by_rel["cooler_1"].to_y >= 2.2
    assert by_rel["cooler_1"].to_x < 10.0


def test_sloped_level_floor_z_at_and_movable_z_rel(local_root: Path) -> None:
    from arena_simulation_setup.tree.World import FORMAT

    _write_test_assets(local_root)
    for mname, ann in (
        ("work_table", {"face": "+x", "bounding_box": [[-0.35, 0.35], [-0.65, 0.65], [0.0, 0.74]], "tags": ["domain::office", "kind::table", "mount::floor"]}),
        ("pc_monitor", {"face": "+x", "bounding_box": [[-0.10, 0.10], [-0.25, 0.25], [0.0, 0.40]], "tags": ["domain::office", "mount::floor"]}),
    ):
        d = local_root / "Common" / "Object" / mname
        d.mkdir(parents=True, exist_ok=True)
        (d / "annotation.yaml").write_text(yaml.safe_dump(ann))

    place.clear_cache()
    wdir = local_root / "worlds" / "sloped_concourse"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "world.yaml").write_text(
        yaml.safe_dump(
            {
                "format": FORMAT,
                "defaults": {"floor": False, "ceiling": False},
                "levels": [
                    {
                        "id": "0",
                        "zones": [
                            {"name": "lower_hall", "polygon": [[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]]},
                            {"name": "upper_slope", "polygon": [[10.0, 0.0], [30.0, 0.0], [30.0, 8.0], [10.0, 8.0]]},
                        ],
                        "walls": [{"path": [[0.0, 0.0], [30.0, 0.0], [30.0, 8.0], [0.0, 8.0]], "closed": True}],
                        "ramps": [
                            {"name": "slab_lower", "mouth": [0.0, 4.0], "size": [10.0, 8.0], "base": -2.35},
                            {"name": "slab_upper", "mouth": [10.0, 4.0], "size": [20.0, 8.0], "base": 1.18, "rise": 1.00},
                        ],
                        "objects": [
                            {"name": "lower_bin", "model": "Common/Object/trash_bin", "pose": [3.0, 0.45, -2.33, 0.0, 0.0, 1.5708]},
                            {"name": "upper_sign", "model": "Common/Object/wayfinding_sign", "pose": [20.0, 0.45, 1.70, 0.0, 0.0, 1.5708]},
                            {"name": "upper_table", "model": "Common/Object/work_table", "pose": [16.0, 0.50, 1.49, 0.0, 0.0, 1.5708]},
                            {"name": "upper_mon", "model": "Common/Object/pc_monitor", "pose": [16.0, 0.50, 2.23, 0.0, 0.0, 1.5708]},
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
    )

    site = open_site(wdir)
    lv = site.world.levels["0"]
    assert lv.floor_z_at(3.0, 4.0) == pytest.approx(-2.35)
    assert lv.floor_z_at(20.0, 4.0) == pytest.approx(1.68)

    cls_map = {c.name: c for c in MV.classify_site(site)}
    assert cls_map["lower_bin"].is_movable and cls_map["lower_bin"].z_rel == pytest.approx(0.02)
    assert cls_map["upper_sign"].is_movable and cls_map["upper_sign"].z_rel == pytest.approx(0.02)
    assert cls_map["upper_table"].is_movable and cls_map["upper_table"].rigid_children == ("upper_mon",)
    assert cls_map["upper_mon"].support_parent == "upper_table"

    cands = [sp for sp in MV.candidate_relocations(site, cls_map["upper_table"], step_m=2.0) if sp.valid]
    assert cands
    chosen = max(cands, key=lambda sp: sp.x)
    assert chosen.z == pytest.approx(lv.floor_z_at(chosen.x, chosen.y) + cls_map["upper_table"].z_rel)
    kids = MV._build_child_relocations(site, cls_map["upper_table"], chosen.x, chosen.y, chosen.yaw)
    assert len(kids) == 1
    assert kids[0].z == pytest.approx(chosen.z + 0.74)
    rel = MV.ObjectRelocation(
        name="upper_table",
        model=cls_map["upper_table"].model,
        category=cls_map["upper_table"].category,
        level="0",
        zone="upper_slope",
        from_x=cls_map["upper_table"].x,
        from_y=cls_map["upper_table"].y,
        from_yaw=cls_map["upper_table"].yaw,
        to_x=chosen.x,
        to_y=chosen.y,
        to_yaw=chosen.yaw,
        z=chosen.z,
        old_footprint=cls_map["upper_table"].footprint,  # type: ignore[arg-type]
        new_footprint=chosen.footprint,
        shoreline_before_s_h=10.0,
        shoreline_after_s_h=0.0,
        child_relocations=kids,
    )
    moved = MV.apply_relocations(site, [rel])
    after_objs = {o.name: o for o in moved.world.levels["0"].objects}
    assert after_objs["upper_table"].pose.position.z == pytest.approx(chosen.z)
    assert after_objs["upper_mon"].pose.position.z == pytest.approx(chosen.z + 0.74)


def test_p0b_infra_cli_layouts_separates_robot_only_and_relocated_joint_sharing_station_layout_id(local_root: Path) -> None:
    import json

    import pandas as pd
    from arena_simulation_setup.generative.flowedit import cli

    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    site = open_site(wdir)
    keep_out = MV.IN.keep_out(wdir / "scenarios" / "study" / "scenario.yaml")
    loading_spot = next(s for s in place.candidate_spots(site, "loading_point") if s.valid and s.zone == "concourse" and not any(s.keep_clear.intersects(k) for k in keep_out))
    lx, ly = loading_spot.objects[0].goto
    base_sp = search.Search(site, loading=loading_spot, keep_out=keep_out)
    base_rob = search.robot_only(base_sp)
    pin_args: list[str] = []
    for sp_pin in base_rob.layout.spots:
        if sp_pin.element.name != "loading_point":
            px, py = sp_pin.objects[0].goto
            pin_args.extend(["--pin", f"{sp_pin.element.name}={px},{py}"])

    rows = []
    for gx in np.arange(1.25, 18.75, 0.5):
        rows.append({"world": site.key, "group": "long_cane", "planner": "p", "stage": "s1", "x": float(gx), "y": 0.25, "cell_m": 0.5, "ped_seconds": 180.0})
        rows.append({"world": site.key, "group": "adult", "planner": "p", "stage": "s1", "x": float(gx), "y": 2.25, "cell_m": 0.5, "ped_seconds": 10.0})
    occ_pq = local_root / "infra_occupancy.parquet"
    pd.DataFrame(rows).to_parquet(occ_pq)

    out_suite = local_root / "suites" / "infra_collision_check" / "suite.yaml"
    rc = cli.main(
        [
            "infra",
            "layouts",
            "--site",
            str(wdir),
            "--scenario",
            "study",
            "--occupancy",
            str(occ_pq),
            "--loading",
            f"{lx},{ly}",
            *pin_args,
            "--travel-slack",
            "1.0",
            "--top",
            "1",
            "--random",
            "0",
            "--seeds",
            "1",
            "--rate",
            "12",
            "--search-mode",
            "joint",
            "--max-relocations",
            "2",
            "--out",
            str(out_suite),
        ]
    )
    assert rc == 0
    suite_doc = yaml.safe_load(out_suite.read_text())
    manifest = json.loads((out_suite.parent / "layouts.json").read_text())

    rob_rec = next(r for r in manifest["runs"] if r["role"] == "robot_only")
    jnt_rec = next(r for r in manifest["runs"] if r["role"] == "joint")
    assert jnt_rec["station_layout_id"] == rob_rec["layout_id"]
    assert jnt_rec["layout_id"] != rob_rec["layout_id"]
    assert len(suite_doc["stages"]) == 2
    assert {s["map"] for s in suite_doc["stages"]} == {
        f"{site.key}__layout_{rob_rec['layout_id']}",
        f"{site.key}__layout_{jnt_rec['layout_id']}",
    }

    rob_world = yaml.safe_load((Path(manifest["worlds"][rob_rec["layout_id"]]) / "world.yaml").read_text())
    jnt_world = yaml.safe_load((Path(manifest["worlds"][jnt_rec["layout_id"]]) / "world.yaml").read_text())
    rob_objs = {o["name"]: o["pose"] for o in rob_world["levels"][0]["objects"]}
    jnt_objs = {o["name"]: o["pose"] for o in jnt_world["levels"][0]["objects"]}
    assert rob_objs["south_bench"][1] == pytest.approx(0.36, abs=1e-3)
    assert any(abs(jnt_objs[nm][1] - rob_objs[nm][1]) > 1.0 for nm in ("south_bench", "south_sign", "south_bin"))


def test_p0c_flowgraph_humansim_scanned_map_preservation_and_move_z_replay(local_root: Path) -> None:
    from arena_simulation_setup.generative.flowedit import prefill
    from arena_simulation_setup.generative.flowedit.edit import apply, dump_edits

    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    wdoc = yaml.safe_load((wdir / "world.yaml").read_text())
    wdoc["levels"][0]["ramps"] = [{"name": "slope_n", "mouth": [6.0, 6.0], "size": [8.0, 4.0], "base": 0.40, "rise": 0.60}]
    wdoc["levels"][0]["objects"].append({"name": "3dgs_cooler", "model": "Common/Object/water_dispenser", "pose": [11.5, 0.35, 0.0, 0.0, 0.0, 1.5708]})
    (wdir / "world.yaml").write_text(yaml.safe_dump(wdoc, sort_keys=False))

    site = open_site(wdir)
    tags_fn = prefill.world_tags(site.root, site.graph)
    prefill.prefill(site.graph, [prefill.Stage.CLASS], tags_fn)

    write_costmap(site, wdir)
    base_png = cv2.imread(str(wdir / "map" / "0.png"), cv2.IMREAD_GRAYSCALE)
    assert base_png is not None
    base_meta = yaml.safe_load((wdir / "map" / "0.yaml").read_text())

    def to_rc(x: float, y: float) -> tuple[int, int]:
        res = float(base_meta["resolution"])
        ox, oy = float(base_meta["origin"][0]), float(base_meta["origin"][1])
        col = int(math.floor((x - ox) / res))
        row = base_png.shape[0] - 1 - int(math.floor((y - oy) / res))
        return row, col

    sr, sc = to_rc(10.0, 2.5)
    base_png[sr - 1 : sr + 2, sc - 1 : sc + 2] = 0
    cv2.imwrite(str(wdir / "map" / "0.png"), base_png)

    scen_path = wdir / "scenarios" / "study" / "scenario.yaml"
    sdoc = yaml.safe_load(scen_path.read_text())
    sdoc["objects"] = [{"name": "south_bench", "model": "Common/Object/corridor_bench", "pose": [10.0, 0.36, 0.0, 0.0, 0.0, 1.5708], "extra": {"tag": "keep_me"}}]
    scen_path.write_text(yaml.safe_dump(sdoc, sort_keys=False))

    cls_map = {c.name: c for c in MV.classify_site(site)}
    dest_z = site.world.levels["0"].floor_z_at(9.0, 7.5)
    assert dest_z > 0.4
    rel_cooler = MV.ObjectRelocation(
        name="3dgs_cooler",
        model="Common/Object/water_dispenser",
        category=MV.MovableCategory.MOVABLE_AMENITY,
        level="0",
        zone="concourse",
        from_x=11.5,
        from_y=0.35,
        from_yaw=1.5708,
        to_x=9.0,
        to_y=7.65,
        to_yaw=-1.5708,
        z=dest_z,
        old_footprint=cls_map["3dgs_cooler"].footprint,  # type: ignore[arg-type]
        new_footprint=place._placed(cls_map["3dgs_cooler"].local_footprint, 9.0, 7.65, -1.5708),  # type: ignore[arg-type]
        shoreline_before_s_h=20.0,
        shoreline_after_s_h=1.0,
        demand_class="fountain",
        access_walk_before_m=8.0,
        access_walk_after_m=9.0,
    )
    rel_bench = MV.ObjectRelocation(
        name="south_bench",
        model="Common/Object/corridor_bench",
        category=MV.MovableCategory.MOVABLE_FURNITURE,
        level="0",
        zone="concourse",
        from_x=10.0,
        from_y=0.36,
        from_yaw=1.5708,
        to_x=12.0,
        to_y=7.60,
        to_yaw=-1.5708,
        z=dest_z,
        old_footprint=cls_map["south_bench"].footprint,  # type: ignore[arg-type]
        new_footprint=place._placed(cls_map["south_bench"].local_footprint, 12.0, 7.60, -1.5708),  # type: ignore[arg-type]
        shoreline_before_s_h=25.0,
        shoreline_after_s_h=1.0,
        demand_class="gathering_area",
        access_walk_before_m=8.0,
        access_walk_after_m=9.5,
    )

    moved_site = MV.apply_relocations(site, [rel_cooler, rel_bench])
    edits_doc = dump_edits(moved_site)
    replayed = open_site(wdir)
    for ed in edits_doc["edits"]:
        replayed = apply(replayed, ed["type"], ed["target"], ed.get("params"))
    rep_objs = {o.name: o for o in replayed.world.levels["0"].objects}
    assert any("z" in e.get("params", {}) for e in edits_doc["edits"])
    assert rep_objs["3dgs_cooler"].pose.position.z == pytest.approx(dest_z, abs=1e-4)

    keep_out = MV.IN.keep_out(scen_path)
    loading_spot = next(s for s in place.candidate_spots(site, "loading_point") if s.valid and s.zone == "concourse" and not any(s.keep_clear.intersects(k) for k in keep_out))
    sp = search.Search(site, loading=loading_spot, keep_out=keep_out)
    rob = search.robot_only(sp)
    jplan = MV.JointScored(scored=rob, relocations=(rel_cooler, rel_bench), mode=MV.SearchMode.JOINT, site_after=moved_site)
    saved_dir = MV.save_joint_layout(site, jplan, wdir / "scenarios" / "study", check=False)

    saved_scen = yaml.safe_load((saved_dir / "scenarios" / "study" / "scenario.yaml").read_text())
    scen_objs = {o["name"]: o for o in saved_scen.get("objects") or []}
    assert scen_objs["3dgs_cooler"]["humansim"]["type"] == "fountain"
    assert "thirst" in scen_objs["3dgs_cooler"]["humansim"]["satisfies"]
    assert scen_objs["south_bench"]["extra"] == {"tag": "keep_me"}
    assert scen_objs["south_bench"]["humansim"]["type"] == "gathering_area"

    saved_png = cv2.imread(str(saved_dir / "map" / "0.png"), cv2.IMREAD_GRAYSCALE)
    assert saved_png is not None
    assert int(saved_png[sr, sc]) == 0
    old_r, old_c = to_rc(11.5, 0.35)
    new_r, new_c = to_rc(9.0, 7.65)
    assert int(saved_png[old_r, old_c]) >= 250
    assert int(saved_png[new_r, new_c]) == 0
    bay_spot = next(s for s in rob.layout.spots if s.element.name == "bay_pair")
    br, bc = to_rc(*bay_spot.objects[0].goto)
    assert int(saved_png[br, bc]) >= 250


def test_p1_asa_31_kinds_priority_powered_shut_doors_split_docks_and_perf_parity(local_root: Path) -> None:
    from arena_simulation_setup.generative.flowedit import infra as IN
    from arena_simulation_setup.generative.flowedit.edit import EditType, apply
    from arena_simulation_setup.tree.World import FORMAT, parse_world, static_shut_doors

    import arena_assets.semantic

    asa_path = Path(arena_assets.semantic.__file__).with_name("asa.yaml")
    asa_doc = yaml.safe_load(asa_path.read_text())
    assert set(asa_doc["facets"]["kind"]["values"]["object"]) == set(MV.ASA_OBJECT_KINDS)
    assert len(MV.ASA_OBJECT_KINDS) == 31

    assert MV.classify_by_semantics("Common/Object/corridor_bench", name="lift_lobby_bench_1", tags=["kind::bench"]) == (MV.MovableCategory.MOVABLE_FURNITURE, "kind::bench")
    assert MV.classify_by_semantics("Common/Object/trash_bin", name="door_trash_bin_2", tags=["kind::bin"]) == (MV.MovableCategory.MOVABLE_AMENITY, "kind::bin")
    assert MV.classify_by_semantics("Common/Object/corridor_bench", tags=["kind::bench", "mount::wall"]) == (MV.MovableCategory.FIXED_ARCHITECTURE, "mount::wall")

    d_cls, d_blk, d_pow = MV.resolve_demand_class(
        "Common/Object/wayfinding_sign",
        tags=["kind::sign"],
        desc="Freestanding sign beside a watercooler fountain chair and desk",
    )
    assert d_cls == "inert" and d_blk is None and not d_pow
    assert MV.resolve_demand_class("smu_v4_service_kiosk_01", tags=["kind::counter"])[2] is True
    assert MV.resolve_demand_class("Common/Object/parcel_locker", tags=["kind::container"])[2] is True

    door_world = parse_world(
        {
            "format": FORMAT,
            "levels": [
                {
                    "id": "0",
                    "zones": [
                        {"name": "a", "polygon": [[0.0, 0.0], [5.0, 0.0], [5.0, 4.0], [0.0, 4.0]]},
                        {"name": "b", "polygon": [[5.0, 0.0], [10.0, 0.0], [10.0, 4.0], [5.0, 4.0]]},
                    ],
                    "walls": [
                        {"path": [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0]], "closed": True},
                        {"path": [[5.0, 0.0], [5.0, 1.2]]},
                        {"path": [[5.0, 2.8], [5.0, 4.0]]},
                    ],
                    "doors": [
                        {"name": "staff_door", "start": [5.0, 1.2], "end": [5.0, 2.8], "semantics": [{"preset": "gate", "params": {"locked": True, "authorized": ["staff"]}}]},
                    ],
                }
            ],
        }
    )
    lv0 = door_world.levels["0"]
    assert [d.name for d in static_shut_doors(lv0)] == ["staff_door"]
    assert [d.name for d in static_shut_doors(lv0, agents=("jackal",))] == ["staff_door"]
    assert static_shut_doors(lv0, agents=("staff",)) == []
    grid_jackal, (ox, oy) = lv0.render_grid(resolution=0.05)
    grid_staff, _ = lv0.render_grid(resolution=0.05, agents=("staff",))
    dc = int(math.floor((5.0 - ox) / 0.05))
    dr = grid_jackal.shape[0] - 1 - int(math.floor((2.0 - oy) / 0.05))
    assert int(grid_jackal[dr, dc]) == 0
    assert int(grid_staff[dr, dc]) == 255

    ang = math.radians(60.0)
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    L, hw = 40.0, 6.0
    slanted_floor = shapely.Polygon(
        [
            (-hw * nx, -hw * ny),
            (L * ux - hw * nx, L * uy - hw * ny),
            (L * ux + hw * nx, L * uy + hw * ny),
            (hw * nx, hw * ny),
        ]
    )
    e_start = place.Entrance("dock_start", "building", ((2.5 * ux, 2.5 * uy),), recipients=True)
    e_end = place.Entrance("dock_end", "building", (((L - 2.5) * ux, (L - 2.5) * uy),), recipients=True)
    cfg = IN.SiteConfig(site="slanted_60", facts=place.SiteFacts(entrances=(e_start, e_end), courier_access=(5.0 * ux, 5.0 * uy)), crowd_side="left")
    scen_split, vis_split, types_split = IN.entrance_crowd(cfg, slanted_floor, rate=2.0, visitor_rate_per_h=12.0, split_docks=True)
    src_p = shapely.Polygon([(p["x"], p["y"]) for p in scen_split["regions"]["dock_end_adult"]["polygon"]])
    snk_p = shapely.Polygon([(p["x"], p["y"]) for p in scen_split["regions"]["dock_end_sink"]["polygon"]])
    assert src_p.intersection(snk_p).area < 1e-3
    inward_x, inward_y = -ux, -uy
    left_in_x, left_in_y = -inward_y, inward_x
    d_vec = (src_p.centroid.x - snk_p.centroid.x, src_p.centroid.y - snk_p.centroid.y)
    assert d_vec[0] * left_in_x + d_vec[1] * left_in_y > 0.5
    assert vis_split is not None
    assert vis_split["regions"]["dock_end_locker_adult"]["polygon"] == scen_split["regions"]["dock_end_adult"]["polygon"]
    exit_pose = types_split["locker_visitor__dock_end_adult.yaml"]["sequences"]["leave"]["steps"]["exit"]["target_pose"]
    assert snk_p.buffer(0.05).covers(shapely.Point(exit_pose["x"], exit_pose["y"]))

    _write_test_assets(local_root)
    place.clear_cache()
    wdir = _build_corridor_world(local_root)
    site = open_site(wdir)
    walk_before = place.walking_paths(site, "0")
    moved_bench_site = apply(site, EditType.MOVE, "obj:south_bench", {"x": 10.0, "y": 7.5, "yaw": -1.5708})
    walk_after = place.walking_paths(moved_bench_site, "0")
    assert walk_before is walk_after

    full_spots = {s.id: s for s in place.candidate_spots(site, "bay_pair") if s.zone == "side_room"}
    crop_spots = {s.id: s for s in place.candidate_spots(site, "bay_pair", zones=["side_room"])}
    assert set(full_spots) == set(crop_spots) and full_spots
    for sid, s_full in full_spots.items():
        s_crop = crop_spots[sid]
        assert s_crop.corridor_m == s_full.corridor_m
        assert s_crop.verdicts == s_full.verdicts
