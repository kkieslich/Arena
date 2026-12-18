"""A corridor world with a bench, a sign and a bin in the long-cane users' way, its walkers and its assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from arena_simulation_setup.generative.flowedit.search import Occupancy
from flowedit_docks import write_docked_assets


def write_test_assets(root: Path) -> None:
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


def build_corridor_world(root: Path) -> Path:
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


def group_occupancies() -> dict[str, Occupancy]:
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
