"""The crowd forecaster's corpus: random concourses, their crowd, and valid rearrangements of what moves in them."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

pytest.importorskip("shapely")
yaml = pytest.importorskip("yaml")

from arena_simulation_setup.generative.flowedit import crowd_corpus as C  # noqa: E402
from arena_simulation_setup.generative.flowedit import movable, place  # noqa: E402
from arena_simulation_setup.generative.flowedit.edit import open_site  # noqa: E402
from arena_simulation_setup.generative.world import WorldGenerator, WorldGeneratorType  # noqa: E402


@pytest.mark.parametrize("seed", range(6))
def test_a_drawn_concourse_is_one_the_generator_takes(seed: int) -> None:
    config = C.concourse_config(random.Random(seed))
    world = WorldGenerator(WorldGeneratorType.CONCOURSE, config, seed=seed).compute()
    assert any(zone.name == "dock_start" for zone in world.levels["0"].zones)


def test_a_building_gets_the_study_crowd_between_its_ends(local_root: Path) -> None:
    root = C.concourse("corpus_test", 1)
    doc = yaml.safe_load((root / "scenarios" / C.SCENARIO / "scenario.yaml").read_text())
    sources = [name for name, region in doc["regions"].items() if region["type"] == "source"]
    record = yaml.safe_load((root / C.RECORD).read_text())
    assert len(sources) == 3 * len(record["entrances"]) >= 6
    assert sum(doc["regions"][s]["config"]["rate_profile"][0]["rate"] for s in sources) == pytest.approx(record["rate"], rel=1e-3)
    assert C.concourse("corpus_test_again", 1) != root
    assert (local_root / "worlds" / "corpus_test_again" / "world.yaml").read_text() == (root / "world.yaml").read_text()


def test_a_rearrangement_is_drawn_by_its_seed_and_passes_the_placement_rules(local_root: Path) -> None:
    root = C.concourse("corpus_test", 1)
    site = open_site(root)
    scenario = root / "scenarios" / C.SCENARIO
    drawn = [C.rearrange(site, scenario, 3) for _ in range(2)]
    poses = [[(m.name, m.to_x, m.to_y, m.to_yaw) for m in d.moves] for d in drawn]
    assert poses[0] == poses[1]
    for found in drawn[:1]:
        if found.stations is not None:
            assert place.check_layout(movable.apply_relocations(site, found.moves), found.stations) == []
            assert set(C.parked_at(found.stations)) == {"charger_1", "charger_2", "bay_1", "bay_2"}


def test_a_written_world_shares_its_building_s_models(local_root: Path) -> None:
    root = C.concourse("corpus_test", 1)
    (root / "assets").mkdir()
    (root / "assets" / "model").write_text("mesh")
    copy = C.write_world(open_site(root), "corpus_copy", root / "scenarios" / C.SCENARIO)
    assert (copy / "assets" / "model").read_text() == "mesh"
    assert (copy / "scenarios" / C.SCENARIO / "scenario.yaml").is_file()
