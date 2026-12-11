from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from arena_simulation_setup.generative.flowedit import run as R
from arena_simulation_setup.generative.flowedit import settings as S
from arena_simulation_setup.generative.flowedit import split as SP
from arena_simulation_setup.generative.flowedit import suite as SU
from arena_simulation_setup.generative.flowedit.cli import main
from arena_simulation_setup.generative.flowedit.edit import EditType, open_site

pytestmark = pytest.mark.usefixtures("local_root")

HOSPITAL = Path(__file__).resolve().parents[2] / "worlds" / "hospital_1"
CROWD = {"count": 2, "entrances": {"rate": 0}}
STAGE_KEYS = {"name", "map", "robot", "modes", "episodes", "seed", "timeout", "config"}


@pytest.fixture(autouse=True)
def offline_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage check without its model findings: unit tests run with the asset network off, so bucket models do not
    resolve here; the point checks run as on a recording machine."""
    real = SU.check_stage
    monkeypatch.setattr(SU, "check_stage", lambda root, scenario, seed: [f for f in real(root, scenario, seed) if f.point != "model"])


@pytest.fixture
def worlds(local_root: Path) -> Path:
    root = local_root / "worlds"
    shutil.copytree(HOSPITAL, root / "hospital_1")
    return root


@pytest.fixture
def split(worlds: Path, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """A split over hospital_1 and two of its edits saved as `flowedit generate` would, the second held out at test seeds."""
    base = open_site(worlds / "hospital_1", "queue")
    crowd = S.load(CROWD)
    train = R.prepare(base, base, [R.Edit(EditType.FUNCTION, "obj:fountain", {"dwell": 20})], crowd, 0).site.name
    held = R.prepare(base, base, [R.Edit(EditType.FUNCTION, "obj:fountain", {"dwell": 5})], crowd, 0).site.name
    doc = {
        "format": SP.SPLIT_FORMAT,
        "sources": {"hospital_1": {"scenario": "queue"}},
        "duration": 120,
        "settings": CROWD,
        "seeds": {"train": [1, 2], "held_out_edits": [6]},
        "partitions": {"train": ["hospital_1", train], "held_out_edits": [held], "held_out_worlds": []},
    }
    path = tmp_path / "pilot.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path, doc


def _suite(split: Path, worlds: Path, out: Path, *extra: str) -> dict[str, Any]:
    assert main(["suite", str(split), "--worlds", str(worlds), "--no-generate", "--out", str(out), *extra]) == 0
    # a flat `<name>.yaml` --out writes the bundle `<name>/suite.yaml` arena_evaluation resolves
    text = SU.bundle_file(out).read_text()
    assert text.startswith(SU.MARKER)
    return yaml.safe_load(text)


def test_suites_are_bundles_and_flat_suites_of_older_writers_still_read(tmp_path: Path) -> None:
    suites = tmp_path / "suites"
    bundle = suites / "infra_x" / "suite.yaml"
    # every --out form names the bundle arena_evaluation resolves `--suite infra_x` to
    assert SU.bundle_file(bundle) == SU.bundle_file(suites / "infra_x.yaml") == SU.bundle_file(suites / "infra_x") == bundle
    assert SU.is_bundle(bundle) and not SU.is_bundle(suites / "infra_x.yaml")
    assert SU.name_of(bundle) == SU.name_of(suites / "infra_x.yaml") == "infra_x"
    assert SU.suites_dir(bundle) == SU.suites_dir(suites / "infra_x.yaml") == suites
    # siblings and the files that belong to a suite keep its format
    assert SU.sibling(bundle, "infra_x_site") == suites / "infra_x_site" / "suite.yaml"
    assert SU.sibling(suites / "infra_x.yaml", "infra_x_site") == suites / "infra_x_site.yaml"
    assert SU.beside(bundle, "layouts.json") == suites / "infra_x" / "layouts.json"
    assert SU.beside(suites / "infra_x.yaml", "layouts.json") == suites / "infra_x.layouts.json"
    assert SU.contest_out(bundle) == tmp_path / "contests" / "infra_x" / "contest.yaml"
    # a name is found as a bundle, else as a flat file an older writer left, else as the bundle to write
    assert SU.find_suite(suites, "infra_x") == bundle
    (suites / "infra_x.yaml").parent.mkdir(parents=True)
    (suites / "infra_x.yaml").write_text("stages: []\n")
    assert SU.find_suite(suites, "infra_x") == suites / "infra_x.yaml"
    bundle.parent.mkdir()
    bundle.write_text("stages: []\n")
    assert SU.find_suite(suites, "infra_x") == bundle
    assert SU.default_out(Path("peds_pilot.yaml")).parts[-3:] == ("suites", "flowedit_peds_pilot", "suite.yaml")


def test_stage_names_parse_back() -> None:
    assert SU.parse_stage_name(SU.stage_name("hospital_1__move_fountain__6e1d6873", 7)) == ("hospital_1__move_fountain__6e1d6873", 7)
    assert SU.parse_stage_name("hospital_1__s12") == ("hospital_1", 12)
    for bad in ("hospital_1", "hospital_1__sx", "__s3"):
        with pytest.raises(ValueError, match="no flowedit stage name"):
            SU.parse_stage_name(bad)
    with pytest.raises(ValueError, match="would not parse back"):
        SU.stage_name("odd__s4", 1)


def test_every_job_is_one_stage_and_every_edit_pairs_with_its_base_at_its_seed(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, doc = split
    suite = _suite(path, worlds, tmp_path / "flowedit_pilot.yaml")
    stages = suite["stages"]
    jobs = SP.jobs(doc)
    assert [(s["map"], s["seed"]) for s in stages] == [(j.world, j.seed) for j in jobs]
    assert len({s["name"] for s in stages}) == len(stages) == 6
    assert all(set(s) == STAGE_KEYS and SU.parse_stage_name(s["name"]) == (s["map"], s["seed"]) for s in stages)
    by_name = {s["name"]: s for s in stages}
    pairs = SU.pairs(suite)
    edits = [s for s in stages if SP.base_of(s["map"]) != s["map"]]
    assert set(pairs) == {s["name"] for s in edits}
    for edit, base in pairs.items():
        assert by_name[edit]["seed"] == by_name[base]["seed"] and by_name[base]["map"] == "hospital_1"
        # the same reader settings and seed name the same scenario in both worlds: the same people
        assert by_name[edit]["config"]["scenario"] == by_name[base]["config"]["scenario"]
    # the held-out edit runs at seed 6, so the base world gets a reference stage there
    assert "hospital_1__s6" in by_name and any(j.reference and j.seed == 6 for j in jobs)
    out = capsys.readouterr().out
    assert "arena evaluation benchmark --suite flowedit_pilot" in out and "--lanes 2" in out
    # the parked robot of a crowd-only run comes up without a navstack
    assert "--contest '[{name: peds_only, mobile: none}]'" in out
    assert yaml.safe_load(SU.CONTEST) == [{"name": "peds_only", "mobile": "none"}]


def test_stages_park_an_unseen_robot_and_last_the_split_s_duration(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path) -> None:
    path, _ = split
    suite = _suite(path, worlds, tmp_path / "s.yaml", "--robot", "mpo700")
    assert suite["references"] is False and suite["launch"]["human.robots.visible"] == "false" and suite["launch"]["lockstep"] == "true"
    # Box2D on every machine, also where a GPU would make flatsim take Warp
    assert suite["launch"]["sim.flatsim.physics"] == "box2d"
    # the recorder leaves the skeleton frames out, so hri_producer stays idle
    assert suite["record"] == {"exclude": ["tf_humans"]}
    for s in suite["stages"]:
        assert s["timeout"] == 120.0 and s["episodes"] == 1 and s["robot"] == "mpo700"
        assert s["modes"] == {"robots": "stationary", "obstacles": "scenario"}
        assert s["config"]["stationary"] == {"pos_x": SU.PARK, "pos_y": SU.PARK}


def test_every_stage_s_scenario_is_written_into_its_world(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path) -> None:
    path, _ = split
    suite = _suite(path, worlds, tmp_path / "s.yaml")
    for s in suite["stages"]:
        scenario = worlds / s["map"] / "scenarios" / s["config"]["scenario"]["file"] / "scenario.yaml"
        assert scenario.is_file(), scenario
        assert s["config"]["scenario"]["file"] == R.scenario_name("queue", SP.crowd(yaml.safe_load(path.read_text())), s["seed"])


def test_a_partition_and_a_dry_run(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, doc = split
    out = tmp_path / "dry.yaml"
    assert main(["suite", str(path), "--worlds", str(worlds), "--no-generate", "--out", str(out), "--partition", "held_out_edits", "--dry-run"]) == 0
    assert not out.exists()
    printed = yaml.safe_load(capsys.readouterr().out)
    assert [s["name"] for s in printed["stages"]] == [SU.stage_name(j.world, j.seed) for j in SP.jobs(doc, ["held_out_edits"])]
    held = doc["partitions"]["held_out_edits"][0]
    assert not (worlds / held / "scenarios" / printed["stages"][-1]["config"]["scenario"]["file"]).exists()


def test_no_references_leaves_out_the_base_worlds_added_for_pairing(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path) -> None:
    path, doc = split
    held = doc["partitions"]["held_out_edits"][0]
    paired = _suite(path, worlds, tmp_path / "paired.yaml", "--partition", "held_out_edits")
    alone = _suite(path, worlds, tmp_path / "alone.yaml", "--partition", "held_out_edits", "--no-references")
    assert [s["map"] for s in paired["stages"]] == ["hospital_1", held]
    assert alone["stages"] == [s for s in paired["stages"] if s["map"] == held]


def test_a_built_suite_has_one_stage_per_job_and_a_dry_build_writes_no_scenario(split: tuple[Path, dict[str, Any]], worlds: Path) -> None:
    _, doc = split
    lines: list[str] = []
    suite = SU.build(doc, SP.crowd(doc), worlds=worlds, robot="mpo700", regenerate=False, dry_run=True, log=lines.append)
    assert [(s["name"], s["robot"]) for s in suite["stages"]] == [(SU.stage_name(j.world, j.seed), "mpo700") for j in SP.jobs(doc)]
    assert not any((worlds / s["map"] / "scenarios" / s["config"]["scenario"]["file"]).exists() for s in suite["stages"])
    assert all(line.startswith("note: [") for line in lines)


def test_a_suite_flowedit_did_not_write_is_kept(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path) -> None:
    path, _ = split
    # the bundle a flat `--out theirs.yaml` writes, `theirs/suite.yaml`, holds a suite another writer left
    flat = tmp_path / "theirs.yaml"
    out = SU.bundle_file(flat)
    out.parent.mkdir()
    out.write_text("stages: []\n")
    for given in (out, flat):
        assert main(["suite", str(path), "--worlds", str(worlds), "--no-generate", "--out", str(given)]) == 1
        assert out.read_text() == "stages: []\n"
    assert main(["suite", str(path), "--worlds", str(worlds), "--no-generate", "--out", str(out), "--force"]) == 0
    assert out.read_text().startswith(SU.MARKER)


def test_a_suite_without_an_edit_s_base_stage_is_refused() -> None:
    with pytest.raises(ValueError, match="no stage hospital_1__s3"):
        SU.suite_doc([SU.stage("hospital_1__function_fountain__ab", 3, "x", 60.0)])
    with pytest.raises(ValueError, match="appear twice"):
        SU.suite_doc([SU.stage("hospital_1", 1, "x", 60.0)] * 2)


def test_the_shipped_pilot_lists_one_stage_per_job() -> None:
    doc = SP.load(Path(SP.__file__).parent / "splits" / "peds_pilot.yaml")
    names = [SU.stage_name(j.world, j.seed) for j in SP.jobs(doc)]
    assert len(names) == len(set(names)) == len(SP.jobs(doc))
    assert all(SU.parse_stage_name(n)[1] in (1, 2, 3, 4, 5, 6, 7, 8) for n in names)


def test_a_test_crowd_is_its_own_suite_of_its_partitions(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path) -> None:
    path, doc = split
    (tmp_path / "orca.yaml").write_text("local_planner: orca\n")
    path.write_text(yaml.safe_dump({**doc, "crowds": {"orca": {"settings": "orca.yaml", "partitions": ["held_out_edits"]}}}))
    suite = _suite(path, worlds, tmp_path / "orca_suite.yaml", "--crowd", "orca")
    # the held-out edit and its base world as reference, at seed 6, under the merged settings' scenario
    merged = SP.crowd(SP.load(path), name="orca")
    assert [s["name"] for s in suite["stages"]] == ["hospital_1__s6", f"{doc['partitions']['held_out_edits'][0]}__s6"]
    assert {s["config"]["scenario"]["file"].split("_")[-2] for s in suite["stages"]} == {S.digest(merged)[:8]}
    assert SU.suite_name(path, "orca") == "flowedit_pilot__orca" and SU.suite_name(path) == "flowedit_pilot"
    # a crowd asked for on partitions it does not run on would be an empty suite
    assert main(["suite", str(path), "--worlds", str(worlds), "--no-generate", "--out", str(tmp_path / "empty.yaml"), "--crowd", "orca", "--partition", "train"]) == 1
    assert not (tmp_path / "empty.yaml").exists() and not (tmp_path / "empty").exists()


TASK = {"start": [10.0, 2.0, 1.5708], "phases": [{"loop": [{"goto": [14.8, 22.9, -0.82], "tolerance_angle": 3.1416}, {"goto": [10.0, 2.0, -1.5708], "tolerance_angle": 3.1416}]}]}
CONTEST = [{"name": "dwb_blind", "mobile": {"driver": "nav2", "local_planner": "dwb"}}, {"name": "drlvo", "mobile": "drl", "mobile.planner": "drlvo"}]


def test_a_robot_task_drives_every_stage_among_the_robot_free_suite_s_people(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, doc = split
    plain = _suite(path, worlds, tmp_path / "plain.yaml")
    path.write_text(yaml.safe_dump({**doc, "robot_task": TASK, "contest": CONTEST}))
    capsys.readouterr()
    suites = tmp_path / "imported" / "suites"
    driven = _suite(path, worlds, suites / "flowedit_pilot.yaml")
    assert driven["launch"]["human.robots.visible"] == "true" and driven["launch"]["lockstep"] == "true"
    assert [s["name"] for s in driven["stages"]] == [s["name"] for s in plain["stages"]] and SU.pairs(driven) == SU.pairs(plain)
    for with_robot, without in zip(driven["stages"], plain["stages"], strict=True):
        assert set(with_robot) == STAGE_KEYS and with_robot["modes"] == {"robots": "scenario", "obstacles": "scenario"}
        assert with_robot["config"] == {"scenario": {"file": R.scenario_name("queue", SP.crowd(doc), with_robot["seed"], TASK)}}
        scenarios = worlds / with_robot["map"] / "scenarios"
        robot_doc = yaml.safe_load((scenarios / with_robot["config"]["scenario"]["file"] / "scenario.yaml").read_text())
        crowd_doc = yaml.safe_load((scenarios / without["config"]["scenario"]["file"] / "scenario.yaml").read_text())
        assert robot_doc["humans"] == crowd_doc["humans"] and len(robot_doc["robots"]) == 1 and "robots" not in crowd_doc
    assert (suites / "flowedit_pilot" / "suite.yaml").is_file() and not (suites / "flowedit_pilot.yaml").exists()
    contest = yaml.safe_load((tmp_path / "imported" / "contests" / "flowedit_pilot" / "contest.yaml").read_text())
    assert contest == {"name": "flowedit_pilot", "contestants": CONTEST}
    assert "--suite flowedit_pilot --contest flowedit_pilot --lanes 2" in capsys.readouterr().out
    # elsewhere than a suites directory the contest lands in the suite's bundle
    _suite(path, worlds, tmp_path / "s.yaml")
    assert yaml.safe_load((tmp_path / "s" / "contest.yaml").read_text())["contestants"] == CONTEST


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"robot_task": {**TASK, "phases": [{"goto": "laboratory"}]}}, "name a target"),
        ({"robot_task": {**TASK, "phases": [{"loop": [{"goto": [14.8, 22.9, 0.0]}, {"goto": "fountain"}]}]}}, "name a target"),
        ({"robot_task": {**TASK, "start": "central_hallway"}}, "not the zone"),
        ({"robot_task": {**TASK, "phases": []}}, "no phases"),
        ({"robot_task": {**TASK, "speed": 1.0}}, "unknown keys"),
        ({"robot_task": TASK, "settings": {**CROWD, "robot": {"start": [10.0, 2.0, 0.0]}}}, "both give the robot"),
        ({"contest": CONTEST}, "without a robot_task"),
        ({"robot_task": TASK, "contest": [*CONTEST, CONTEST[0]]}, "appear twice"),
        ({"robot_task": TASK, "contest": [{"mobile": "drl"}]}, "each a mapping with a name"),
    ],
)
def test_a_robot_task_gives_every_goto_as_a_pose_and_a_contest_needs_one(split: tuple[Path, dict[str, Any]], change: dict[str, Any], match: str) -> None:
    _, doc = split
    with pytest.raises(ValueError, match=match):
        SP.check({**doc, **change})


def test_a_sweep_refuses_a_robot_task(split: tuple[Path, dict[str, Any]], tmp_path: Path) -> None:
    _, doc = split
    with pytest.raises(ValueError, match="record it with `flowedit suite`"):
        SP.sweep({**doc, "robot_task": TASK}, tmp_path / "runs", regenerate=False, log=lambda _: None)
    assert not (tmp_path / "runs").exists()


def test_the_shipped_h2_split_runs_its_planners_on_data_v2_s_fountain_move_and_controls() -> None:
    splits = Path(SP.__file__).parent / "splits"
    h2, v2 = SP.load(splits / "h2_planners.yaml"), SP.load(splits / "peds_v2.yaml")
    worlds = h2["partitions"]["train"]
    names = [SU.stage_name(j.world, j.seed) for j in SP.jobs(h2)]
    assert len(names) == len(set(names)) == 20 and {SU.parse_stage_name(n)[1] for n in names} == {1, 2, 3, 4, 5}
    # v2's worlds, sources and base crowd (door entrances on): the same edited worlds and the same people per seed
    assert set(worlds) <= set(v2["partitions"]["train"]) and h2["sources"] == {"hospital_1": v2["sources"]["hospital_1"]}
    assert SP.crowd(h2) == SP.crowd(v2) and SP.crowd(h2)["entrances"]["rate"] > 0 and SP.seeds_of(h2, "train") == SP.seeds_of(v2, "train", "hospital_1")
    edit = "hospital_1__move_fountain__6e1d6873"
    assert h2["control_worlds"] == {edit: v2["control_worlds"][edit]} and set(worlds) == {"hospital_1", edit, *v2["control_worlds"][edit]}
    # the robot's end A stays clear of the main entrance's visitor source strip (0.8 to 1.8 m inside the door at y = 0)
    assert SP.robot_task_of(h2)["start"][1] >= 3.0
    assert SP.robot_task_of(h2) is not None and [c["name"] for c in SP.contest_of(h2) or []] == ["dwb_blind", "dwb_social", "drlvo"]
    assert SP.duration_of(h2) == 300.0


def test_an_empty_suite_is_refused_before_any_world_is_generated(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path, doc = split
    (tmp_path / "orca.yaml").write_text("local_planner: orca\n")
    path.write_text(yaml.safe_dump({**doc, "crowds": {"orca": {"settings": "orca.yaml", "partitions": ["held_out_edits"]}}}))

    def no_generate(*_: object, **__: object) -> None:
        raise AssertionError("generated the worlds of an empty suite")

    monkeypatch.setattr(SU, "regenerate_worlds", no_generate)
    assert main(["suite", str(path), "--worlds", str(worlds), "--out", str(tmp_path / "empty.yaml"), "--crowd", "orca", "--partition", "train"]) == 1
    assert "the suite would be empty" in capsys.readouterr().err and not (tmp_path / "empty.yaml").exists()


def test_the_printed_benchmark_call_finds_the_suite_where_it_was_written(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path, _ = split
    imported = tmp_path / "imported"
    monkeypatch.setenv("ARENA_ASSETS_DIR_IMPORTED", str(imported))
    # the default root: `--suite <stem>` finds it as it is
    _suite(path, worlds, imported / "suites" / "flowedit_pilot.yaml")
    out = capsys.readouterr()
    assert out.out.splitlines()[-1].startswith("arena evaluation benchmark --suite flowedit_pilot") and "note: `--suite" not in out.err
    # another suites/ directory: the call names that root
    other = tmp_path / "node" / "assets"
    _suite(path, worlds, other / "suites" / "flowedit_pilot.yaml")
    assert capsys.readouterr().out.splitlines()[-1].startswith(f"ARENA_ASSETS_DIR_IMPORTED={other} arena evaluation benchmark --suite flowedit_pilot")
    assert SU.imported_for(other / "suites" / "x" / "suite.yaml") == other.resolve() and SU.imported_for(tmp_path / "x" / "suite.yaml") is None
    assert SU.imported_for(other / "suites" / "x.yaml") == other.resolve() and SU.imported_for(tmp_path / "x.yaml") is None
    # no suites/ directory: no `--suite` name reaches it, and the call says so
    _suite(path, worlds, tmp_path / "loose.yaml")
    out = capsys.readouterr()
    assert "note: `--suite loose` resolves under" in out.err and f"not {tmp_path}" in out.err


def test_a_stage_the_runtime_check_would_fail_refuses_the_suite(split: tuple[Path, dict[str, Any]], worlds: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from arena_simulation_setup.metrics.use_points import Finding

    path, _ = split
    real = SU.check_stage
    checked: list[str] = []

    def check(root: Path, scenario: str, seed: int) -> list[Finding]:
        checked.append(f"{root.name}__s{seed}")
        found = real(root, scenario, seed)
        if root.name == "hospital_1" and seed == 2:
            found.append(Finding("flow_1", "start", "lies inside the box of reception_desk", "0", 2.0, 1.0, 0.8, 0.5))
        return found

    monkeypatch.setattr(SU, "check_stage", check)
    out = tmp_path / "s.yaml"
    assert main(["suite", str(path), "--worlds", str(worlds), "--no-generate", "--out", str(out)]) == 1
    err = capsys.readouterr().err
    # every stage is checked, the real check finds nothing in hospital_1, and the one failing stage is named
    assert len(checked) == len(SP.jobs(yaml.safe_load(path.read_text())))
    assert "1 of" in err and "hospital_1__s2: flow_1: start at (2.00, 1.00)" in err and not out.exists()
