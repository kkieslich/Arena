from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from arena_simulation_setup.generative.flowedit import prefill as D
from arena_simulation_setup.generative.flowedit import settings as S
from arena_simulation_setup.generative.flowedit import visit_fit as VF
from arena_simulation_setup.generative.flowedit.build import build
from arena_simulation_setup.generative.flowedit.cli import main
from arena_simulation_setup.generative.flowedit.edit import INERT, PROVENANCE_KEYS, apply, open_site
from arena_simulation_setup.generative.flowedit.read import plan_needs, read_graph
from arena_simulation_setup.kg import Scene, Value, load
from flowedit_hospital_tags import write_hospital_tags

pl = pytest.importorskip("polars")

WORLDS = Path(__file__).resolve().parents[2] / "worlds"
HOSPITAL = WORLDS / "hospital_1"
QUEUE = HOSPITAL / "scenarios" / "queue" / "scenario.yaml"
DISPENSER = "obj:reception_water_dispenser_1"


def _facts(scene: Scene, subject: str, verb: str) -> list[tuple[Value, dict[str, Value]]]:
    return [(f.object, dict(f.params)) for f in scene.facts if f.subject == subject and f.verb == verb]


def _write_episode(root: Path, stage: str, interactions: list[dict[str, Any]], events: list[dict[str, Any]]) -> Path:
    ep = root / "episodes" / stage
    topics = ep / "topics"
    topics.mkdir(parents=True, exist_ok=True)
    (ep / f"{stage}.yaml").write_text(yaml.safe_dump({"stage": stage}))
    pl.DataFrame(
        interactions,
        schema={"interaction_id": pl.Int64, "object_id": pl.String, "queue": pl.List(pl.Int64), "holding": pl.Boolean, "participants": pl.List(pl.Int64)},
    ).write_parquet(topics / "interactions.parquet")
    pl.DataFrame(
        events,
        schema={"time_ns": pl.Int64, "interaction_id": pl.Int64, "event_name": pl.String, "participants": pl.List(pl.Int64)},
    ).write_parquet(topics / "interaction_events.parquet")
    return ep


def test_same_timestamp_handover_counts_as_capacity_one_not_two() -> None:
    assert VF.max_concurrent_intervals([(1_000_000_000, 5_000_000_000), (5_000_000_000, 11_000_000_000)]) == 1
    assert VF.max_concurrent_intervals([(1_000_000_000, 5_000_000_001), (5_000_000_000, 11_000_000_000)]) == 2

    inter = [{"interaction_id": 1, "object_id": "fountain/fountain", "queue": [2], "holding": True, "participants": [1]}]
    events = [
        {"time_ns": 1_000_000_000, "interaction_id": 1, "event_name": "HOLD_ONSET", "participants": [1]},
        {"time_ns": 7_000_000_000, "interaction_id": 1, "event_name": "RELEASED", "participants": [1]},
        {"time_ns": 7_000_000_000, "interaction_id": 1, "event_name": "HOLD_ONSET", "participants": [2]},
        {"time_ns": 15_000_000_000, "interaction_id": 1, "event_name": "RELEASED", "participants": [2]},
    ]
    priors, details = VF.fit_world_records([("hospital_1__s1", inter, events)])
    assert priors["fountain"].capacity == 1
    assert priors["fountain"].dwell == 7.0
    assert priors["fountain"].by == VF.VISIT_FITTED
    assert details["fountain"].uses == 2
    assert details["fountain"].max_concurrent == 1
    assert details["fountain"].frames_queue_while_holding == 1


def test_overlapping_interrupted_and_censored_holds_across_separate_runs() -> None:
    inter = [{"interaction_id": 10, "object_id": "desk/reception_desk", "queue": [], "holding": True, "participants": [1, 2]}]
    ev_run1 = [
        {"time_ns": 2_000_000_000, "interaction_id": 10, "event_name": "HOLD_ONSET", "participants": [1]},
        {"time_ns": 4_000_000_000, "interaction_id": 10, "event_name": "HOLD_ONSET", "participants": [2]},
        {"time_ns": 6_000_000_000, "interaction_id": 10, "event_name": "INTERRUPTED", "participants": [2]},
        {"time_ns": 12_000_000_000, "interaction_id": 10, "event_name": "RELEASED", "participants": [1]},
        {"time_ns": 20_000_000_000, "interaction_id": 10, "event_name": "HOLD_ONSET", "participants": [3]},
    ]
    ev_run2 = [
        {"time_ns": 2_000_000_000, "interaction_id": 10, "event_name": "HOLD_ONSET", "participants": [1]},
        {"time_ns": 8_000_000_000, "interaction_id": 10, "event_name": "RELEASED", "participants": [1]},
    ]
    priors, details = VF.fit_world_records([("hospital_1__s1", inter, ev_run1), ("hospital_1__s2", inter, ev_run2)])
    assert priors["reception_desk"].capacity == 2
    assert priors["reception_desk"].dwell == 8.0
    assert details["reception_desk"].uses == 2
    assert details["reception_desk"].censored_holds == 1
    assert details["reception_desk"].runs == ("hospital_1__s1", "hospital_1__s2")


def test_conflicting_object_id_for_one_interaction_is_rejected() -> None:
    inter = [
        {"interaction_id": 1, "object_id": "fountain/a", "queue": [], "holding": False, "participants": []},
        {"interaction_id": 1, "object_id": "fountain/b", "queue": [], "holding": False, "participants": []},
    ]
    with pytest.raises(ValueError, match="names two objects"):
        VF.fit_world_records([("hospital_1__s1", inter, [])])


def test_zero_leakage_assertions_reject_edited_worlds_and_scored_seeds(tmp_path: Path) -> None:
    ep_ok = VF.EpisodeRef(world="hospital_1", seed=1, stage="hospital_1__s1", topics_dir=tmp_path)
    ep_edited = VF.EpisodeRef(world="hospital_1__move_fountain__12345678", seed=1, stage="hospital_1__move_fountain__12345678__s1", topics_dir=tmp_path)
    ep_scored = VF.EpisodeRef(world="hospital_1", seed=6, stage="hospital_1__s6", topics_dir=tmp_path)

    with pytest.raises(ValueError, match="edited world"):
        VF.check_base_episodes([ep_edited], base_seeds=[1], scored_seeds=[6])
    with pytest.raises(ValueError, match="scored test seed"):
        VF.check_base_episodes([ep_scored], base_worlds=["hospital_1"], scored_seeds=[6])
    with pytest.raises(ValueError, match="overlap scored_seeds"):
        VF.check_base_episodes([ep_ok], base_worlds=["hospital_1"], base_seeds=[1, 6], scored_seeds=[6])
    with pytest.raises(ValueError, match="duplicate base episode"):
        VF.check_base_episodes([ep_ok, ep_ok], base_worlds=["hospital_1"], base_seeds=[1])
    with pytest.raises(ValueError, match="do not match base_worlds x base_seeds"):
        VF.check_base_episodes([ep_ok], base_worlds=["hospital_1"], base_seeds=[1, 2], strict_grid=True)


def test_shrinkage_and_class_fallback_behavior() -> None:
    inter = [{"interaction_id": 1, "object_id": "fountain/fountain", "queue": [], "holding": True, "participants": [1]}]
    events = [
        {"time_ns": 1_000_000_000, "interaction_id": 1, "event_name": "HOLD_ONSET", "participants": [1]},
        {"time_ns": 11_000_000_000, "interaction_id": 1, "event_name": "RELEASED", "participants": [1]},
    ]
    cat = {"fountain": (5.0, 1, "fountain"), "reception_water_dispenser_1": (5.0, 1, "fountain")}
    priors, details = VF.fit_world_records([("hospital_1__s1", inter, events)], shrinkage_k=1.0, min_uses=1, category_priors=cat)
    assert priors["fountain"].dwell == 7.5
    assert priors["fountain"].by == VF.VISIT_FITTED
    assert details["fountain"].shrunk_from == 5.0
    assert priors["reception_water_dispenser_1"].dwell == 5.0
    assert priors["reception_water_dispenser_1"].by == "class"
    assert "fallback:fountain" in priors["reception_water_dispenser_1"].why


def test_parquet_discovery_round_trip_and_f1_format_compatibility(tmp_path: Path) -> None:
    inter = [{"interaction_id": 1, "object_id": "fountain/fountain", "queue": [2], "holding": True, "participants": [1]}]
    for seed, end_s in ((1, 7), (2, 9)):
        events = [
            {"time_ns": 1_000_000_000, "interaction_id": 1, "event_name": "HOLD_ONSET", "participants": [1]},
            {"time_ns": end_s * 1_000_000_000, "interaction_id": 1, "event_name": "RELEASED", "participants": [1]},
        ]
        _write_episode(tmp_path, f"hospital_1__s{seed}", inter, events)

    eps = VF.discover_base_episodes(tmp_path, base_worlds=["hospital_1"], base_seeds=[1, 2], scored_seeds=[6, 7], strict_grid=True)
    fit = VF.fit_episodes(eps, base_worlds=["hospital_1"], base_seeds=[1, 2], scored_seeds=[6, 7], strict_grid=True, split="v3")
    assert fit.table["hospital_1"]["fountain"].dwell == 7.0
    assert fit.table["hospital_1"]["fountain"].capacity == 1

    yaml_out = tmp_path / "visit_fit.yaml"
    VF.save_visit_fit(fit, yaml_out)
    loaded = VF.load_visit_fit(yaml_out)
    assert loaded.table["hospital_1"]["fountain"] == fit.table["hospital_1"]["fountain"]

    f1_json = tmp_path / "fit_v3.json"
    f1_json.write_text(
        json.dumps(
            {
                "format": "f1-fit/1",
                "split": "v3",
                "base_seeds": [1, 2, 3, 4, 5],
                "runs": ["hospital_1__s1"],
                "table": {"hospital_1": {"fountain": {"dwell": 6.043, "capacity": 1}}},
                "detail": {"hospital_1": {"fountain": {"uses": 138, "dwell_mean": 6.0425, "dwell_median": 5.8275, "dwell_sd": 2.9413, "max_concurrent": 1}}},
            }
        )
    )
    f1_loaded = VF.load_visit_fit(f1_json)
    assert f1_loaded.table["hospital_1"]["fountain"].dwell == 6.043
    assert f1_loaded.table["hospital_1"]["fountain"].by == VF.VISIT_FITTED
    assert f1_loaded.table["hospital_1"]["fountain"].why == "visits:n=138"


def test_provenance_priority_edit_preservation_copy_inheritance_and_scenario_stripping(local_root: Path) -> None:
    assert D.PROVENANCE_ORDER == ("visit_fitted", "authored", "class", "llm")

    fit = VF.VisitFit(table={"hospital_1": {"fountain": VF.ObjectVisitPrior(dwell=6.043, capacity=1, by=VF.VISIT_FITTED, why="visits:n=138")}})
    proposals = {"Hospital/Ventilator": {"class": "inert", "by": "llm", "model": "m", "prompt_sha": "abc", "why": "machine"}}
    scene = build(HOSPITAL, QUEUE)
    D.prefill(scene, [D.Stage.CLASS, D.Stage.LLM], lambda _: [], proposals=proposals, name_only=True, visit_fit=fit, world="hospital_1")

    assert D.source(scene, "obj:fountain") == VF.VISIT_FITTED
    assert D.source(scene, "obj:reception_desk") == D.AUTHORED
    assert D.source(scene, DISPENSER) == VF.VISIT_FITTED
    ventilator = next(obj for obj in D.objects(scene) if D.model_of(scene, obj) == "Hospital/Ventilator")
    assert D.source(scene, ventilator) == "llm"

    fountain_serves = _facts(scene, "obj:fountain", "serves")
    assert fountain_serves == [("service:fountain", {"capacity": 1, "by": "visit_fitted", "why": "visits:n=138"})]
    fountain_dwell = _facts(scene, "obj:fountain", "dwells")
    assert fountain_dwell[0][0] == 6.043
    assert fountain_dwell[0][1]["by"] == "visit_fitted"

    # Compiled scenario objects & need plans carry no provenance keys in formation params
    graph = read_graph(scene)
    for thing in graph.objects.values():
        assert not set((thing.formation or {}).get("params", {})) & set(PROVENANCE_KEYS)
    plan = plan_needs(graph, S.load(), "0", [])["thirst"]
    assert plan.dwell["mean"] == 6.043
    assert sorted(plan.objects) == ["fountain", "reception_water_dispenser_1"]

    # Function edit explicitly setting capacity preserves edited capacity while updating unedited dwell
    site = open_site(HOSPITAL, "queue")
    fn_edited = apply(site, "function", "obj:fountain", {"capacity": 3})
    VF.apply_visit_fit(fn_edited.graph, fit, world=fn_edited.name, edits=fn_edited.edits)
    assert _facts(fn_edited.graph, "obj:fountain", "serves")[0][1]["capacity"] == 3
    assert _facts(fn_edited.graph, "obj:fountain", "dwells")[0][0] == 6.043

    # Inserted demand-bearing copy inherits base object's fitted prior; inert insert control stays inert
    ins_demand = apply(
        site,
        "insert",
        "obj:fountain_copy",
        {"model": "Hospital/SM_WaterDispenser_01a", "x": 1.0, "y": 1.0, "type": "fountain", "satisfies": {"thirst": 100.0}},
    )
    VF.apply_visit_fit(ins_demand.graph, fit, world=ins_demand.name, edits=ins_demand.edits)
    assert _facts(ins_demand.graph, "obj:fountain_copy", "dwells")[0][0] == 6.043
    assert D.source(ins_demand.graph, "obj:fountain_copy") == VF.VISIT_FITTED

    ins_inert = apply(site, "insert", "obj:fountain_inert", {"model": "Hospital/SM_WaterDispenser_01a", "x": 1.0, "y": 1.0})
    VF.apply_visit_fit(ins_inert.graph, fit, world=ins_inert.name, edits=ins_inert.edits)
    assert _facts(ins_inert.graph, "obj:fountain_inert", INERT)


def test_cli_demand_fit_runs_and_build_visit_fit(tmp_path: Path, capsys: pytest.CaptureFixture[str], local_root: Path) -> None:
    write_hospital_tags(local_root)
    inter = [{"interaction_id": 1, "object_id": "fountain/fountain", "queue": [], "holding": True, "participants": [1]}]
    events = [
        {"time_ns": 2_000_000_000, "interaction_id": 1, "event_name": "HOLD_ONSET", "participants": [1]},
        {"time_ns": 8_500_000_000, "interaction_id": 1, "event_name": "RELEASED", "participants": [1]},
    ]
    _write_episode(tmp_path, "hospital_1__s1", inter, events)
    fit_file = tmp_path / "fit.yaml"
    props = tmp_path / "proposals.yaml"
    props.write_text(yaml.safe_dump({"format": D.PROPOSALS_FORMAT, "models": {}}))

    rc = main(
        [
            "demand",
            "hospital_1",
            "queue",
            "--worlds",
            str(WORLDS),
            "--proposals",
            str(props),
            "--fit-runs",
            str(tmp_path),
            "--base-seeds",
            "1",
            "--scored-seeds",
            "6,7",
            "--out",
            str(fit_file),
        ]
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert f"wrote {fit_file}" in out
    assert "visit_fitted" in out
    assert fit_file.is_file()

    assert main(["build", "hospital_1", "queue", "--worlds", str(WORLDS), "--visit-fit", str(fit_file)]) == 0
    built = load(yaml.safe_load(capsys.readouterr().out))
    assert D.source(built, "obj:fountain") == VF.VISIT_FITTED
    assert _facts(built, "obj:fountain", "dwells")[0][0] == 6.5
