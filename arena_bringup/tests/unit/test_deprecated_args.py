from __future__ import annotations

import pytest

_SKIP_REASON = "arena_bringup.substitutions needs launch (source ROS)"


def _substitutions_available() -> bool:
    try:
        from arena_bringup import substitutions  # noqa: F401
    except ImportError:
        return False
    return True


_skip = pytest.mark.skipif(not _substitutions_available(), reason=_SKIP_REASON)


def _resolve(configs: dict[str, str]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    from arena_bringup.substitutions import resolve_deprecated_args

    warned: list[tuple[str, str]] = []
    resolve_deprecated_args(configs, lambda old, new: warned.append((old, new)))
    return configs, warned


@_skip
@pytest.mark.parametrize("old", ["task.scenario", "scenario_file"])
def test_scenario_aliases_land_on_scenario_file(old: str) -> None:
    configs, warned = _resolve({old: "corridor"})

    assert configs == {"task.scenario.file": "corridor"}
    assert warned == [(old, "task.scenario.file")]


@_skip
def test_scenario_alias_leaves_sibling_scenario_keys_alone() -> None:
    configs, warned = _resolve({"task.scenario": "corridor", "task.scenario.linger_after_completion": "true"})

    assert configs == {"task.scenario.linger_after_completion": "true", "task.scenario.file": "corridor"}
    assert warned == [("task.scenario", "task.scenario.file")]


@_skip
def test_explicit_scenario_file_wins_over_alias() -> None:
    configs, _ = _resolve({"task.scenario": "old", "task.scenario.file": "new"})

    assert configs == {"task.scenario.file": "new"}


@_skip
def test_isaac_viewport_resolution_lands_on_shared_viewport_resolution() -> None:
    configs, warned = _resolve({"sim.isaac.viewport.resolution": "1280x720", "sim.isaac.viewport.preset": "boring"})

    assert configs == {"sim.isaac.viewport.preset": "boring", "sim.viewport.resolution": "1280x720"}
    assert warned == [("sim.isaac.viewport.resolution", "sim.viewport.resolution")]


@_skip
def test_cohan_alias_normalizes_to_hateb() -> None:
    from arena_bringup.substitutions import normalize_nav2_planner_aliases

    configs = {"global_planner": "cflow", "local_planner": "cohan", "robot.mobile.local_planner": "cohan"}
    normalize_nav2_planner_aliases(configs)
    assert configs == {"global_planner": "cflow", "local_planner": "hateb", "robot.mobile.local_planner": "hateb"}


@_skip
@pytest.mark.parametrize("drl_planner", ["crowdnav", "cd-sarl", "drlvo", "dsrnn", "attngraph", "cadrl", "rosnav_rl"])
def test_cflow_bare_name_upgrades_for_drl_planners(drl_planner: str) -> None:
    from arena_bringup.substitutions import normalize_nav2_planner_aliases

    drl_cfg = {"global_planner": "cflow", "robot.planner": drl_planner}
    normalize_nav2_planner_aliases(drl_cfg)
    assert drl_cfg["global_planner"] == "cflow/directional"

    iso_cfg = {"robot.mobile.global_planner": "cflow_isotropic", "local_planner": drl_planner}
    normalize_nav2_planner_aliases(iso_cfg)
    assert iso_cfg["robot.mobile.global_planner"] == "cflow/isotropic"

    nav2_cfg = {"global_planner": "cflow", "local_planner": "mppi"}
    normalize_nav2_planner_aliases(nav2_cfg)
    assert nav2_cfg["global_planner"] == "cflow"


@_skip
def test_resolve_nav2_config_fallback_finds_cflow_and_cohan() -> None:
    import os

    from arena_bringup.substitutions import resolve_nav2_config_fallback

    cflow_path = resolve_nav2_config_fallback("/nonexistent/share/arena_robots/config/nav2/planners/cflow/planner_config.yaml")
    assert cflow_path is not None and os.path.isfile(cflow_path)

    iso_path = resolve_nav2_config_fallback("/nonexistent/share/arena_robots/config/nav2/planners/cflow_isotropic/planner_config.yaml")
    assert iso_path is not None and os.path.isfile(iso_path)

    cohan_path = resolve_nav2_config_fallback("/nonexistent/share/arena_robots/config/nav2/controllers/cohan/controller_config.yaml")
    assert cohan_path is not None and os.path.isfile(cohan_path)
    assert "hateb" in cohan_path
