"""Unit tests for the 3 live s2-rc2 verification fixes (§4.1 DrlAdapter cflow alias, §4.2 E03 mid-approach elevator outage reroute, §4.4 planar flatsim floor-relative obstacle Z-rebasing)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("rclpy")

from arena_simulation_setup.shared import Elevator, Obstacle, Schedule, SemanticCfg
from arena_simulation_setup.shared.judge import Sample
from arena_simulation_setup.tree.World import Level

from arena_runtime.env.realizer import Realizer
from arena_runtime.env.request import ElevatorLegPhase, ElevatorRidePhase, GoToPhase, TaskKind, TaskRequest
from arena_runtime.env.robot_manager.robot_manager import RobotManager
from arena_runtime.env.robot_manager.task_runner import TaskRunner
from arena_runtime.env.world_manager.world_manager import WorldManager
from arena_runtime.shared import Orientation, Pose, Position


class _Logger:
    def get_child(self, _name: str) -> _Logger:
        return self

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_kw: None


def test_drl_adapter_normalizes_bare_cflow_global_planner(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """§4.1: DrlAdapter and DrlBringup normalize bare 'cflow' -> 'cflow/directional' and 'cflow_isotropic' -> 'cflow/isotropic'."""
    from arena_planners import resolver as res_mod
    from arena_robots.bringup.mobile.drl import DrlBringup
    from arena_robots.Robot import RobotIdentifier
    from launch import LaunchContext, utilities
    from launch.actions import IncludeLaunchDescription

    from arena_runtime.env.adapters.mobile.drl import DrlAdapter

    fake_pkg_dir = tmp_path / "crowdnav"
    fake_pkg_dir.mkdir()
    (fake_pkg_dir / "planner.py").write_text("# stub\n")
    (fake_pkg_dir / "planner.yaml").write_text("rate_hz: 10.0\ndepends:\n  global_plan: true\n")
    fake_launch = tmp_path / "cflow.launch.py"
    fake_launch.write_text("from launch import LaunchDescription\ndef generate_launch_description(): return LaunchDescription()\n")

    monkeypatch.setattr(
        res_mod,
        "resolve",
        lambda name: res_mod.ResolvedPlanner(name=name, source="registry", adapter_kind="drl", selector_key="planner", selector_value=name, package_name="arena_planners_crowdnav"),
    )
    monkeypatch.setattr(res_mod, "planner_dir", lambda _name: fake_pkg_dir)
    monkeypatch.setattr(res_mod, "resolve_global_planner", lambda family: (fake_launch, {"family": family}))

    from arena_rclpy_mixins.shared import Namespace
    from arena_runtime.env.adapters.mobile import MobileAdapter

    def _stub_mobile_init(self: Any, robot_manager: Any, **kwargs: object) -> None:
        self.rm = robot_manager
        self._bringup_kwargs = kwargs
        self.bringup = self.bringup_cls(robot_manager.robot_view, str(robot_manager.namespace), request=robot_manager.robot.instance_request)

    monkeypatch.setattr(MobileAdapter, "__init__", _stub_mobile_init)

    jview = RobotIdentifier("jackal").resolve_sync()
    fake_rm = SimpleNamespace(
        robot_view=jview,
        robot=SimpleNamespace(instance_request={}),
        namespace=Namespace("/env_0/jackal"),
        caps=jview.effective_caps({}),
        node=type("_FakeNode", (), {"get_logger": lambda self: _Logger(), "__getattr__": lambda self, _n: lambda *_a, **_kw: SimpleNamespace()})(),
    )
    adapter_dir = DrlAdapter(fake_rm, planner="crowdnav", global_planner="cflow")  # type: ignore[arg-type]
    assert adapter_dir._global_planner == "cflow/directional"

    adapter_iso = DrlAdapter(fake_rm, planner="crowdnav", global_planner="cflow_isotropic")  # type: ignore[arg-type]
    assert adapter_iso._global_planner == "cflow/isotropic"

    bringup = DrlBringup(RobotIdentifier("jackal").resolve_sync(), "/env_0/jackal")
    actions = bringup._launch_actions(global_planner="cflow", env_namespace="/arena/env_0")
    inc = next(a for a in actions if isinstance(a, IncludeLaunchDescription))
    args = dict(inc.launch_arguments)
    ctx = LaunchContext()
    assert utilities.perform_substitutions(ctx, utilities.normalize_to_list_of_substitutions(args["kind"])) == "directional"


def test_dynamic_mid_approach_elevator_outage_reroutes_robot_e03() -> None:
    """§4.2 (E03, #226): While Jackal is mid-approach to elev_a, t=10.0s activates elev_a_service (regime elev_a_off);
    RobotManager aborts the elev_a approach leg, cancels the in-flight Nav2 goal, and dispatches elev_m -> elev_m1."""
    elev_a = Elevator(
        name="elev_a",
        position=Position(3.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_a1"],
        recall_on="elev_a_off",
    )
    elev_b = Elevator(
        name="elev_b",
        position=Position(7.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_b1"],
        accept_outside_calls=False,
    )
    elev_m = Elevator(
        name="elev_m",
        position=Position(11.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_m1"],
    )
    elev_a1 = Elevator(
        name="elev_a1",
        position=Position(3.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_a"],
        recall_on="elev_a_off",
    )
    elev_b1 = Elevator(
        name="elev_b1",
        position=Position(7.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_b"],
        accept_outside_calls=False,
    )
    elev_m1 = Elevator(
        name="elev_m1",
        position=Position(11.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_m"],
    )

    import numpy as np
    from arena_rclpy_mixins.Time import Time
    from arena_runtime.env.world_manager.utils import WorldLayers, WorldMap, WorldOccupancy
    from arena_simulation_setup.tree.World import World, Zone

    z0 = Zone(name="ground", polygon=[Position(0.0, 0.0, 0.0), Position(16.0, 0.0, 0.0), Position(16.0, 14.0, 0.0), Position(0.0, 14.0, 0.0)])
    z1 = Zone(name="upper", polygon=[Position(0.0, 0.0, 0.0), Position(16.0, 0.0, 0.0), Position(16.0, 14.0, 0.0), Position(0.0, 14.0, 0.0)])
    lvl0 = Level(id="0", zones=[z0], elevators=[elev_a, elev_b, elev_m])
    lvl1 = Level(id="1", zones=[z1], elevators=[elev_a1, elev_b1, elev_m1])
    sched = Schedule(name="elev_a_service", semantics=[SemanticCfg(name="schedule", role="preset", params={"regime": "elev_a_off"})])

    wm = WorldManager.__new__(WorldManager)
    wm._world = World(levels={"0": lvl0, "1": lvl1}, schedules=[sched])
    wm._map = WorldMap(
        occupancy=WorldLayers(walls=WorldOccupancy(np.full((1, 1), WorldOccupancy.EMPTY, dtype=np.uint8))),
        origin=Position(x=0.0, y=0.0),
        resolution=0.05,
        time=Time(),
        level_origins={"0": (0.0, 0.0), "1": (0.0, -30.0)},
    )
    wm._multi_map = None

    active_regimes: set[str] = set()
    sem_state: dict[tuple[str, str], str] = {("elev_a_service", "active"): "false"}
    dispatched_phases: list[GoToPhase] = []
    cancelled_kinds: list[tuple[Any, ...]] = []

    class _FakeMobileAdapter:
        routes_levels = False
        signals: frozenset[str] = frozenset()
        goal_inputs: tuple[str, ...] = ()
        instruction = None
        signal = None

        async def dispatch_phase(self, phase: Any, _rm: Any) -> None:
            dispatched_phases.append(phase)

        async def publish_goal_loop(self) -> None:
            return

        def on_phase_tick(self, _phase: Any, _rm: Any) -> None:
            pass

        def client_for(self, _kind: Any) -> Any:
            return SimpleNamespace(status=0, reason="", is_done=lambda: False)

        async def cancel_and_wait(self, kinds: tuple[Any, ...] = ()) -> None:
            cancelled_kinds.append(kinds)

    realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix="env_0"), level_origins={"0": (0.0, 0.0), "1": (0.0, -30.0)})
    env_mgr = SimpleNamespace(
        _realizer=realizer,
        realize=lambda target: realizer.realize(target),
        ezilear=lambda target: realizer.ezilear(target),
    )

    rm = RobotManager.__new__(RobotManager)
    rm._robot = SimpleNamespace(name="jackal", sim_path="env_0/jackal", model=SimpleNamespace(name="jackal"))  # type: ignore[assignment]
    rm._robot_radius = 0.27
    rm._climbs = frozenset()
    rm._adapters = {TaskKind.GOTO_POSE: _FakeMobileAdapter()}  # type: ignore[dict-item]
    rm._adapter_instances = list(rm._adapters.values())
    rm._adapter = rm._adapters[TaskKind.GOTO_POSE]
    rm._environment_manager = env_mgr  # type: ignore[assignment]
    rm._runner = TaskRunner("jackal")
    rm._placed = True
    rm._phase_failure = None
    rm._cabin_to_clear = ""
    rm._publish_goal_task = None
    rm._adapterless_holds = set()
    rm._unsupported_kinds_logged = set()
    rm._abort_episode = None
    rm._start_pos = Pose(Position(3.5, 3.0, 0.0), Orientation.identity())

    live_pose = Pose(Position(3.5, 3.0, 0.0), Orientation.identity())

    rm._NodeInterface__node = SimpleNamespace(  # type: ignore[attr-defined]
        _world_manager=wm,
        _known_subjects=set(),
        _semantic_value=lambda ent, fld: sem_state.get((ent, fld)),
        _semantic_family=lambda _e, _f: None,
        _set_semantic=lambda *_a: True,
        _simulator=SimpleNamespace(_semantics=SimpleNamespace(regime=lambda r: r in active_regimes, elevator_recalled=lambda *_a: False)),
        conf=SimpleNamespace(
            Robot=SimpleNamespace(
                GOAL_TOLERANCE_RADIUS=SimpleNamespace(value=0.5),
                GOAL_TOLERANCE_ANGLE=SimpleNamespace(value=0.5),
                GOAL_HOLD_TIME=SimpleNamespace(value=0.0),
                GOAL_SIGNAL=SimpleNamespace(value=""),
            )
        ),
        get_logger=lambda: _Logger(),
        on_task_submitted=lambda _rm: None,
        ped_names=lambda: [],
        sim_time=SimpleNamespace(to_seconds=lambda: 1.0),
    )

    # Temporarily bind RobotManager.pose on an instance-compatible subclass for clean TF-free pose injection
    class _TestableRM(RobotManager):
        @property
        def pose(self) -> Pose | None:
            return live_pose

    rm.__class__ = _TestableRM

    async def _run() -> None:
        nonlocal live_pose
        goal_l1 = GoToPhase(pose=Pose(Position(8.0, -27.0, 0.0), Orientation.identity()))
        await rm.submit_task(TaskRequest(phases=(goal_l1,)), start=live_pose)

        initial_rides = [s.phase for s in rm.runner.phases if isinstance(s.phase, ElevatorRidePhase)]
        assert len(initial_rides) == 1
        assert initial_rides[0].target == "elev_a"

        # Tick at t = 1.0 s: dispatches approach leg toward elev_a (x = 3.0)
        s1 = Sample(t=1.0, robots={"jackal": (3.5, 3.0, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f)))
        await rm.tick(s1, {})
        assert len(dispatched_phases) == 1
        assert isinstance(dispatched_phases[0], ElevatorLegPhase)
        assert dispatched_phases[0].pose is not None
        assert dispatched_phases[0].pose.position.x == pytest.approx(3.0)

        # At t = 10.0 s, Jackal is mid-approach at (3.2, 7.2) when timeline sets elev_a_service.active = true -> regime elev_a_off!
        live_pose = Pose(Position(3.2, 7.2, 0.0), Orientation.identity())
        sem_state[("elev_a_service", "active")] = "true"
        active_regimes.add("elev_a_off")

        s10 = Sample(t=10.0, robots={"jackal": (3.2, 7.2, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f)))
        await rm.tick(s10, {})

        # Verify active goal to elev_a was cancelled and new approach leg to elev_m (x = 11.0) was dispatched immediately!
        assert len(cancelled_kinds) == 1
        assert len(dispatched_phases) == 2
        assert isinstance(dispatched_phases[1], ElevatorLegPhase)
        assert dispatched_phases[1].pose is not None
        assert dispatched_phases[1].pose.position.x == pytest.approx(11.0)

        pending_rides = [s.phase for s in rm.runner.phases if s.outcome == "pending" and isinstance(s.phase, ElevatorRidePhase)]
        assert len(pending_rides) == 1
        assert pending_rides[0].target == "elev_m"
        assert pending_rides[0].pose is not None
        assert (pending_rides[0].pose.position.x, pending_rides[0].pose.position.y) == pytest.approx((11.0, 11.55))
        final_gotos = [s.phase for s in rm.runner.phases if s.outcome == "pending" and type(s.phase) is GoToPhase]
        assert len(final_gotos) == 1
        assert final_gotos[0].pose is not None
        assert (final_gotos[0].pose.position.x, final_gotos[0].pose.position.y) == pytest.approx((8.0, -27.0))

        # Request outcome stays None (in-progress, NOT marked aborted/dropped)!
        assert rm.runner.request_outcome(0) is None

    asyncio.run(_run())


def test_planar_flatsim_rebases_floor_relative_obstacle_z_without_clamping_ceiling_fixtures() -> None:
    """§4.4: On non-flat 3DGS worlds under planar flatsim, FlatsimSimulator._obstacle_outline shifts 3D-grounded [z_min, z_max] spans by -floor_z:
    - sunken-floor obstacle (pose.z = -2.32, floor_z = -2.34) -> span [+0.02, +0.77] hits z = 0.25 m laser plane,
    - sunken-corridor overhead ceiling fixture (pose.z = +0.10, floor_z = -2.34) -> span [+2.44, +2.84] clears z = 0.25 m,
    - upper-terrace 3D obstacle (pose.z = +1.64, floor_z = +1.62) -> span [+0.02, +0.77] hits z = 0.25 m,
    - floor-relative obstacle on z=0 ramp (pose.z = +0.10, floor_z = +0.50) -> preserved at [+0.10, +0.45] (not pushed underground),
    - flat world (floor_z = 0.0) & EnvironmentManager._on_footing -> unchanged."""
    import shapely
    from arena_simulation_setup.shared import Stairs
    from arena_simulation_setup.tree.World.model import Zone
    from arena_simulation_setup.tree.assets.Object import ObjectIdentifier

    pytest.importorskip("flatsim_msgs")
    from arena_runtime.sim.flatsim_simulator.flatsim_simulator import FlatsimSimulator

    sunken_zone = Zone(
        name="lower_concourse",
        polygon=[
            Position(0.0, 0.0, -2.34),
            Position(20.0, 0.0, -2.34),
            Position(20.0, 20.0, -2.34),
            Position(0.0, 20.0, -2.34),
        ],
    )
    upper_zone = Zone(
        name="study_terrace",
        polygon=[
            Position(30.0, 0.0, 1.62),
            Position(50.0, 0.0, 1.62),
            Position(50.0, 20.0, 1.62),
            Position(30.0, 20.0, 1.62),
        ],
    )
    ramp = Stairs(name="ramp", kind="ramp", position=Position(60.0, 5.0, 0.0), size=[20.0, 10.0], rise=1.0)
    lvl = Level(id="0", zones=[sunken_zone, upper_zone], stairs=[ramp])
    assert lvl.floor_z_at(10.0, 10.0) == pytest.approx(-2.34)
    assert lvl.floor_z_at(40.0, 10.0) == pytest.approx(1.62)
    assert lvl.floor_z_at(60.0, 5.0) == pytest.approx(0.50)
    assert lvl.floor_z_at(90.0, 10.0) == pytest.approx(0.0)

    realizer = Realizer(Realizer._Configuration(x=5.225, y=5.300, prefix="env_0"), level_origins={"0": (0.0, 0.0)})
    fsim = FlatsimSimulator.__new__(FlatsimSimulator)
    fsim._NodeInterface__node = SimpleNamespace(get_logger=lambda: _Logger())  # type: ignore[attr-defined]
    fsim._realizer = realizer
    fsim._planar_levels = {"0": lvl}

    sunken_bin = realizer.realize(Obstacle(name="trash_bin", model=ObjectIdentifier("trash_bin"), pose=Pose(Position(10.0, 10.0, -2.32))), "0")
    overhead_sign = realizer.realize(Obstacle(name="ceiling_sign", model=ObjectIdentifier("ceiling_sign"), pose=Pose(Position(10.0, 10.0, 0.10))), "0")
    terrace_table = realizer.realize(Obstacle(name="study_table", model=ObjectIdentifier("study_table"), pose=Pose(Position(40.0, 10.0, 1.64))), "0")
    ramp_crate = realizer.realize(Obstacle(name="ramp_crate", model=ObjectIdentifier("ramp_crate"), pose=Pose(Position(60.0, 5.0, 0.10))), "0")
    flat_chair = realizer.realize(Obstacle(name="flat_chair", model=ObjectIdentifier("flat_chair"), pose=Pose(Position(90.0, 10.0, 0.0))), "0")

    class _BoxObstacle:
        def __init__(self, inner: Obstacle, height: float = 0.75) -> None:
            self.name = inner.name
            self.pose = inner.pose
            self.level = inner.level
            self.placement_zone = inner.placement_zone
            self._height = height

        async def footprint(self) -> shapely.Polygon:
            cx, cy = self.pose.position.x, self.pose.position.y
            return shapely.box(cx - 0.3, cy - 0.3, cx + 0.3, cy + 0.3)

        async def span(self) -> tuple[float, float]:
            z0 = self.pose.position.z
            return (z0, z0 + self._height)

    async def _check_outlines() -> None:
        bin_outline = await fsim._obstacle_outline("bin", _BoxObstacle(sunken_bin))  # type: ignore[arg-type]
        sign_outline = await fsim._obstacle_outline("sign", _BoxObstacle(overhead_sign, height=0.40))  # type: ignore[arg-type]
        table_outline = await fsim._obstacle_outline("table", _BoxObstacle(terrace_table))  # type: ignore[arg-type]
        crate_outline = await fsim._obstacle_outline("crate", _BoxObstacle(ramp_crate, height=0.40))  # type: ignore[arg-type]
        flat_outline = await fsim._obstacle_outline("chair", _BoxObstacle(flat_chair))  # type: ignore[arg-type]
        assert bin_outline is not None and sign_outline is not None and table_outline is not None
        assert crate_outline is not None and flat_outline is not None

        assert (bin_outline.z_min, bin_outline.z_max) == pytest.approx((0.02, 0.77))
        assert bin_outline.z_min <= 0.25 <= bin_outline.z_max

        assert (sign_outline.z_min, sign_outline.z_max) == pytest.approx((2.44, 2.84))
        assert sign_outline.z_min > 0.25

        assert (table_outline.z_min, table_outline.z_max) == pytest.approx((0.02, 0.77))
        assert table_outline.z_min <= 0.25 <= table_outline.z_max

        assert (crate_outline.z_min, crate_outline.z_max) == pytest.approx((0.10, 0.50))
        assert crate_outline.z_min <= 0.25 <= crate_outline.z_max

        assert (flat_outline.z_min, flat_outline.z_max) == pytest.approx((0.0, 0.75))

    asyncio.run(_check_outlines())


def test_connector_outage_cabin_overhang_all_elevators_hold_and_boarded_safety() -> None:
    """[P0-F]: Hardens _reroute_on_connector_outage across:
    (1) doorway/cabin overhang (level_of_point == '') falling back to active connector board_level,
    (2) temporary all-elevators-unavailable holding (returning False without 2D cross-floor collapse)
        and default GateSemantics initial_locked=True + unlock_on schedule recovery,
    (3) already-boarded ElevatorRidePhase safety (ignores non-recall gate locks and closed/departing shafts;
        exits & reroutes only when recalled/OOS with cabin_door open and not departing)."""
    import numpy as np
    from arena_rclpy_mixins.Time import Time
    from arena_simulation_setup.shared import Door
    from arena_simulation_setup.tree.World import World, Zone

    from arena_runtime.env.world_manager import mechanism_map
    from arena_runtime.env.world_manager.utils import WorldLayers, WorldMap, WorldOccupancy
    from arena_runtime.sim._semantics import SemanticsManager

    # Verify GateSemantics single-source-of-truth default: omitted 'locked' defaults to initial_locked=True!
    door_default_gate = Door(
        name="door_m",
        start=Position(10.0, 9.0, 0.0),
        end=Position(12.0, 9.0, 0.0),
        semantics=[{"preset": "gate", "params": {"authorized": ["security"], "unlock_on": "fire_unlock"}}],
    )
    is_gate, auth, init_locked = mechanism_map.gate_config(door_default_gate)
    assert is_gate is True
    assert auth == {"security"}
    assert init_locked is True
    assert mechanism_map.gate_unlock_regime(door_default_gate) == "fire_unlock"

    fake_mech = SimpleNamespace(
        _semantics=None, _door_runtime={"env_0/door_m/0": SimpleNamespace(door=door_default_gate)}, _elevator_doors={"env_0/elev_m/0": "env_0/door_m/0"}, _episode_start=0.0, _agent_positions=lambda: {}, node=SimpleNamespace(get_logger=lambda: _Logger(), sim_time=SimpleNamespace(to_seconds=lambda: 0.0))
    )
    sem_mgr = SemanticsManager(fake_mech)  # type: ignore[arg-type]
    sem_mgr.set_sim("flatsim")
    fake_mech._semantics = sem_mgr  # type: ignore[assignment]
    sem_mgr.attach("gate", "env_0/door_m/0", door_default_gate.semantics)
    sched_a = Schedule(name="elev_a_service", semantics=[{"preset": "schedule", "params": {"regime": "elev_a_off"}}])
    sched_fire = Schedule(name="fire_sched", semantics=[{"preset": "schedule", "params": {"regime": "fire_unlock"}}])
    sem_mgr.attach("schedule", "fire_sched", sched_fire.semantics)
    assert sem_mgr.gate_locked_for("env_0/door_m/0", ("jackal", "env_0/jackal")) is True
    assert sem_mgr.gate_locked_for("env_0/door_m/0", ("security",)) is False

    elev_a = Elevator(
        name="elev_a",
        position=Position(3.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_a1"],
        recall_on="elev_a_off",
    )
    elev_b = Elevator(
        name="elev_b",
        position=Position(7.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_b1"],
        accept_outside_calls=False,
    )
    elev_m = Elevator(
        name="elev_m",
        position=Position(11.0, 11.0, 0.0),
        size=[2.0, 2.0, 2.4],
        door_side="-y",
        destinations=["elev_m1"],
        semantics=[{"preset": "gate", "params": {"authorized": ["security"], "unlock_on": "fire_unlock"}}],
    )
    elev_a1 = Elevator(name="elev_a1", position=Position(3.0, 11.0, 0.0), size=[2.0, 2.0, 2.4], door_side="-y", destinations=["elev_a"], recall_on="elev_a_off")
    elev_b1 = Elevator(name="elev_b1", position=Position(7.0, 11.0, 0.0), size=[2.0, 2.0, 2.4], door_side="-y", destinations=["elev_b"], accept_outside_calls=False)
    elev_m1 = Elevator(name="elev_m1", position=Position(11.0, 11.0, 0.0), size=[2.0, 2.0, 2.4], door_side="-y", destinations=["elev_m"])

    # Zone y ends at 11.0 so cabin interior at y=11.55 overhangs outside the floor polygon (level_of_point == '')!
    z0 = Zone(name="ground", polygon=[Position(0.0, 0.0, 0.0), Position(16.0, 0.0, 0.0), Position(16.0, 11.0, 0.0), Position(0.0, 11.0, 0.0)])
    z1 = Zone(name="upper", polygon=[Position(0.0, 0.0, 0.0), Position(16.0, 0.0, 0.0), Position(16.0, 11.0, 0.0), Position(0.0, 11.0, 0.0)])
    lvl0 = Level(id="0", zones=[z0], elevators=[elev_a, elev_b, elev_m], doors=[door_default_gate])
    lvl1 = Level(id="1", zones=[z1], elevators=[elev_a1, elev_b1, elev_m1])

    wm = WorldManager.__new__(WorldManager)
    wm._world = World(levels={"0": lvl0, "1": lvl1}, schedules=[sched_a, sched_fire])
    wm._map = WorldMap(
        occupancy=WorldLayers(walls=WorldOccupancy(np.full((1, 1), WorldOccupancy.EMPTY, dtype=np.uint8))),
        origin=Position(x=0.0, y=0.0),
        resolution=0.05,
        time=Time(),
        level_origins={"0": (0.0, 0.0), "1": (0.0, -30.0)},
    )
    wm._multi_map = None
    assert wm.level_of_point(3.0, 11.55) == ""

    sem_mgr.attach("gate", "env_0/elev_m/0", elev_m.semantics)
    sem_mgr.attach("schedule", "elev_a_service", sched_a.semantics)
    sem_state: dict[tuple[str, str], str] = {
        ("elev_a_service", "active"): "false",
        ("fire_sched", "active"): "false",
        ("elev_a", "cabin_door"): "open",
        ("elev_a", "departing"): "false",
        ("elev_a", "in_transit"): "false",
    }
    dispatched_phases: list[GoToPhase] = []
    cancelled_kinds: list[tuple[Any, ...]] = []

    class _FakeMobileAdapter:
        routes_levels = False
        signals: frozenset[str] = frozenset()
        goal_inputs: tuple[str, ...] = ()
        instruction = None
        signal = None

        async def dispatch_phase(self, phase: Any, _rm: Any) -> None:
            dispatched_phases.append(phase)

        async def publish_goal_loop(self) -> None:
            return

        def on_phase_tick(self, _phase: Any, _rm: Any) -> None:
            pass

        def client_for(self, _kind: Any) -> Any:
            return SimpleNamespace(status=0, reason="", is_done=lambda: False)

        async def cancel_and_wait(self, kinds: tuple[Any, ...] = ()) -> None:
            cancelled_kinds.append(kinds)

    realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix="env_0"), level_origins={"0": (0.0, 0.0), "1": (0.0, -30.0)})
    env_mgr = SimpleNamespace(
        _realizer=realizer,
        realize=lambda target: realizer.realize(target),
        ezilear=lambda target: realizer.ezilear(target),
    )

    def _build_rm() -> tuple[RobotManager, list[Pose]]:
        pose_box = [Pose(Position(3.5, 3.0, 0.0), Orientation.identity())]
        rm = RobotManager.__new__(RobotManager)
        rm._robot = SimpleNamespace(name="jackal", sim_path="env_0/jackal", model=SimpleNamespace(name="jackal"))  # type: ignore[assignment]
        rm._robot_radius = 0.27
        rm._climbs = frozenset()
        rm._adapters = {TaskKind.GOTO_POSE: _FakeMobileAdapter()}  # type: ignore[dict-item]
        rm._adapter_instances = list(rm._adapters.values())
        rm._adapter = rm._adapters[TaskKind.GOTO_POSE]
        rm._environment_manager = env_mgr  # type: ignore[assignment]
        rm._runner = TaskRunner("jackal")
        rm._placed = True
        rm._phase_failure = None
        rm._cabin_to_clear = ""
        rm._publish_goal_task = None
        rm._adapterless_holds = set()
        rm._unsupported_kinds_logged = set()
        rm._abort_episode = None
        rm._start_pos = pose_box[0]
        rm._NodeInterface__node = SimpleNamespace(  # type: ignore[attr-defined]
            _world_manager=wm,
            _known_subjects=set(),
            ped_names=lambda: (),
            on_task_submitted=lambda *_a: None,
            sim_time=SimpleNamespace(to_seconds=lambda: 0.0),
            _semantic_value=lambda ent, fld: sem_state.get((ent, fld)),
            _semantic_family=lambda _e, _f: None,
            _set_semantic=lambda *_a: True,
            _simulator=SimpleNamespace(_semantics=sem_mgr),
            conf=SimpleNamespace(
                Robot=SimpleNamespace(
                    GOAL_TOLERANCE_RADIUS=SimpleNamespace(value=0.5),
                    GOAL_TOLERANCE_ANGLE=SimpleNamespace(value=0.5),
                    GOAL_HOLD_TIME=SimpleNamespace(value=0.0),
                    GOAL_SIGNAL=SimpleNamespace(value=""),
                )
            ),
            get_logger=lambda: _Logger(),
        )

        class _TestableRM(RobotManager):
            @property
            def pose(self) -> Pose:
                return pose_box[0]

        rm.__class__ = _TestableRM
        return rm, pose_box

    async def _run() -> None:
        # --- Case 1 & Case 2: All elevators locked hold -> unlock recovery -> cabin-overhang reroute ---
        rm, pose_box = _build_rm()
        goal_l1 = GoToPhase(pose=Pose(Position(8.0, -27.0, 0.0), Orientation.identity()))
        # Initially fire_unlock is off -> door_m is locked by default, so submit_task picks elev_a!
        await rm.submit_task(TaskRequest(phases=(goal_l1,)), start=pose_box[0])
        assert [s.phase.target for s in rm.runner.phases if isinstance(s.phase, ElevatorRidePhase)] == ["elev_a"]

        await rm.tick(Sample(t=1.0, robots={"jackal": (3.5, 3.0, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f))), {})
        assert len(dispatched_phases) == 1

        # Robot steps onto doorway overhang at (3.0, 11.55) (level_of_point == '') while BOTH elev_a (recalled) AND elev_m (door_m locked) are unavailable!
        pose_box[0] = Pose(Position(3.0, 11.55, 0.0), Orientation.identity())
        sem_state[("elev_a_service", "active")] = "true"
        sem_mgr.set_value("elev_a_service", "active", "true")

        await rm.tick(Sample(t=5.0, robots={"jackal": (3.0, 11.55, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f))), {})
        # Case 2: Holds cleanly without cancelling into a 2D cross-floor GoToPhase!
        assert len(cancelled_kinds) == 0
        pending_rides = [s.phase for s in rm.runner.phases if s.outcome == "pending" and isinstance(s.phase, ElevatorRidePhase)]
        assert len(pending_rides) == 1 and pending_rides[0].target == "elev_a"

        # Now fire_sched activates fire_unlock -> door_m unlocks -> Case 1 (at cabin overhang y=11.55!) reroutes to elev_m!
        sem_state[("fire_sched", "active")] = "true"
        sem_mgr.set_value("fire_sched", "active", "true")
        await rm.tick(Sample(t=6.0, robots={"jackal": (3.0, 11.55, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f))), {})
        assert len(cancelled_kinds) == 1
        pending_rides_after = [s.phase for s in rm.runner.phases if s.outcome == "pending" and isinstance(s.phase, ElevatorRidePhase)]
        assert len(pending_rides_after) == 1 and pending_rides_after[0].target == "elev_m"
        assert rm.runner.request_outcome(0) is None

        # --- Case 3: Already-boarded inside ElevatorRidePhase ---
        dispatched_phases.clear()
        cancelled_kinds.clear()
        sem_state[("elev_a_service", "active")] = "false"
        sem_mgr.set_value("elev_a_service", "active", "false")
        rm2, pose_box2 = _build_rm()
        await rm2.submit_task(TaskRequest(phases=(goal_l1,)), start=pose_box2[0])

        # Advance runner past approach leg into active ElevatorRidePhase("elev_a") with monitor.held = True
        rm2.runner.phases[0].outcome = "met"
        rm2.runner.active = 1
        ride_state = rm2.runner.phases[1]
        assert isinstance(ride_state.phase, ElevatorRidePhase) and ride_state.phase.target == "elev_a"
        ride_state.dispatched = True
        ride_state.monitor.held = True
        pose_box2[0] = Pose(Position(3.0, 11.55, 0.0), Orientation.identity())

        # (3a) Recall occurs while cabin_door is 'closed' -> MUST NOT abort mid-shaft!
        sem_state[("elev_a_service", "active")] = "true"
        sem_mgr.set_value("elev_a_service", "active", "true")
        sem_state[("elev_a", "cabin_door")] = "closed"
        assert await rm2._reroute_on_connector_outage(Sample(t=8.0, robots={"jackal": (3.0, 11.55, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f)))) is False

        # (3b) Cabin door opens while departing == 'true' -> MUST NOT abort!
        sem_state[("elev_a", "cabin_door")] = "open"
        sem_state[("elev_a", "departing")] = "true"
        assert await rm2._reroute_on_connector_outage(Sample(t=8.0, robots={"jackal": (3.0, 11.55, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f)))) is False

        # (3c) Stalled at boarding floor with cabin_door == 'open' and departing == 'false' -> exits & reroutes to elev_m!
        sem_state[("elev_a", "departing")] = "false"
        assert await rm2._reroute_on_connector_outage(Sample(t=9.0, robots={"jackal": (3.0, 11.55, 0.0)}, peds={}, field=lambda e, f: sem_state.get((e, f)))) is True
        boarded_reroute_rides = [s.phase for s in rm2.runner.phases if s.outcome == "pending" and isinstance(s.phase, ElevatorRidePhase)]
        assert len(boarded_reroute_rides) == 1 and boarded_reroute_rides[0].target == "elev_m"

    asyncio.run(_run())


def test_world_manager_ros_publish_anchor_tf_replaces_stale_child_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """[P1-1]: Jazzy StaticTransformBroadcaster guards duplicate child_frame_id in _child_frame_ids / net_message.transforms;
    WorldManagerROS._publish_anchor_tf purges the previous entry so shelf reallocation updates /tf_static cleanly."""
    from builtin_interfaces.msg import Time as TimeMsg
    from tf2_msgs.msg import TFMessage
    from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

    from arena_runtime.env.world_manager import world_manager_ros as wm_ros_mod
    from arena_runtime.env.world_manager.world_manager_ros import WorldManagerROS

    monkeypatch.setattr(wm_ros_mod, "declare", lambda *_a, **_kw: SimpleNamespace(value="env_0"))
    published: list[TFMessage] = []

    class _FakePub:
        def publish(self, msg: TFMessage) -> None:
            published.append(msg)

    fake_ros_node = SimpleNamespace(
        create_publisher=lambda *_a, **_kw: _FakePub(),
    )
    broadcaster = StaticTransformBroadcaster(fake_ros_node)  # type: ignore[arg-type]

    wm = WorldManagerROS.__new__(WorldManagerROS)
    wm._NodeInterface__node = SimpleNamespace(  # type: ignore[attr-defined]
        _static_tf_broadcaster=broadcaster,
        sim_time=SimpleNamespace(to_msg=lambda: TimeMsg(sec=12, nanosec=0)),
    )

    wm._publish_anchor_tf(5.225, 5.300)
    assert len(published) == 1
    assert len(broadcaster.net_message.transforms) == 1
    assert broadcaster.net_message.transforms[0].child_frame_id == "env_0/map"
    assert broadcaster.net_message.transforms[0].transform.translation.x == pytest.approx(5.225)

    # Reallocate env_0 shelf origin -> must update in-place without duplicate or dropped transform!
    wm._publish_anchor_tf(52.0, 12.5)
    assert len(published) == 2
    assert len(broadcaster.net_message.transforms) == 1
    assert broadcaster.net_message.transforms[0].child_frame_id == "env_0/map"
    assert broadcaster.net_message.transforms[0].transform.translation.x == pytest.approx(52.0)
    assert broadcaster.net_message.transforms[0].transform.translation.y == pytest.approx(12.5)


def test_planar_flatsim_multilevel_walls_doors_boxes_and_robots_z_rebasing() -> None:
    """[P1-3]: Multi-level planar FlatsimSimulator rebases 3D-authored walls, door/elevator boxes (preserving
    per-box z_offset across vertical door opening!), and 3D-authored robots while preserving 2D zero-based authoring."""
    import numpy as np
    from arena_rclpy_mixins.Time import Time
    from arena_simulation_setup.shared import Wall
    from arena_simulation_setup.tree.World import World, Zone

    pytest.importorskip("flatsim_msgs")
    from arena_runtime.env.world_manager.utils import WorldLayers, WorldMap, WorldOccupancy
    from arena_runtime.sim.flatsim_simulator.flatsim_simulator import FlatsimSimulator

    sunken_zone = Zone(
        name="lower_concourse",
        polygon=[Position(0.0, 0.0, -2.34), Position(20.0, 0.0, -2.34), Position(20.0, 20.0, -2.34), Position(0.0, 20.0, -2.34)],
    )
    upper_zone = Zone(
        name="upper_deck",
        polygon=[Position(0.0, 0.0, 1.62), Position(20.0, 0.0, 1.62), Position(20.0, 20.0, 1.62), Position(0.0, 20.0, 1.62)],
    )
    lvl0 = Level(id="0", zones=[sunken_zone])
    lvl1 = Level(id="1", zones=[upper_zone])

    wm = WorldManager.__new__(WorldManager)
    wm._world = World(levels={"0": lvl0, "1": lvl1})
    wm._map = WorldMap(
        occupancy=WorldLayers(walls=WorldOccupancy(np.full((1, 1), WorldOccupancy.EMPTY, dtype=np.uint8))),
        origin=Position(x=0.0, y=0.0),
        resolution=0.05,
        time=Time(),
        level_origins={"0": (0.0, 0.0), "1": (0.0, -30.0)},
    )
    wm._multi_map = None

    realizer = Realizer(
        Realizer._Configuration(x=5.225, y=5.300, prefix="env_0"),
        level_origins={"0": (0.0, 0.0), "1": (0.0, -30.0)},
    )

    captured_outlines: list[Any] = []
    captured_boxes: list[Any] = []

    fsim = FlatsimSimulator.__new__(FlatsimSimulator)
    fsim._NodeInterface__node = SimpleNamespace(_world_manager=wm, get_logger=lambda: _Logger())  # type: ignore[attr-defined]
    fsim._realizer = realizer
    fsim._planar_levels = {"0": lvl0, "1": lvl1}
    fsim._prefix = "env_0_"
    fsim._wall_counter = iter(range(100))
    fsim._box_sizes = {}
    fsim._box_z_offsets = {}
    fsim._wall_names = []
    fsim._floor_names = []
    fsim._pedestrians = {}
    fsim._discs = SimpleNamespace(publish=lambda *_a: None)

    async def _fake_remove(_names: Any) -> None:
        return None

    fsim._remove = _fake_remove  # type: ignore[method-assign]

    async def _fake_send_outlines(outlines: Any) -> bool:
        captured_outlines.extend(outlines)
        return True

    async def _fake_spawn_boxes_call(req: Any) -> Any:
        captured_boxes.extend(req.boxes)
        return SimpleNamespace(success=True)

    fsim._send_outlines = _fake_send_outlines  # type: ignore[method-assign]
    fsim._spawn_boxes = SimpleNamespace(call_timeout=_fake_spawn_boxes_call)  # type: ignore[assignment]

    # Sim-frame coordinates: level 0 point (10, 10) -> (15.225, 15.300); level 1 point (10, 10) -> (15.225, -14.700)
    assert fsim._planar_floor_z_at_point(15.225, 15.300) == pytest.approx(-2.34)
    assert fsim._planar_floor_z_at_point(15.225, -14.700) == pytest.approx(1.62)

    # Robot Z rebasing: 3D-authored robots rebase to ~0.06, while 2D-authored z=0.064 on sunken floor stays 0.064!
    assert fsim._rebase_planar_robot_z(15.225, 15.300, -2.28) == pytest.approx(0.06)
    assert fsim._rebase_planar_robot_z(15.225, 15.300, 0.064) == pytest.approx(0.064)
    assert fsim._rebase_planar_robot_z(15.225, -14.700, 1.68) == pytest.approx(0.06)

    wall_3d_sunken = Wall(start=Position(13.225, 15.300, -2.34), end=Position(17.225, 15.300, -2.34), height=2.5)
    wall_2d_sunken = Wall(start=Position(13.225, 16.300, 0.0), end=Position(17.225, 16.300, 0.0), height=2.5)
    wall_3d_upper = Wall(start=Position(13.225, -14.700, 1.62), end=Position(17.225, -14.700, 1.62), height=2.5)

    async def _run() -> None:
        assert await fsim.spawn_walls([wall_3d_sunken, wall_2d_sunken, wall_3d_upper])
        assert len(captured_outlines) == 3
        for outline in captured_outlines:
            assert (outline.z_min, outline.z_max) == pytest.approx((0.0, 2.5))

        # 3D sunken vertical shutter door (height=2.34, closed z_center=-1.17 -> raw [-2.34, 0.0] -> rebased [0.0, 2.34])
        assert await fsim.spawn_box("door_3d", (1.0, 0.1, 2.34), Pose(Position(15.225, 15.300, -1.17), Orientation.identity()))
        assert (captured_boxes[-1].z_min, captured_boxes[-1].z_max) == pytest.approx((0.0, 2.34))
        # When shutter slides vertically open by +2.34 m (z_center=+1.17 -> raw [0.0, 2.34]), _box_z_offsets lifts it to [2.34, 4.68] (clearing 0.25 m laser!)
        opened_3d = fsim._box_pose("door_3d", Pose(Position(15.225, 15.300, 1.17), Orientation.identity()))
        assert opened_3d is not None
        assert (opened_3d.z_min, opened_3d.z_max) == pytest.approx((2.34, 4.68))

        # 2D sunken door (height=2.0, closed z_center=+1.0 -> raw [0.0, 2.0] -> preserved [0.0, 2.0])
        assert await fsim.spawn_box("door_2d", (1.0, 0.1, 2.0), Pose(Position(15.225, 15.300, 1.0), Orientation.identity()))
        assert (captured_boxes[-1].z_min, captured_boxes[-1].z_max) == pytest.approx((0.0, 2.0))
        opened_2d = fsim._box_pose("door_2d", Pose(Position(15.225, 15.300, 3.0), Orientation.identity()))
        assert opened_2d is not None
        assert (opened_2d.z_min, opened_2d.z_max) == pytest.approx((2.0, 4.0))

    asyncio.run(_run())
