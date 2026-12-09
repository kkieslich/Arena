from __future__ import annotations

import asyncio
import functools
import math
import os
import time
import typing

import ament_index_python
import arena_bringup.extensions.NodeLogLevelExtension as NodeLogLevelExtension
import arena_robots_msgs.msg
import attrs
import geometry_msgs.msg
import launch
import launch.launch_description_sources
import launch_ros
import rclpy
import rclpy.logging
import rclpy.node
import rclpy.publisher
import rclpy.qos
import rclpy.time
import rclpy.timer
import shapely
import std_msgs.msg
import tf2_ros
from arena_rclpy_mixins.Async import LaunchHandle
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.shared import FrameNamespace, Namespace
from arena_robots.caps import BodySpec, MobileSpec, typed_fields
from arena_robots.champ import served_champ_files
from arena_robots.Robot import RobotView
from arena_simulation_setup.shared.conditions import render_until
from arena_simulation_setup.utils.face import front_angle
from shapely.ops import polylabel

from arena_runtime._node import NodeInterface
from arena_runtime.env import faults
from arena_runtime.env.environment_manager import EnvironmentManager, authored_statics
from arena_runtime.env.robot_manager.controller_manager_client import ControllerManagerClient
from arena_runtime.env.robot_manager.controller_transitions import next_transition
from arena_runtime.env.robot_manager.task_runner import PhaseState, TaskRunner, Transition, standoff_pose
from arena_runtime.env.robot_manager.tick_in_flight import TickInFlight
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import Orientation, Pose, Position, PositionRadius, Robot, footprint_radius
from arena_runtime.sim._interface import SimUnavailable

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from arena_robots.caps import RobotCaps
    from arena_simulation_setup.shared.conditions import EpisodeCondition
    from arena_simulation_setup.shared.entities import Obstacle
    from arena_simulation_setup.shared.judge import Sample, Zones

    from arena_runtime.env.adapters import Adapter, ResetContext
    from arena_runtime.env.constants.rng import EpisodeRng
    from arena_runtime.env.request import ElevatorRidePhase, GoToPhase, TaskKind, TaskPhase, TaskRequest


_NAV2_QUIET_NODES = (
    'behavior_server',
    'bt_navigator',
    'controller_server',
    'lifecycle_manager_navigation',
    'nav2_container',
    'planner_server',
    'smoother_server',
    'velocity_smoother',
    'waypoint_follower',
)
_NAV2_QUIET_RULES = '+[' + ', '.join(f'**/{n}:error' for n in _NAV2_QUIET_NODES) + ']'

_MOVEIT_QUIET_RULES = '+[**/moveit/**:error]'

_COLLISION_MONITOR_RULES = '+[**/collision_monitor:info]'

_CONTROLLER_POLL = 0.2
_CM_CALL_TIMEOUT = 10.0
_CM_REFUSAL_GRACE_S = 20.0
_CM_SWITCH_TIMEOUT = 60.0
_CM_SWITCH_TIMED_OUT = "timed out"
#: nav2's 0.25 m xy_goal_tolerance plus a map cell
ZONE_GOAL_MARGIN_M = 0.3
_ZONE_TARGET_MARGINS = (ZONE_GOAL_MARGIN_M, 0.15, 0.0)

_TELEPORT_TOLERANCE = 0.3
_TELEPORT_SETTLE_TIMEOUT = 2.0
_TELEPORT_POLL = 0.02
_TELEPORT_ATTEMPTS = 3
_TELEPORT_TICK_CAP = 5
_TELEPORT_TICK_WAIT = 0.5

_LATCHED = rclpy.qos.QoSProfile(depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)


def reject_cap_field_overlay(cap: str, keys: Iterable[str], fields: Collection[str]) -> None:
    """Raises on a `robot.<cap>.<key>` launch key whose first segment is a field of the cap file, which only a per-instance override can change."""
    for key in keys:
        field = key.partition('.')[0]
        if field in fields:
            raise ValueError(f"robot.{cap}.{key} names the cap field {field!r}, which `robot.{cap}.<key>` cannot set (it only passes adapter arguments). Override it per robot instance with robot:=<model>[{cap}.{key}=<value>] or `{cap}.{key}: <value>` in the setup file, `{cap}.{key}=*<factor>` scales it.")


def cap_file_fields(cap: str, cap_raw: dict[str, typing.Any], adapter_kinds: Collection[str]) -> frozenset[str]:
    """Top-level fields of the mobile cap file (its non-adapter keys plus the typed fields), empty for instance caps keyed by instance."""
    if cap != 'mobile':
        return frozenset()
    return frozenset({key for key in cap_raw if key not in adapter_kinds} | typed_fields(MobileSpec))


def log_level_actions(spec: str) -> list[NodeLogLevelExtension.SetGlobalLogLevelAction]:
    """Rule set for a robot launch: ``spec`` with nav2 and moveit quieted wherever it names no node."""
    return [
        NodeLogLevelExtension.SetGlobalLogLevelAction(spec),
        NodeLogLevelExtension.SetGlobalLogLevelAction(_NAV2_QUIET_RULES, fallback=True),
        NodeLogLevelExtension.SetGlobalLogLevelAction(_MOVEIT_QUIET_RULES, fallback=True),
        NodeLogLevelExtension.SetGlobalLogLevelAction(_COLLISION_MONITOR_RULES, fallback=True),
    ]


def _front_yaw(obstacle: Obstacle) -> float:
    """Yaw of an object's annotated front (`face`), behind its yaw without one, the side HumanSim queues people at."""
    front = front_angle((obstacle.model.resolve_sync().annotation or {}).get('face'))
    return obstacle.pose.orientation.to_yaw() + (math.pi if front is None else front)


class RobotManager(TickInFlight, NodeInterface):
    """Manages the goal and start position of a robot for all task modes."""

    _namespace: Namespace
    _environment_manager: EnvironmentManager
    _start_pos: Pose
    _goal_pos: Pose
    _robot_radius: float
    _climbs: frozenset[str]
    _robot: Robot
    _move_base_pub: rclpy.publisher.Publisher
    _goal_pub: rclpy.publisher.Publisher
    _rate_setup: rclpy.timer.Rate
    _config: RobotView
    _adapters: dict[TaskKind, Adapter]
    _adapter_instances: list[Adapter]
    _cap_adapters: dict[str, str]
    _runner: TaskRunner
    _unsupported_kinds_logged: set[TaskKind]
    _abort_episode: Callable[[str], None] | None
    _on_collision: Callable[[], None] | None
    _phase_failure: tuple[int, str] | None
    _adapterless_holds: set[int]
    _launch_handle: LaunchHandle | None
    _soc: float | None
    _soc_since: float | None
    _capacity_wh: float

    @property
    def robot(self) -> Robot:
        return self._robot

    @property
    def robot_view(self) -> RobotView:
        return self._config

    @property
    def body(self) -> BodySpec:
        """This instance's effective body facts."""
        return self._caps.body

    @property
    def caps(self) -> RobotCaps:
        """This instance's effective caps: parts, frames and cap overrides."""
        return self._caps

    @property
    def tf_buffer(self) -> tf2_ros.Buffer:
        return self.node.tf_buffer

    @property
    def start_pos(self) -> Pose:
        return self._start_pos

    @property
    def goal_pos(self) -> Pose:
        return self._goal_pos

    @property
    def controls_orientation(self) -> bool:
        from arena_runtime.env.adapters.mobile import MobileAdapter

        return self._adapter.controls_orientation if isinstance(self._adapter, MobileAdapter) else True

    @property
    def synchronizes_phase_judge(self) -> bool:
        adapter = getattr(self, "_adapter", None)
        return bool(adapter is not None and getattr(adapter, "synchronizes_phase_judge", False))

    def set_synced_pose(self, pose: Pose | None, sim_ns: int = 0) -> None:
        self._synced_pose = None if pose is None else (pose, int(sim_ns))

    @property
    def pose_stamped(self) -> tuple[Pose, rclpy.time.Time] | None:
        """Current map-frame pose with its TF stamp (None during reset/respawn windows)."""
        synced: tuple[Pose, int] | None = getattr(self, "_synced_pose", None)
        base = self.base_frame
        try:
            t = self.node.tf_buffer.lookup_transform('map', base, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            if synced is not None:
                return synced[0], rclpy.time.Time(nanoseconds=synced[1])
            return None
        tf_stamp = rclpy.time.Time.from_msg(t.header.stamp)
        if synced is not None and synced[1] >= tf_stamp.nanoseconds:
            return synced[0], rclpy.time.Time(nanoseconds=synced[1])
        tr = t.transform.translation
        pose = Pose(
            Position(tr.x, tr.y),
            Orientation.from_msg(t.transform.rotation),
        )
        return pose, tf_stamp

    @property
    def pose(self) -> Pose | None:
        """Current robot pose in the map frame (None during reset/respawn windows)."""
        stamped = self.pose_stamped
        return None if stamped is None else stamped[0]

    @property
    def goal(self) -> Pose | None:
        """Map-frame pose of the active GoToPhase, None without one or for a judge-only goto."""
        from arena_runtime.env.request import GoToPhase

        state = self._runner.active_state
        if state is None or not isinstance(state.phase, GoToPhase) or state.phase.pose is None or not state.phase.dispatch:
            return None
        return self._environment_manager.realize(state.phase.pose)

    @property
    def runner(self) -> TaskRunner:
        return self._runner

    @property
    def waiting(self) -> bool:
        """The active phase has arrived and is holding for its park time or `until` atom."""
        return self._runner.waiting

    def __init__(
        self,
        *args: object,
        namespace: Namespace,
        environment_manager: EnvironmentManager,
        robot: Robot,
        **kwargs: object,
    ):
        super().__init__(*args, **kwargs)
        self._rate_setup = self.node.create_rate(0.1)

        self._config = robot.model.resolve_sync()
        self._caps = robot.caps_of(self._config)

        self._namespace = namespace
        self._environment_manager = environment_manager

        self._start_pos = Pose()
        self._goal_pos = Pose()
        self._robot_radius = footprint_radius(self._caps, robot.model.name)
        self._climbs = self._caps.mobile.climbs if 'mobile' in self._caps.available else frozenset()
        for warning in self._caps.warnings(self.node.conf.Arena.SIM.value.value):
            self._logger.warning(f"robot {robot.name!r}: {warning}")

        self._robot = robot
        self._robot.sim_path = self._environment_manager.realize(robot.name)
        self._robot.extra.setdefault('namespace', self.namespace)

        self._publish_goal_task: asyncio.Task | None = None
        self._watchers: list[Callable[[RobotManager], None]] = []
        self._launch_handle = None

        # Deferred to break the import cycle between this module and the adapters.
        from arena_runtime.env.adapters import ADAPTERS
        from arena_runtime.env.request import TaskKind

        caps_available = self._caps.available
        caps_to_kind: dict[str, str] = {}
        for cap in caps_available:
            if cap == 'mobile' and not self._caps.mobile.drive:
                continue
            override = self._robot.adapters.get(cap)
            if override is not None:
                caps_to_kind[cap] = override
                continue
            param_name = f"robot.{cap}_adapter"
            default_kind = self.node.rosparam[str].get_unsafe(param_name, None)
            if default_kind is None:
                self._logger.warning(f"robot {self._robot.name!r} advertises cap {cap!r} but no default adapter is configured (param {param_name!r}); cap will be unbound.")
                continue
            caps_to_kind[cap] = default_kind

        self._adapters = {}
        self._adapter_instances = []
        self._cap_adapters = {}

        for cap, kind in caps_to_kind.items():
            if cap not in ADAPTERS:
                raise AssertionError(f"robot {self._robot.name!r}: no adapter registry for cap {cap!r} (registered caps: {sorted(ADAPTERS)})")
            adapter_cls = ADAPTERS[cap].get(kind)
            declared_cap = adapter_cls._meta().cap
            if declared_cap != cap:
                raise AssertionError(f"adapter {kind!r} declares cap {declared_cap!r} but was selected for cap {cap!r} on robot {self._robot.name!r}")

            adapter_kwargs = self._adapter_kwargs_for(cap, kind)
            try:
                adapter = adapter_cls(robot_manager=self, **adapter_kwargs)
            except TypeError as exc:
                raise AssertionError(f"adapter {kind!r} rejected kwargs {sorted(adapter_kwargs)} for robot {self._robot.name!r}: {exc}") from exc

            missing = adapter.requires - caps_available
            if missing:
                raise AssertionError(f"adapter {kind!r} for robot {self._robot.name!r} missing caps {sorted(missing)}; robot declares {sorted(caps_available)}")

            for tk in adapter.accepts:
                if tk in self._adapters:
                    raise AssertionError(f"robot {self._robot.name!r}: TaskKind {tk!r} claimed by both {self._adapters[tk].kind!r} and {kind!r}")
                self._adapters[tk] = adapter
            self._adapter_instances.append(adapter)
            self._cap_adapters[cap] = kind

        self._adapter = next(
            (a for a in self._adapter_instances if TaskKind.GOTO_POSE in a.accepts),
            self._adapter_instances[0] if self._adapter_instances else None,
        )

        self._runner = TaskRunner(self._robot.name)
        self._placed = False
        self._synced_pose: tuple[Pose, int] | None = None
        self._unsupported_kinds_logged = set()
        self._abort_episode = None
        self._on_collision = None
        self._phase_failure = None
        self._cabin_to_clear = ""
        self._charge_power_w = 0.0
        self._soc = None
        self._soc_since = None
        self._capacity_wh = 0.0
        self._adapterless_holds = set()

    def bind_abort(self, fn: Callable[[str], None]) -> None:
        self._abort_episode = fn

    def bind_collision(self, fn: Callable[[], None]) -> None:
        self._on_collision = fn

    def report_collision(self) -> None:
        if self._on_collision is not None:
            self._on_collision()

    def _adapter_kwargs_for(self, cap: str, kind: str) -> dict[str, typing.Any]:
        try:
            cap_raw = self._caps.cap_section(cap)
        except FileNotFoundError:
            cap_raw = {}  # allocation-derived cap, no static caps.yaml section
        from arena_runtime.env.adapters import ADAPTERS

        sub = cap_raw.get(kind, {})
        kwargs: dict[str, typing.Any] = dict(sub) if isinstance(sub, dict) else {}
        # CLI overrides land as `robot.<cap>.<key>` ROS params; they overlay the
        # cap-file YAML so the bound adapter sees flag-level user intent.
        overlay = {key: param.value for key, param in self.node.get_parameters_by_prefix(f"robot.{cap}").items()}
        reject_cap_field_overlay(cap, overlay, cap_file_fields(cap, cap_raw, ADAPTERS[cap].keys()))
        kwargs.update(overlay)
        if cap == 'mobile':
            kwargs.setdefault('train_mode', declare(self.node, NodeParams.ROBOT_TRAIN).value)
        return kwargs

    async def set_up_robot(self):
        self._robot.pose.position.z += self._config.model_params.z_offset + self._environment_manager.footing(self._robot.pose.position)
        self._robot = (await self._environment_manager.spawn_robot((self._robot,)))[0]
        await self._environment_manager.spawn_robot_lights(self.name, [attrs.evolve(light, name=f'{self.name}_{light.name}', frame=self.frame.tf(light.frame)) for light in self._config.model_params.lights])

        _gen_goal_topic = self.namespace("goal_pose")

        self._stop_pub = self.node.create_publisher(geometry_msgs.msg.Twist, str(self.namespace("cmd_vel")), 1)
        self._task_pose_pub = self.node.create_publisher(geometry_msgs.msg.PoseStamped, str(self.namespace("task_pose")), 10)
        self._set_up_battery()
        self._goal_pub = self.node.create_publisher(
            geometry_msgs.msg.PoseStamped,
            _gen_goal_topic,
            10,
        )

    def _set_up_battery(self) -> None:
        """The latched inputs of the robot's power publisher, and its energy output, which this subscription also wakes as it publishes only while subscribed."""
        self._charge_pub = self.node.create_publisher(std_msgs.msg.Float64, str(self.namespace("power_publisher", "charge_power")), _LATCHED)
        self._soc_pub = self.node.create_publisher(std_msgs.msg.Float64, str(self.namespace("power_publisher", "soc_percent")), _LATCHED)
        self._capacity_pub = self.node.create_publisher(std_msgs.msg.Float64, str(self.namespace("power_publisher", "battery_capacity_wh")), _LATCHED)
        self._energy_sub = self.node.create_subscription(arena_robots_msgs.msg.Energy, str(self.namespace("power_publisher", "energy")), self._on_energy, rclpy.qos.QoSProfile(depth=1))

    def _on_energy(self, msg: arena_robots_msgs.msg.Energy) -> None:
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._soc_since is not None and 0.0 < stamp <= self._soc_since:
            # computed before this reset's start charge, from the last episode's battery; an unstamped reading has no order and counts
            return
        self._soc = float(msg.battery_soc_percent)

    async def launch(self, node_names: set[str]):
        """Bring up the robot's navstack. Split from set_up_robot so callers can sequence the
        LaunchService run after spawn_world_obstacles (which it would otherwise starve)."""
        await self._launch_robot(node_names)

    @property
    def radius(self) -> float:
        return self._robot_radius

    @property
    def safe_distance(self) -> float:
        return self._robot_radius + self.node.conf.Robot.SPAWN_ROBOT_SAFE_DIST.value

    @property
    def model_name(self) -> str:
        return self._robot.model.name

    @property
    def name(self) -> str:
        return self._robot.name

    @property
    def frame(self) -> FrameNamespace:
        return self._robot.frame

    @property
    def base_frame(self) -> str:
        return self.frame(self.body.base_frame).raw()

    @property
    def environment_manager(self) -> EnvironmentManager:
        return self._environment_manager

    @property
    def accepts(self) -> frozenset[TaskKind]:
        """Task kinds this robot's bound adapters can dispatch."""
        return frozenset(self._adapters.keys())

    @property
    def cap_adapters(self) -> dict[str, str]:
        """Cap -> bound adapter kind, resolved at construction time."""
        return dict(self._cap_adapters)

    @property
    def namespace(self) -> Namespace:
        return self._namespace(self._robot.name)

    def _stop_current_task(self) -> None:
        self._runner.stop()
        self._phase_failure = None
        if self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None

    def stop_task(self) -> None:
        """Drop the unfinished phases and cancel every in-flight adapter goal, the stop half of reassigning the robot with `submit_task`."""
        self._stop_current_task()
        for adapter in self._adapter_instances:
            adapter.cancel_goals()
        self.node.on_task_submitted(self)

    def _outcome_for_phase(self, phase: TaskPhase) -> tuple[int | None, str | None]:
        """Return (status, reason) for the phase that just completed."""
        from arena_runtime.env.request import kind_of

        kind = kind_of(phase)
        adapter = self._adapters.get(kind)
        if adapter is None:
            from arena_robots_msgs.action import GotoPose, PlayGesture, ReachPose

            from arena_runtime.env.request import TaskKind

            _UNSUPPORTED_CAP: dict[TaskKind, int] = {
                TaskKind.GOTO_POSE: GotoPose.Result.STATUS_UNSUPPORTED_CAP,
                TaskKind.REACH_POSE: ReachPose.Result.STATUS_UNSUPPORTED_CAP,
                TaskKind.PLAY_GESTURE: PlayGesture.Result.STATUS_UNSUPPORTED_CAP,
            }
            status = _UNSUPPORTED_CAP.get(kind)
            reason = f"no adapter for {kind.name} on robot {self.name}"
            return status, reason
        status = adapter.client_for(kind).status
        reason = adapter.client_for(kind).reason
        return status, reason

    def fail_phase(self, reason: str) -> None:
        """Fail the active phase with `reason` on the next tick, for an adapter that finds its goal unreachable."""
        if self._runner.active is not None:
            self._phase_failure = (self._runner.active, reason)

    def begin_episode(self) -> None:
        self._runner.begin_episode()
        self._placed = False
        self._synced_pose = None
        self._phase_failure = None
        self._cabin_to_clear = ""
        self._adapterless_holds = set()

    @property
    def placed(self) -> bool:
        """Whether this episode's reset has landed the robot, before that its pose is the previous one."""
        return self._placed

    def publish_task_pose(self, pose: Pose) -> None:
        """Pose the judge sees this tick, in the env-local `<prefix>/map` frame, recorded so replay judges the same pose."""
        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = self._environment_manager.realize("map")
        msg.header.stamp = self.node.sim_time.to_msg()
        msg.pose = pose.to_msg()
        self._task_pose_pub.publish(msg)

    def publish_charge_power(self, power: float) -> None:
        """Send the power in W the robot charges with to its power publisher, on change."""
        if power != self._charge_power_w:
            self._charge_power_w = power
            self._charge_pub.publish(std_msgs.msg.Float64(data=power))

    def initial_soc(self, rng: EpisodeRng, low: float, high: float) -> float:
        """Battery charge in percent the robot starts an episode with, from the episode seed and its bare name, so no env index changes it."""
        if low > high:
            raise ValueError(f"task.episode.battery.soc.min ({low}) is above task.episode.battery.soc.max ({high})")
        return float(rng.stream("robots", "soc", self.name).uniform(low, high))

    def publish_soc(self, soc: float) -> None:
        """Set the battery charge in percent on the robot's power publisher, and `soc` to it until the power publisher reports a reading stamped after this sim time."""
        self._soc = soc
        self._soc_since = self.node.sim_time.to_seconds()
        self._soc_pub.publish(std_msgs.msg.Float64(data=soc))

    def publish_battery_capacity(self, capacity_wh: float) -> None:
        """Set the battery capacity in Wh on the robot's power publisher, 0 for its own power.yaml; it keeps the charge in percent."""
        self._capacity_wh = capacity_wh
        self._capacity_pub.publish(std_msgs.msg.Float64(data=capacity_wh))

    def reset_battery(self, rng: EpisodeRng, capacity_wh: float, soc_min: float, soc_max: float, start: float | None = None) -> None:
        """Send the episode's battery capacity, then the start charge: `start` in percent where given (the robot's charge in the episode's charge state), else drawn for this robot from `soc_min` to `soc_max`."""
        if start is not None and not 0.0 <= start <= 100.0:
            raise ValueError(f"a start charge is a percentage between 0 and 100, got {start!r}")
        soc = self.initial_soc(rng, soc_min, soc_max) if start is None else float(start)
        self.publish_battery_capacity(capacity_wh)
        self.publish_soc(soc)

    @property
    def soc(self) -> float | None:
        """Battery charge in percent, the power publisher's latest `battery_soc_percent` stamped after this reset's start charge, else that start charge, None before either."""
        return self._soc

    @functools.cached_property
    def power_profile(self) -> dict[str, float | int] | None:
        """The parameters the robot's power publisher runs on (static draw with its parts, odometry drive power, power.yaml capacity), None for a robot without one."""
        return self._config.power_profile(self._caps)

    @property
    def battery_capacity_wh(self) -> float | None:
        """Battery capacity in Wh this episode: the capacity sent at the reset, else the power profile's, None when neither is above 0."""
        if self._capacity_wh > 0.0:
            return self._capacity_wh
        profile = self.power_profile
        capacity = float(profile.get("battery_capacity_wh", 0.0)) if profile is not None else 0.0
        return capacity if capacity > 0.0 else None

    def set_episode_conditions(self, conditions: Sequence[EpisodeCondition]) -> None:
        self._runner.set_episode_conditions(conditions)

    def finish_episode(self) -> None:
        self._runner.finish_episode()

    def _dispatch_pose(self, phase: GoToPhase) -> Pose | None:
        """Pose a goto without one dispatches to: the robot's own for a hold, a standoff next to the pedestrian for a ped target, None while either is unknown or the reset has not landed the robot."""
        pose = self.pose if self._placed else None
        if pose is None:
            return None
        here = self._environment_manager.ezilear(pose)
        if phase.hold:
            return here
        ped = self.node._sample.peds.get(phase.target)
        return None if ped is None else standoff_pose((here.position.x, here.position.y), ped)

    async def _dispatch(self, state_index: int) -> None:
        """Dispatch one phase to its adapter, a hold or ped-target phase first taking its pose from the live state, a judge-only goto to none."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import ElevatorRidePhase, GoToPhase, kind_of

        state = self._runner.phases[state_index]
        phase = state.phase
        if isinstance(phase, GoToPhase) and not phase.dispatch:
            state.dispatched = True
            return
        if isinstance(phase, GoToPhase) and phase.hold and kind_of(phase) not in self._adapters:
            self._adapterless_holds.add(state_index)
        if isinstance(phase, GoToPhase) and phase.pose is None:
            pose = self._dispatch_pose(phase)
            if pose is None:
                return
            phase = attrs.evolve(phase, pose=pose)
            state.phase = phase
            state.monitor.phase = phase
            self.node.on_task_submitted(self)
        state.dispatched = True
        if isinstance(phase, ElevatorRidePhase):
            self._set_elevator_target(phase)
        kind = kind_of(phase)
        adapter = self._adapters.get(kind)
        if adapter is None:
            if state_index in self._adapterless_holds:
                return
            if kind not in self._unsupported_kinds_logged:
                self._unsupported_kinds_logged.add(kind)
                self._logger.warning(f"robot {self.name!r} has no adapter for phase kind {kind.name!r}; synthesizing UNSUPPORTED_CAP failure on next tick")
            return
        dispatched = attrs.evolve(phase, pose=self._environment_manager.realize(phase.pose)) if isinstance(phase, GoToPhase) and phase.pose is not None else phase
        if isinstance(phase, GoToPhase) and faults.goal_reply_delay_armed() and (held := await faults.hold_goal(self.name, self.node.sim_time.to_seconds())) > 0.0:
            self._logger.warning(f"robot {self.name!r}: fault injection held its goal for {held:g}s ({faults.GOAL_REPLY_DELAY_ENV})")
        await adapter.dispatch_phase(dispatched, self)
        if self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None
        self._note_goal_inputs(state)
        if isinstance(adapter, MobileAdapter):
            self._publish_goal_task = asyncio.create_task(adapter.publish_goal_loop())

    def _note_goal_inputs(self, state: PhaseState) -> None:
        """Record what the mobile adapter gave its planner for `state` and republish the episode record."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import kind_of

        adapter = self._adapters.get(kind_of(state.phase))
        if isinstance(adapter, MobileAdapter):
            self._runner.goal_inputs = adapter.goal_inputs
            state.instruction = adapter.instruction
            self.node.on_task_submitted(self)

    async def tick(self, sample: Sample, zones: Zones) -> Transition:
        """Judge the active phase on one tick, applying its outcome and dispatching the next phase."""
        from arena_runtime.env.request import ElevatorRidePhase, GoToPhase, kind_of

        state = self._runner.active_state
        if not self._placed:
            return Transition()
        await self._clear_on_cabin_open()
        if state is None:
            return self._runner.step(sample, zones, None, (None, None))
        if await self._reroute_on_connector_outage(sample):
            state = self._runner.active_state
            if state is None:
                return Transition()
        if not state.dispatched:
            await self._dispatch(state.index)
            state = self._runner.active_state
            if state is None or not state.dispatched:
                return Transition()
        kind = kind_of(state.phase)
        adapter = self._adapters.get(kind)
        failure, self._phase_failure = self._phase_failure, None
        if failure is not None and failure[0] == state.index:
            transition = self._runner.fail_active(failure[1])
        elif adapter is None and state.index in self._adapterless_holds:
            transition = self._runner.step(sample, zones, None, (None, None))
        elif adapter is None:
            transition = self._runner.fail_active(self._outcome_for_phase(state.phase)[1] or "")
        else:
            action_done = None if isinstance(state.phase, GoToPhase) else bool(adapter.client_for(kind).is_done())
            dispatched = self.active_dispatch_phase()
            if dispatched is not None:
                adapter.on_phase_tick(dispatched, self)
            ride = state.phase if isinstance(state.phase, ElevatorRidePhase) else None
            boarded = state.monitor.held
            unjudged = ride is not None or (isinstance(state.phase, GoToPhase) and not state.phase.dispatch)
            transition = self._runner.step(sample, zones, action_done, (None, None) if unjudged else self._outcome_for_phase(state.phase), adapter.signal)
            if ride is not None and transition.ended is state:
                self._set_elevator_target(ride, release=True)
                if state.outcome == "met":
                    self._cabin_to_clear = ride.exit_cabin
            elif ride is not None and state.monitor.held and not boarded:
                self._set_elevator_target(ride)
        return await self._settle(transition)

    async def _settle(self, transition: Transition) -> Transition:
        ended = transition.ended
        if ended is not None and ended.outcome == "failed":
            self._logger.info(f"robot {self.name!r} phase {ended.index} ({ended.phase.kind}) failed ({ended.reason})")
        elif ended is not None and ended.outcome == "dropped" and ended.loop is not None:
            until = ended.loop.phase.until_node
            self._logger.info(f"robot {self.name!r} left its loop at phase {ended.index} ({None if until is None else render_until(until)})")
        for scoped in transition.violated:
            self._logger.info(f"robot {self.name!r} condition {scoped.id} violated: {render_until(scoped.condition.p_node)}")
        if transition.stop:
            self._stop_current_task()
            await asyncio.gather(*(adapter.cancel_and_wait() for adapter in self._adapter_instances))
            if transition.abort is not None and self._abort_episode is not None:
                self._abort_episode(transition.abort)
            return transition
        if ended is not None:
            await self._cancel_ended(ended)
        state = self._runner.active_state
        if ended is not None:
            self._release_adapter(ended, state)
        if state is not None and not state.dispatched:
            await self._dispatch(state.index)
        return transition

    async def reset_navigation(self) -> None:
        """Run the adapters' `on_navigation_reset`: a task mode that teleports the robot within an episode calls it after
        `move`, so the navigation stack plans from the new pose without what it marked on its way."""
        results = await asyncio.gather(*(a.on_navigation_reset(self) for a in self._adapter_instances), return_exceptions=True)
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, BaseException):
                self._logger.error(f"adapter {adapter.kind!r} on_navigation_reset failed: {result!r}")

    async def _cancel_ended(self, ended: PhaseState) -> None:
        """Cancel the action of a phase that ended before its server finished, a goto that arrived keeps its planner goal."""
        from arena_runtime.env.request import TaskKind, kind_of

        kind = kind_of(ended.phase)
        adapter = self._adapters.get(kind)
        if adapter is not None and (kind is not TaskKind.GOTO_POSE or ended.outcome == "dropped"):
            await adapter.cancel_and_wait((kind,))

    def _release_adapter(self, ended: PhaseState, following: PhaseState | None) -> None:
        """Stop what the adapter of an ended phase still drives unless the following phase runs on it, so a met goto does not keep turning the robot."""
        from arena_runtime.env.adapters.mobile import MobileAdapter
        from arena_runtime.env.request import kind_of

        adapter = self._adapters.get(kind_of(ended.phase))
        if adapter is None or (following is not None and self._adapters.get(kind_of(following.phase)) is adapter):
            return
        adapter.cancel_goals()
        if isinstance(adapter, MobileAdapter) and self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None

    async def _clear_on_cabin_open(self) -> None:
        """Run the adapters' `on_cabin_open` once the cabin that delivered the robot reports its door open."""
        if not self._cabin_to_clear or self.node._semantic_value(self._cabin_to_clear, "cabin_door") != "open":
            return
        self._cabin_to_clear = ""
        results = await asyncio.gather(*(a.on_cabin_open(self) for a in self._adapter_instances), return_exceptions=True)
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, BaseException):
                self._logger.error(f"adapter {adapter.kind!r} on_cabin_open failed: {result!r}")

    def _set_elevator_target(self, phase: ElevatorRidePhase, *, release: bool = False) -> None:
        """Point a multi-destination boarding elevator at the ride's destination, `release` writes '' to hand it back."""
        if not phase.destination or not phase.target:
            return
        value = '' if release else phase.destination
        if self.node._set_semantic(phase.target, 'target', value):
            self._logger.debug(f"robot {self.name!r}: elevator {phase.target!r} target -> {value!r}")

    @property
    async def is_done(self) -> bool:
        """Whether every submitted phase has ended."""
        return self._runner.done

    def active_dispatch_phase(self) -> TaskPhase | None:
        """The active phase as its adapter received it, goto poses in the map frame, None for a judge-only goto."""
        from arena_runtime.env.request import GoToPhase

        state = self._runner.active_state
        if state is None or not state.dispatched:
            return None
        phase = state.phase
        if isinstance(phase, GoToPhase) and not phase.dispatch:
            return None
        if isinstance(phase, GoToPhase) and phase.pose is not None:
            return attrs.evolve(phase, pose=self._environment_manager.realize(phase.pose))
        return phase

    def resolve_target(self, phase: GoToPhase) -> GoToPhase:
        """Give a named zone, door, elevator or docked object target its dispatch pose unless it carries one, a ped target keeps following the ped. A zone's pose keeps the first of _ZONE_TARGET_MARGINS off its edge that leaves a free cell clear of the other robots. A docked object's pose lies within half the dock's inner radius of its deepest point, facing the object, or its front where the dock covers the object's origin."""
        if phase.target is None or phase.pose is not None:
            return phase
        world = authored_statics(self.node._world_manager.world_compacted())
        corners = world.lookup_zone_polygon(phase.target)
        if corners is None:
            return phase
        outline = shapely.Polygon([(corner.x, corner.y) for corner in corners])
        docked = next((entity for entity in world.objects if entity.name == phase.target and entity.dock is not None), None)
        if docked is not None or any(zone.name == phase.target for zone in world.zones):
            if docked is not None:
                # away from the dock's edges, so a planner's goal tolerance cannot stop the robot outside it
                deepest = polylabel(outline)
                areas = [outline.intersection(deepest.buffer(outline.exterior.distance(deepest) / 2))]
                others: list[PositionRadius] = []
            else:
                areas = [inner for margin in _ZONE_TARGET_MARGINS if not (inner := (outline.buffer(-margin) if margin else outline)).is_empty]
                others = [PositionRadius(pose.position.x, pose.position.y, radius=manager.radius) for name, manager in self.node._robots_manager.managers.items() if name != self.name and (pose := manager.pose) is not None]
            position, error = None, None
            for area in areas:
                try:
                    position = self.node._world_manager.get_position_on_map(self.safe_distance, others, forbid=False, polygon=area)
                    break
                except RuntimeError as e:
                    error = e
            if position is None:
                raise ValueError(f"robot {self.name!r}: goto target {phase.target!r} has no free cell with {self.safe_distance:.2f} m clearance") from error
        else:
            position = world.point_resolver(self.node.conf.General.RNG.stream("robots", "target", self.name)).resolve(phase.target)
        if docked is None:
            return attrs.evolve(phase, pose=Pose(position=position, orientation=Orientation.identity()))
        origin = docked.pose.position
        if outline.covers(shapely.Point(origin.x, origin.y)):
            # the robot may stand on the origin itself, where no direction faces the object
            facing = _front_yaw(docked)
        else:
            facing = math.atan2(origin.y - position.y, origin.x - position.x)
        return attrs.evolve(phase, pose=Pose(position=position, orientation=Orientation.from_yaw(facing)))

    def _active_schedule_regimes(self) -> set[str]:
        world_manager = getattr(self.node, "_world_manager", None)
        semantic_value: typing.Any = getattr(self.node, "_semantic_value", None)
        regimes: set[str] = set()
        if world_manager is None or not callable(semantic_value):
            return regimes
        for sched in getattr(world_manager.world, "schedules", ()) or ():
            if str(semantic_value(sched.name, "active") or "").lower() == "true":
                for cfg in getattr(sched, "semantics", ()) or ():
                    regime = cfg.params.get("regime")
                    if regime:
                        regimes.add(str(regime))
        return regimes

    def _is_elevator_recalled_or_oos(self, elevator_name: str, *, active_regimes: set[str] | None = None) -> bool:
        world_manager = getattr(self.node, "_world_manager", None)
        if world_manager is None:
            return False
        semantic_value: typing.Any = getattr(self.node, "_semantic_value", None)
        simulator: typing.Any = getattr(self.node, "_simulator", None)
        semantics: typing.Any = getattr(simulator, "_semantics", None)
        regimes = active_regimes if active_regimes is not None else self._active_schedule_regimes()
        env_mgr: typing.Any = getattr(self, "_environment_manager", None)
        realizer: typing.Any = getattr(env_mgr, "_realizer", None)

        for level_id, level in world_manager.world.levels.items():
            for elevator in level.all_elevators:
                if elevator.name != elevator_name:
                    continue
                if not elevator.accept_outside_calls:
                    return True
                recall_regime = getattr(elevator, "recall_on", None)
                if recall_regime:
                    if semantics is not None and callable(getattr(semantics, "regime", None)) and bool(semantics.regime(recall_regime)):
                        return True
                    if recall_regime in regimes:
                        return True
                    if semantics is not None and callable(getattr(semantics, "elevator_recalled", None)) and realizer is not None and callable(getattr(realizer, "prefix", None)):
                        now_s = self.node.sim_time.to_seconds() if hasattr(self.node, "sim_time") else 0.0
                        if bool(semantics.elevator_recalled(str(realizer.prefix(elevator.name, str(level_id))), now_s)):
                            return True
                if callable(semantic_value) and str(semantic_value(elevator.name, "out_of_service") or "").lower() == "true":
                    return True
        return False

    def _unavailable_connectors(self) -> set[str]:
        """Authored names of elevators and escalators currently out of service for this robot (no outside calls, recalled regime, unauthorized locked gate, or stopped belt)."""
        from arena_runtime.env.world_manager import mechanism_map

        world_manager = getattr(self.node, "_world_manager", None)
        if world_manager is None:
            return set()
        unavailable: set[str] = set()
        sim_path = getattr(getattr(self, "_robot", None), "sim_path", "") or ""
        agents = (self.name, sim_path) if sim_path else (self.name,)
        semantic_value: typing.Any = getattr(self.node, "_semantic_value", None)
        simulator: typing.Any = getattr(self.node, "_simulator", None)
        semantics: typing.Any = getattr(simulator, "_semantics", None)
        env_mgr: typing.Any = getattr(self, "_environment_manager", None)
        realizer: typing.Any = getattr(env_mgr, "_realizer", None)
        active_schedule_regimes = self._active_schedule_regimes()

        for level_id, level in world_manager.world.levels.items():
            for elevator in level.all_elevators:
                if self._is_elevator_recalled_or_oos(elevator.name, active_regimes=active_schedule_regimes):
                    unavailable.add(elevator.name)
                    continue
                realized_name = str(realizer.prefix(elevator.name, str(level_id))) if realizer is not None and callable(getattr(realizer, "prefix", None)) else ""
                if mechanism_map.gate_locked_for_agents(
                    elevator,
                    realized_name,
                    agents,
                    semantics=semantics,
                    semantic_value=semantic_value if callable(semantic_value) else None,
                    active_regimes=active_schedule_regimes,
                ):
                    unavailable.add(elevator.name)
            for stair in level.stairs:
                if stair.kind == "escalator":
                    authored_running = stair.speed > 0.0
                    for cfg in getattr(stair, "semantics", ()):
                        if cfg.name == "running" and cfg.value is not None:
                            authored_running = bool(cfg.value)
                    live_running = semantic_value(stair.name, "running") if callable(semantic_value) else None
                    running = (live_running is True or str(live_running).lower() == "true") if live_running is not None else authored_running
                    if not running:
                        unavailable.add(stair.name)
        return unavailable

    @staticmethod
    def _connector_board_level(world_manager: object, connector_name: str) -> str:
        world = getattr(world_manager, "world", None)
        for level_id, level in (getattr(world, "levels", None) or {}).items():
            if any(e.name == connector_name for e in level.all_elevators):
                return str(level_id)
            if any(st.name == connector_name or st.to == connector_name for st in level.stairs):
                return str(level_id)
        return ""

    async def _reroute_on_connector_outage(self, sample: Sample) -> bool:
        """Abort an active elevator/escalator approach or pre-departure wait when the targeted connector goes out of service, replanning via an operational connector."""
        from arena_simulation_setup.shared.judge import PhaseMonitor

        from arena_runtime.env.request import ElevatorLegPhase, ElevatorRidePhase, GoToPhase, StairsLegPhase, StairsRidePhase, TaskKind
        from arena_runtime.env.robot_manager.elevator_routing import parse_via, route_phases

        state = self._runner.active_state
        if state is None:
            return False

        semantic_value: typing.Any = getattr(self.node, "_semantic_value", None)
        target_connector: str | None = None
        active_ride: ElevatorRidePhase | None = None
        if isinstance(state.phase, ElevatorLegPhase):
            nxt_idx = state.index + 1
            if nxt_idx < len(self._runner.phases) and self._runner.phases[nxt_idx].outcome == "pending":
                nxt_phase = self._runner.phases[nxt_idx].phase
                if isinstance(nxt_phase, ElevatorRidePhase):
                    target_connector = nxt_phase.target
        elif isinstance(state.phase, ElevatorRidePhase):
            target = state.phase.target
            if not target:
                return False
            in_transit = callable(semantic_value) and str(semantic_value(target, "in_transit") or "").lower() == "true"
            if in_transit:
                return False
            boarded = bool(state.monitor.held or state.monitor.arrived_at is not None)
            if boarded:
                if not self._is_elevator_recalled_or_oos(target):
                    return False
                departing = callable(semantic_value) and str(semantic_value(target, "departing") or "false").lower() == "true"
                raw_door = semantic_value(target, "cabin_door") if callable(semantic_value) else None
                if departing or str(raw_door or "").lower() not in ("open", "opening"):
                    return False
            target_connector = target
            active_ride = state.phase
        elif isinstance(state.phase, StairsLegPhase):
            nxt_idx = state.index + 1
            if nxt_idx < len(self._runner.phases) and self._runner.phases[nxt_idx].outcome == "pending":
                nxt_phase = self._runner.phases[nxt_idx].phase
                if isinstance(nxt_phase, StairsRidePhase):
                    target_connector = nxt_phase.target

        if not target_connector:
            return False
        unavailable = self._unavailable_connectors()
        if target_connector not in unavailable:
            return False

        loop_run = state.loop
        remaining_goals = [s.phase for s in self._runner.phases[state.index :] if s.outcome == "pending" and s.loop is loop_run and not isinstance(s.phase, (ElevatorLegPhase, ElevatorRidePhase, StairsLegPhase, StairsRidePhase))]
        if not remaining_goals:
            return False

        observed = self.pose
        if observed is not None:
            here_pos = self._environment_manager.ezilear(observed).position
        elif self.name in sample.robots:
            rx, ry = sample.robots[self.name][:2]
            here_pos = Position(float(rx), float(ry), 0.0)
        else:
            here_pos = self._start_pos.position

        world_manager = self.node._world_manager
        board_level = self._connector_board_level(world_manager, target_connector)
        current_level = world_manager.level_of_point(here_pos.x, here_pos.y) or board_level

        first_goal = next((g for g in remaining_goals if isinstance(g, GoToPhase) and g.pose is not None), None)
        first_goal_level = ""
        if first_goal is not None and first_goal.pose is not None:
            if first_goal.via:
                via_pos = world_manager.via_position(parse_via(first_goal.via[0])[0])
                if via_pos is not None:
                    first_goal_level = world_manager.level_of_point(via_pos.x, via_pos.y)
            if not first_goal_level:
                first_goal_level = world_manager.level_of_point(first_goal.pose.position.x, first_goal.pose.position.y)

        if current_level and first_goal_level and first_goal_level != current_level:
            if not world_manager.level_hops(current_level, first_goal_level, self._climbs, unavailable=unavailable):
                return False

        mobile = self._adapters.get(TaskKind.GOTO_POSE)
        walks = self._climbs if mobile is not None and mobile.routes_levels else frozenset()
        new_routed = route_phases(
            remaining_goals,
            here_pos,
            world_manager,
            robot_radius=self.radius,
            goal_tolerance=float(self.node.conf.Robot.GOAL_TOLERANCE_RADIUS.value),
            climbs=self._climbs - walks,
            walks=walks,
            unavailable=unavailable,
            start_level=current_level,
        )
        new_rides = [p for p in new_routed if isinstance(p, (ElevatorRidePhase, StairsRidePhase))]
        if any(r.target in unavailable for r in new_rides):
            return False
        first_new_ride = new_rides[0] if new_rides else None
        if current_level and first_goal_level and first_goal_level != current_level and not (mobile is not None and mobile.routes_levels) and first_new_ride is None:
            return False

        if active_ride is not None:
            self._set_elevator_target(active_ride, release=True)
        if self._publish_goal_task is not None:
            self._publish_goal_task.cancel()
            self._publish_goal_task = None
        if mobile is not None and state.dispatched:
            await mobile.cancel_and_wait((TaskKind.GOTO_POSE,))

        for pending_state in self._runner.phases[state.index :]:
            if pending_state.outcome == "pending" and pending_state.loop is loop_run:
                pending_state.outcome = "dropped"

        first_idx = len(self._runner.phases)
        replacement_phases = [self._with_defaults(p) for p in new_routed]
        new_states = [
            PhaseState(
                index=first_idx + offset,
                phase=phase,
                monitor=PhaseMonitor(phase, self._runner.robot),
                loop=loop_run,
                slot=offset,
                request=state.request,
                task=state.task,
            )
            for offset, phase in enumerate(replacement_phases)
        ]
        self._runner.phases.extend(new_states)
        self._runner.active = first_idx if new_states else None
        self._runner.changed = True
        self._phase_failure = None
        self.node.on_task_submitted(self)
        self._logger.info(f"robot {self.name!r}: connector {target_connector!r} out of service; rerouted via {first_new_ride.target if first_new_ride is not None else 'direct'}")
        return True

    async def submit_task(self, request: TaskRequest, start: Pose | None = None, pedestrians: Iterable[str] = ()) -> None:
        """Resolve a typed TaskRequest and append it to this episode's phases, dropping the unfinished ones of the previous request: with `stop_task` the way to reassign the robot. Phase poses are abstract until dispatch. `start` is the abstract pose the robot begins from, its current pose when omitted, `pedestrians` names the episode's declared pedestrians that are not spawned yet."""
        from arena_runtime.env.request import GoToPhase, LoopPhase, TaskKind, kind_of, leaf_phases
        from arena_runtime.env.robot_manager.elevator_routing import route_phases

        if not request.phases:
            raise ValueError(f"TaskRequest has no phases; nothing to dispatch (robot={self.name!r})")

        world_manager = self.node._world_manager
        if start is None:
            observed = self.pose
            start = self._environment_manager.ezilear(observed) if observed is not None else self._start_pos

        def resolve(phase: TaskPhase) -> TaskPhase:
            if isinstance(phase, LoopPhase):
                return attrs.evolve(phase, phases=[resolve(inner) for inner in phase.phases])
            return self.resolve_target(phase) if isinstance(phase, GoToPhase) else phase

        unavailable_connectors = self._unavailable_connectors()

        mobile = self._adapters.get(TaskKind.GOTO_POSE)
        walks = self._climbs if mobile is not None and mobile.routes_levels else frozenset()
        routed_phases = route_phases(
            [resolve(phase) for phase in request.phases],
            start.position,
            world_manager,
            robot_radius=self.radius,
            goal_tolerance=float(self.node.conf.Robot.GOAL_TOLERANCE_RADIUS.value),
            climbs=self._climbs - walks,
            walks=walks,
            unavailable=unavailable_connectors,
        )

        self.node._known_subjects.update(pedestrians)
        phases = [self._with_defaults(phase) for phase in routed_phases]
        for phase in leaf_phases(phases):
            if isinstance(phase, GoToPhase) and phase.signal:
                adapter = self._adapters.get(kind_of(phase))
                if adapter is None:
                    raise ValueError(f"robot {self.name!r}: goto phase expects signal {phase.signal!r}, but the robot has no {phase.kind} adapter to send it")
                signals = adapter.signals
                if phase.signal not in signals:
                    raise ValueError(f"robot {self.name!r}: goto phase expects signal {phase.signal!r}, its {phase.kind} adapter can send {sorted(signals)}")
            if isinstance(phase, GoToPhase) and phase.target is not None:
                known = set(authored_statics(world_manager.world_compacted()).zone_ref_names()) | set(self.node.ped_names()) | set(pedestrians)
                if phase.target not in known:
                    raise ValueError(f"robot {self.name!r}: goto target {phase.target!r} is neither a zone, door, elevator, docked object nor a pedestrian")
            if kind_of(phase) not in self._adapters and kind_of(phase) not in self._unsupported_kinds_logged and not (isinstance(phase, GoToPhase) and phase.hold):
                self._logger.warning(f"robot {self.name!r} has no adapter for phase kind {phase.kind!r}, the phase will fail as UNSUPPORTED_CAP")

        self._runner.submit(phases, request.conditions, request.task)
        self.node.on_task_submitted(self)
        # the first phase is dispatched by the robot's next tick (`tick`: an active phase not yet dispatched), which the
        # env's tick loop does not wait on beyond its budget: a goal reply that comes late holds this robot only

    def _with_defaults(self, phase: TaskPhase) -> TaskPhase:
        """Fill unset goto tolerances, hold time and signal from the launch parameters, zero angle for robots without heading control."""
        from arena_runtime.env.request import GoToPhase, LoopPhase

        if isinstance(phase, LoopPhase):
            return attrs.evolve(phase, phases=[self._with_defaults(inner) for inner in phase.phases])
        if not isinstance(phase, GoToPhase):
            return phase
        conf = self.node.conf.Robot
        if phase.tolerance_angle is not None:
            angle = float(phase.tolerance_angle)
        elif self.controls_orientation:
            angle = float(conf.GOAL_TOLERANCE_ANGLE.value)
        else:
            angle = 0.0
        return attrs.evolve(
            phase,
            tolerance_radius=float(conf.GOAL_TOLERANCE_RADIUS.value if phase.tolerance_radius is None else phase.tolerance_radius),
            tolerance_angle=angle,
            hold_time=float(conf.GOAL_HOLD_TIME.value if phase.hold_time is None else phase.hold_time),
            signal=(str(conf.GOAL_SIGNAL.value) or None) if phase.signal is None else (phase.signal or None),
        )

    async def reset(self, ctx: ResetContext) -> dict[str, BaseException | None]:
        """Place a robot no mobile adapter places, fan out adapter on_reset hooks concurrently, return per-kind outcomes."""
        if ctx.start_pose is not None and "mobile" not in self._cap_adapters:
            await self.move(ctx.start_pose)
        results = await asyncio.gather(
            *(a.on_reset(self, ctx) for a in self._adapter_instances),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, SimUnavailable):
                raise result
        outcomes: dict[str, BaseException | None] = {}
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, BaseException):
                self._logger.error(f"adapter {adapter.kind!r} on_reset failed: {result!r}")
                outcomes[adapter.kind] = result
            else:
                outcomes[adapter.kind] = None
        self._placed = True
        state = self._runner.active_state
        if state is not None and state.dispatched:
            self._note_goal_inputs(state)
        return outcomes

    def _pose_stamp(self) -> rclpy.time.Time | None:
        """TF stamp of the robot's latest observed map pose, or None if TF has none."""
        stamped = self.pose_stamped
        return None if stamped is None else stamped[1]

    def _pose_error(self, target: Pose) -> tuple[float, rclpy.time.Time] | None:
        """Planar distance from the robot's observed map pose to ``target``, with its TF stamp."""
        stamped = self.pose_stamped
        if stamped is None:
            return None
        observed, stamp = stamped
        return math.hypot(observed.position.x - target.position.x, observed.position.y - target.position.y), stamp

    async def _await_teleport_landed(self, target: Pose, since: rclpy.time.Time | None) -> tuple[bool, float | None]:
        """Poll TF for a sample stamped after ``since`` within tolerance of ``target``, as ``(landed, last_error)``."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _TELEPORT_SETTLE_TIMEOUT
        last_error: float | None = None
        while True:
            sample = self._pose_error(target)
            if sample is not None:
                error, stamp = sample
                if since is None or stamp > since:
                    last_error = error
                    if error <= _TELEPORT_TOLERANCE:
                        return True, error
            if loop.time() >= deadline:
                return False, last_error
            await asyncio.sleep(_TELEPORT_POLL)

    async def _await_pose_after(self, target: Pose, seen: rclpy.time.Time | None) -> float | None:
        """Planar error of the first TF sample stamped after ``seen``, None if none arrives within a tick wait."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _TELEPORT_TICK_WAIT
        while True:
            sample = self._pose_error(target)
            if sample is not None and (seen is None or sample[1] > seen):
                return sample[0]
            if loop.time() >= deadline:
                return None
            await asyncio.sleep(_TELEPORT_POLL)

    async def _send_teleport(self) -> None:
        results = await self._environment_manager.move_robot((self.robot,))
        if not results or not all(results):
            raise RuntimeError(f"simulator rejected teleport of robot {self.name!r} (move_robot -> {tuple(results)})")

    def _teleport_unverifiable(self, wait: str) -> None:
        base = self.base_frame
        detail = f"no map -> {base} transform" if self.pose_stamped is None else f"no map -> {base} sample newer than the teleport"
        self._logger.warning(f"teleport of robot {self.name!r} is unverifiable within {wait}: {detail}")

    def _teleport_never_landed(self, target: Pose, last_error: float | None) -> RuntimeError:
        observed = "unknown" if last_error is None else f"{last_error:.2f}m"
        return RuntimeError(f"teleport of robot {self.name!r} never landed: after {_TELEPORT_ATTEMPTS} attempts the robot is {observed} from target ({target.position.x:.2f}, {target.position.y:.2f}), tolerance {_TELEPORT_TOLERANCE}m")

    async def _teleport_stepped(self, target: Pose) -> bool:
        """Teleport on the held sim one physics step at a time, False when arena_runtime_node refuses or misses a step."""
        last_error: float | None = None
        for attempt in range(1, _TELEPORT_ATTEMPTS + 1):
            await self._send_teleport()
            for _ in range(_TELEPORT_TICK_CAP):
                seen = self._pose_stamp()
                if await self.node.step_tick() is None:
                    return False
                error = await self._await_pose_after(target, seen)
                if error is None:
                    continue
                last_error = error
                if error <= _TELEPORT_TOLERANCE:
                    return True
            if last_error is None:
                self._teleport_unverifiable(f"{_TELEPORT_TICK_CAP} steps")
                return True
            self._logger.warning(f"teleport of robot {self.name!r} did not land within {_TELEPORT_TICK_CAP} steps (attempt {attempt}/{_TELEPORT_ATTEMPTS}): observed {last_error:.2f}m from target ({target.position.x:.2f}, {target.position.y:.2f}), tolerance {_TELEPORT_TOLERANCE}m; retrying")
        raise self._teleport_never_landed(target, last_error)

    async def _teleport_windowed(self, target: Pose) -> None:
        """Teleport inside an unpause window, polling TF until the robot lands."""
        async with self.node.unpause_window():
            since = self._pose_stamp()
            last_error: float | None = None
            for attempt in range(1, _TELEPORT_ATTEMPTS + 1):
                await self._send_teleport()
                await self.node.await_sim_step(_TELEPORT_SETTLE_TIMEOUT)
                landed, last_error = await self._await_teleport_landed(target, since)
                if landed:
                    return
                if last_error is None:
                    self._teleport_unverifiable(f"{_TELEPORT_SETTLE_TIMEOUT}s")
                    return
                self._logger.warning(f"teleport of robot {self.name!r} did not land (attempt {attempt}/{_TELEPORT_ATTEMPTS}): observed {last_error:.2f}m from target ({target.position.x:.2f}, {target.position.y:.2f}), tolerance {_TELEPORT_TOLERANCE}m; retrying")
                since = self._pose_stamp()
            raise self._teleport_never_landed(target, last_error)

    async def _apply_pose(self, pose: Pose):
        pose.position.z += self._config.model_params.z_offset + self._environment_manager.footing(pose.position)
        self.robot.pose = pose

        # TF reports the realized map frame, pose is env-local
        target = self._environment_manager.realize(pose)
        await asyncio.gather(*(a.before_move(pose, self) for a in self._adapter_instances))
        self._stop_pub.publish(geometry_msgs.msg.Twist())
        if not await self._teleport_stepped(target):
            await self._teleport_windowed(target)

        await asyncio.gather(*(a.on_move(pose, self) for a in self._adapter_instances))

    async def move(self, pose: Pose) -> None:
        """Teleport the robot to ``pose``. Positioning only, no task dispatch."""
        self._synced_pose = None
        self._start_pos = pose
        await self._apply_pose(pose)
        self._notify()

    def watch(self, fn: Callable[[RobotManager], None]) -> None:
        """Calls fn after every teleport and every dispatched task."""
        self._watchers.append(fn)

    def _notify(self) -> None:
        for fn in self._watchers:
            fn(self)

    async def _launch_robot(self, node_paths: set[str]):
        """Launch the robot's navstack via the bound adapters."""
        await asyncio.gather(*(a.ensure_services() for a in self._adapter_instances))
        launch_description = launch.LaunchDescription()
        current_log_level = rclpy.logging.get_logger_effective_level(self.node.get_logger().name).name.lower()
        for action in log_level_actions(self.node.conf.General.LOG_LEVEL.value or current_log_level):
            launch_description.add_action(action)

        launch_arguments = {
            'robot': self.model_name,
            'arena_env_node': self.node.get_fully_qualified_name(),
            'namespace': self.namespace,
            'frame': self._robot.frame.tf(),
            'use_sim_time': 'True',
        }

        launch_description.add_action(
            launch.actions.IncludeLaunchDescription(
                launch.launch_description_sources.PythonLaunchDescriptionSource(os.path.join(ament_index_python.packages.get_package_share_directory('arena_simulation_setup'), 'launch/robot.launch.py')),
                launch_arguments=launch_arguments.items(),
            )
        )

        from arena_runtime.env.adapters import AdapterCtx

        adapter_ctx = AdapterCtx(
            namespace=self.namespace,
            robot_name=self.model_name,
            frame=self._robot.frame.tf(),
            arena_env_node=self.node.get_fully_qualified_name(),
            env_namespace=self.node.get_namespace(),
            use_sim_time=True,
            base_frame=self.body.base_frame,
            odom_frame=self._robot.odom_frame(self._config),
            sensors=self._config.effective_sensors(self._robot.resolved_request, frames=self._robot.frames),
            tf_buffer=None,
            node_handle=self.node,
        )
        adapter_actions: list[launch.Action] = [
            launch_ros.actions.PushRosNamespace(str(self.namespace)),
            *(a.launch_description(adapter_ctx) for a in self._adapter_instances),
        ]
        if self._adapter_instances:
            bringup_caps = [a.bringup.cap for a in self._adapter_instances]
            bringup_kinds = [a.bringup.kind for a in self._adapter_instances]
            adapter_actions.append(
                launch_ros.actions.Node(
                    package="arena_robots",
                    executable="task_server",
                    name="task_server",
                    parameters=[
                        {
                            "robot_name": self._robot.model.name,
                            "bringup_caps": bringup_caps,
                            "bringup_kinds": bringup_kinds,
                            "request_json": self._robot.instance_request.dumps(),
                            "frame": self._robot.frame.tf(),
                            "use_sim_time": adapter_ctx.use_sim_time,
                        }
                    ],
                )
            )
        bringup = self._config.bringup_launch
        if bringup is not None:
            bringup_arguments = {
                'base_frame': self._robot.frame.tf(self.body.base_frame),
                'use_sim_time': 'True',
                'urdf_path': str(self.caps.served_urdf().path),
                **{name: str(path) for name, path in served_champ_files(self.caps).items()},
            }
            adapter_actions.append(
                launch.actions.IncludeLaunchDescription(
                    launch.launch_description_sources.PythonLaunchDescriptionSource(str(bringup)),
                    launch_arguments=bringup_arguments.items(),
                )
            )

        if self._adapter_instances:
            try:
                adapter_actions.extend(self._adapter_instances[0].bringup.telemetry_actions())
            except (OSError, ValueError, RuntimeError) as e:
                self.node.get_logger().error(f"Failed to add telemetry actions for robot {self.model_name!r}: {e!r}")

        launch_description.add_action(launch.actions.GroupAction(adapter_actions))

        async with self.node.unpause_window():
            await self.node.await_sim_step()
            self._launch_handle = await self.node.do_launch_tracked(launch_description)
            ready_timeout = self.node.conf.Robot.READY_TIMEOUT.value
            await asyncio.gather(*(a.await_ready(self, node_paths, ready_timeout) for a in self._adapter_instances))
            await self.bring_up_controllers()
            for adapter in self._adapter_instances:
                await adapter.on_controllers_active(self)

    async def bring_up_controllers(self) -> None:
        """Drive this robot's controllers to active inside the caller's unpause window, raising only on a refusal that outlasts the manager's startup grace."""
        expected = self._environment_manager.robot_controllers(self._robot)
        if not expected:
            return
        cm = ControllerManagerClient(self.node, str(self.namespace("controller_manager")), call_timeout=_CM_CALL_TIMEOUT)
        started = time.monotonic()
        try:
            await cm.ensure()
            while True:
                states = await cm.states()
                if states is None:
                    await asyncio.sleep(_CONTROLLER_POLL)
                    continue
                step = next_transition(expected, states)
                if step is None:
                    return
                action, names = step
                match action:
                    case "fail":
                        raise RuntimeError(f"robot {self.name!r}: controllers finalized, cannot recover: {names}")
                    case "load":
                        ok = await cm.load(names[0])
                        detail = ""
                    case "configure":
                        ok = await cm.configure(names[0])
                        detail = ""
                    case "activate":
                        result = await cm.activate(names, switch_timeout_sec=_CM_SWITCH_TIMEOUT, timeout_sec=_CM_SWITCH_TIMEOUT + 1.0)
                        ok = None if result is None else result[0]
                        detail = "" if result is None else result[1]
                        if ok is False and _CM_SWITCH_TIMED_OUT in detail:
                            self._logger.warning(f"switch_controller {names} on {self.name!r}: {detail}, retrying")
                            ok = None
                    case _:
                        ok = None
                        detail = ""
                if ok is False and action in ("load", "configure") and time.monotonic() - started < _CM_REFUSAL_GRACE_S:
                    self._logger.warning(f"controller_manager refused {action} {names} on {self.name!r} while still starting, retrying")
                    ok = None
                if ok is False:
                    raise RuntimeError(f"robot {self.name!r}: controller_manager refused {action} {names}: {detail}")
                if ok is None:
                    self._logger.info(f"controller transition {action} {names} on {self.name!r} pending, re-reading")
                    await asyncio.sleep(_CONTROLLER_POLL)
        finally:
            cm.close()

    async def destroy(self):
        await self.cancel_tick()
        results = await asyncio.gather(
            *(a.teardown() for a in self._adapter_instances),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, SimUnavailable):
                raise result
        for adapter, result in zip(self._adapter_instances, results, strict=True):
            if isinstance(result, Exception):
                self._logger.warning(f"adapter {adapter.kind!r} teardown failed: {result!r}")
        if self._launch_handle is not None:
            await self._launch_handle.shutdown()
        self._launch_handle = None
        await self._environment_manager.remove_robot((self.robot,))
        await self._environment_manager.remove_robot_lights(self.name)
