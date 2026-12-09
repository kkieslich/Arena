"""
FlatsimHost is constructed once by arena_runtime_node and owns process-singleton resources for flatsim: the lifecycle (pause/unpause/step/cleanup) over the control clients of the server, which owns /clock.
FlatsimSimulator is per-env on arena_env_node and mirrors env-namespace state (robots, outlines, discs and boxes under the env prefix) into the one world of that server.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import traceback
import typing
from collections.abc import Iterable, Mapping, Sequence

import arena_robots.catalog
import arena_robots.Robot
import arena_robots.Sensor
import launch
import launch.event_handlers
import launch_ros.actions
import rclpy.qos
from arena_bringup.constants import SimSimulator
from arena_people_msgs.msg import Pedestrians
from arena_rclpy_mixins import ArenaMixinNode
from arena_rclpy_mixins.Async import ClientWrapper, LaunchHandle
from arena_rclpy_mixins.params import declare
from arena_rclpy_mixins.qos import reliable
from arena_rclpy_mixins.Time import Time
from arena_simulation_setup.tree.assets.Material import MaterialIdentifier
from arena_simulation_setup.tree.Wall import WallSegment
from flatsim_msgs.msg import Box, Disc, Discs, EntityPose, EntityPoses, Fan, Outline, Ring, SensorSpec
from flatsim_msgs.msg import Floor as FloorMsg
from flatsim_msgs.srv import AddFloors, AddOutlines, ControlWorld, DeleteEntities, DeletePrefix, DeleteRobot, Republish, SetRobotPose, SpawnBoxes, SpawnRobot
from rcl_interfaces.srv import GetParameters

from arena_runtime.humans import ped_radius
from arena_runtime.node_params import NodeParams
from arena_runtime.shared import DynamicObstacle, Floor, Obstacle, Pose, Robot, Wall
from arena_runtime.sim import BaseSim, SimKwargs, SimLifecycle, SimUnavailable
from arena_runtime.sim._control import effective_control_yaml, robot_controllers, state_publisher_node
from arena_runtime.sim._interface import robot_footprint_radius
from arena_runtime.sim._robot import render_robot
from arena_runtime.sim._urdf import mock_arm_hardware
from arena_runtime.sim.loop_rates import LoopConstraints, LoopRates

from .planar import drive_model

if typing.TYPE_CHECKING:
    import shapely
    from arena_robots.caps import RobotCaps
    from arena_simulation_setup.tree.World import Level
    from rclpy.impl.rcutils_logger import RcutilsLogger

SERVER = '/flatsim'
_DEFAULT_DT = 0.0333
SERVICE_QOS = rclpy.qos.QoSProfile(depth=100)

_EPS = 1e-6
_PED_HEIGHT = 1.8
_OBSTACLE_HEIGHT = 1.0
_FLOOR_REBASE_MARGIN = 0.10
_TOPIC_QUEUE = 100
_SERVER_TIMEOUT = 30.0
_SHUTDOWN_TIMEOUT = 2.0
_SENSOR_TYPES = (SensorSpec.LASERSCAN, SensorSpec.POINTCLOUD, SensorSpec.IMU, SensorSpec.CONTACT)

Extent = tuple[float, float]
Point = tuple[float, float]


def env_prefix(env_id: int) -> str:
    """Name prefix of everything env_id puts into the world."""
    return f'env_{env_id}/'


def body_ring(caps: RobotCaps, robot_name: str, logger: RcutilsLogger) -> Ring:
    """The collision outline of the body as the Box2D footprint, the mobile footprint when the robot has no collision geometry."""
    outline = caps.body.outline
    if outline is None:
        logger.warning(f'robot {robot_name!r} has no collision outline, flatsim uses its mobile footprint')
        outline = caps.mobile.footprint or []
    return Ring(x=[float(point[0]) for point in outline], y=[float(point[1]) for point in outline])


class FlatsimHost(SimLifecycle):
    """Pauses and steps the flatsim server, which owns /clock, and removes what a departed env left in its world."""

    CLOCK_TIMEOUT = 5.0

    def __init__(self, node: ArenaMixinNode) -> None:
        self.rates = LoopRates(physics=_DEFAULT_DT, render=_DEFAULT_DT, ros=_DEFAULT_DT)
        self._node = node
        self._control = node.create_client_wrapper(ControlWorld, f'{SERVER}/control_world', qos_profile=SERVICE_QOS)
        self._delete_prefix = node.create_client_wrapper(DeletePrefix, f'{SERVER}/delete_prefix', qos_profile=SERVICE_QOS)
        self._get_parameters = node.create_client_wrapper(GetParameters, f'{SERVER}/get_parameters')

    async def ensure_ready(self) -> None:
        await asyncio.gather(self._control.ensure(), self._delete_prefix.ensure(), self._get_parameters.ensure())
        response = await self._get_parameters.call_timeout(GetParameters.Request(names=['physics_dt']))
        if response is None or not response.values:
            raise SimUnavailable(f'flatsim: no physics_dt from {SERVER}/get_parameters')
        dt = response.values[0].double_value
        self.rates = LoopRates(physics=dt, render=dt, ros=dt)

    def loop_constraints(self) -> LoopConstraints:
        """The server's physics_dt for every loop, set when the server starts."""
        return LoopConstraints(defaults=self.rates, fixed=True)

    async def _send(self, pause: bool, steps: int = 0) -> Time:
        response = await self._control.call_timeout(ControlWorld.Request(pause=pause, multi_step=steps))
        if response is None:
            raise SimUnavailable(f'flatsim: no answer from {SERVER}/control_world')
        if not response.success:
            raise RuntimeError(f'flatsim: control_world(pause={pause}, multi_step={steps}) refused')
        return Time.from_msg(response.time)

    async def pause(self) -> bool:
        await self._send(True)
        return True

    async def unpause(self) -> bool:
        await self._send(False)
        return True

    async def step_seconds(self, seconds: float) -> float:
        """Take whole physics steps on the paused server, returns once /clock carries the last one."""
        n = round(seconds / self.step_dt)
        if seconds > 0:
            n = max(1, n)
        if n <= 0:
            return 0.0
        chunk = max(1, round(1.0 / self.step_dt))
        reached = self._node.sim_time
        for start in range(0, n, chunk):
            reached = await self._send(True, min(chunk, n - start))
        if not await self._node.await_sim_time(reached - Time.from_float(_EPS), freeze_timeout=self.CLOCK_TIMEOUT):
            raise SimUnavailable(f'flatsim: /clock silent for {self.CLOCK_TIMEOUT}s after a step')
        return n * self.step_dt

    def env_prefix(self, env_id: int) -> str:
        return env_prefix(env_id)

    async def cleanup_namespace(self, prefix: str) -> int:
        response = await self._delete_prefix.call_timeout(DeletePrefix.Request(prefix=prefix))
        if response is None:
            raise SimUnavailable(f'flatsim: no answer from {SERVER}/delete_prefix')
        return response.removed


def _ped_extent(z: float) -> Extent:
    return z, z + _PED_HEIGHT


def _box_extent(pose: Pose, height: float) -> Extent:
    return pose.position.z - height / 2.0, pose.position.z + height / 2.0


def _ring(ring: shapely.LinearRing) -> list[Point]:
    return [(float(c[0]), float(c[1])) for c in ring.coords[:-1]]


def _segment_ring(segment: WallSegment) -> list[Point]:
    """Rectangle of the segment's width around start to end, empty for a zero-length segment."""
    sx, sy, ex, ey = segment.start.x, segment.start.y, segment.end.x, segment.end.y
    length = math.hypot(ex - sx, ey - sy)
    if length == 0.0:
        return []
    nx = -(ey - sy) / length * segment.width / 2.0
    ny = (ex - sx) / length * segment.width / 2.0
    return [(sx + nx, sy + ny), (ex + nx, ey + ny), (ex - nx, ey - ny), (sx - nx, sy - ny)]


def _outline(name: str, rings: Iterable[Sequence[Point]], extent: Extent) -> Outline:
    return Outline(name=name, rings=[Ring(x=[point[0] for point in ring], y=[point[1] for point in ring]) for ring in rings], z_min=extent[0], z_max=extent[1])


def _disc(name: str, pose: Pose, radius: float, velocity: Point = (0.0, 0.0)) -> Disc:
    z_min, z_max = _ped_extent(pose.position.z)
    return Disc(name=name, radius=ped_radius(radius), x=pose.position.x, y=pose.position.y, vx=velocity[0], vy=velocity[1], z_min=z_min, z_max=z_max)


def _answer[T](response: T | None) -> T:
    if response is None:
        raise SimUnavailable('flatsim: the server did not answer')
    return response


def mock_controllers(names: list[str], base: str) -> list[str]:
    """The controllers flatsim runs on mock hardware: all but the base controller, none when only the joint_state_broadcaster would remain."""
    rest = [name for name in names if name != base]
    return rest if any(name != 'joint_state_broadcaster' for name in rest) else []


class FlatsimSimulator(BaseSim):
    """Mirrors one env into the world of the flatsim server under the env's name prefix, the server steps it and publishes the robots' topics."""

    SIM_NAME = 'flatsim'

    def __init__(self, **kwargs: typing.Unpack[SimKwargs]) -> None:
        super().__init__(**kwargs)
        self._prefix = env_prefix(self._env_id)
        self._clients: list[ClientWrapper] = []
        self._add_floors = self._client(AddFloors, 'add_floors')
        self._add_outlines = self._client(AddOutlines, 'add_outlines')
        self._spawn_boxes = self._client(SpawnBoxes, 'spawn_boxes')
        self._delete_entities = self._client(DeleteEntities, 'delete_entities')
        self._delete_prefix = self._client(DeletePrefix, 'delete_prefix')
        self._spawn_robot_client = self._client(SpawnRobot, 'spawn_robot')
        self._set_robot_pose = self._client(SetRobotPose, 'set_robot_pose')
        self._delete_robot = self._client(DeleteRobot, 'delete_robot')
        self._republish = self._client(Republish, 'republish')
        self._discs = self.node.create_publisher(Discs, f'{SERVER}/discs', reliable(_TOPIC_QUEUE))
        self._poses = self.node.create_publisher(EntityPoses, f'{SERVER}/poses', reliable(_TOPIC_QUEUE))

        self._robots: dict[str, LaunchHandle] = {}
        self._pedestrians: dict[str, float] = {}  # disc name -> its last known radius, 0 = unknown
        self._wall_counter = itertools.count()
        self._wall_names: list[str] = []
        self._floor_names: list[str] = []
        self._box_sizes: dict[str, tuple[float, float, float]] = {}
        self._box_z_offsets: dict[str, float] = {}

    def _name(self, name: str) -> str:
        """The world-wide name of an entity of this env."""
        return name if name.startswith(self._prefix) else self._prefix + name

    def _client(self, srv_type: type, name: str) -> ClientWrapper:
        client = self.node.create_client_wrapper(srv_type, f'{SERVER}/{name}', timeout=_SERVER_TIMEOUT, qos_profile=SERVICE_QOS)
        self._clients.append(client)
        return client

    @classmethod
    async def create(cls, **kwargs: typing.Unpack[SimKwargs]) -> FlatsimSimulator:
        self = cls(**kwargs)
        self._logger.info(f'Creating FlatsimSimulator instance (prefix {self._prefix})...')
        if not all(await asyncio.gather(*(client.ensure(_SERVER_TIMEOUT) for client in self._clients))):
            raise SimUnavailable(f'flatsim: no server at {SERVER} after {_SERVER_TIMEOUT}s')
        await self.node.poll(lambda: self._discs.get_subscription_count() > 0 and self._poses.get_subscription_count() > 0, f'the subscribers of {SERVER}/discs and {SERVER}/poses')
        return self

    async def step(self, n: int = 1) -> bool:
        """Republish every robot's state and every sensor at the current time, the server owns time."""
        del n
        return _answer(await self._republish.call_timeout(Republish.Request(prefix=self._prefix))).success

    async def after_reset_episode(self) -> bool:
        """Publish the state and every sensor of this env's robots after a reset."""
        await self.step()
        return True

    def _sensors(self, robot: Robot, robot_config: arena_robots.Robot.RobotView) -> list[SensorSpec]:
        """Sensors the server simulates, a laserscan carrying the caps laser block for a URDF without its sensor."""
        namespace = str(self.node.service_namespace(robot.name))
        laser = robot.caps_of(robot_config).mobile.laser
        fan = [Fan(angle_min=laser.angle.min, angle_increment=laser.angle.increment, beams=laser.num_beams, range_max=laser.range, update_rate=float(laser.update_rate or 0.0))] if laser is not None else []
        return [
            SensorSpec(
                name=sensor.name,
                type=str(sensor.type),
                topic=arena_robots.Sensor.resolve_topic(sensor, namespace),
                frame=sensor.frame,
                sensor=sensor.sensor or '',
                fan=fan if str(sensor.type) == SensorSpec.LASERSCAN else [],
            )
            for sensor in robot_config.effective_sensors(robot.resolved_request, frames=robot.frames)
            if str(sensor.type) in _SENSOR_TYPES
        ]

    def robot_controllers(self, robot: Robot) -> list[str]:
        """The arm, torso and gripper controllers of a ros2_control robot, none for a robot with only a base controller, which stays with the server."""
        robot_config = arena_robots.Robot.RobotIdentifier(robot.model.name).resolve_sync()
        control_spec = robot_config.model_params.control
        if control_spec is None:
            return []
        base = robot.body_of(robot_config).cmd_vel_topic.split('/')[0]
        return mock_controllers(robot_controllers(robot_config, robot.resolved_assembly), base)

    async def _launch_robot_stack(self, robot: Robot, description: str) -> LaunchHandle:
        """Launch robot_state_publisher in the robot namespace, and a mock-hardware controller_manager for a ros2_control robot."""
        ld = launch.LaunchDescription()
        ld.add_action(launch_ros.actions.PushRosNamespace(namespace=str(self.node.service_namespace(robot.name))))
        ld.add_action(state_publisher_node(description, robot.frame.tf()))
        robot_config = arena_robots.Robot.RobotIdentifier(robot.model.name).resolve_sync()
        control_spec = robot_config.model_params.control
        if control_spec is not None and control_spec.is_ros2_control and control_spec.config is not None and self.robot_controllers(robot):
            control_prefix = robot_config.assembly.prefix if robot_config.assembly is not None else 'robot_'
            rendered_yaml = effective_control_yaml(
                robot.resolved_assembly,
                robot_config,
                robot.sim_path,
                robot.frame.tf(),
                sim=SimSimulator.FLATSIM,
                urdf=robot.caps_of(robot_config).rendered_urdf(),
                prefix=control_prefix,
                planar=robot.planar_of(robot_config),
                base_frame=robot.body_of(robot_config).base_frame,
                odom_frame=robot.odom_frame(robot_config),
                drives=robot.drives_of(robot_config, effort=False),
            )
            cm_node = launch_ros.actions.Node(
                package='controller_manager',
                executable='ros2_control_node',
                name='controller_manager',
                output='screen',
                parameters=[{'use_sim_time': True}, rendered_yaml],
            )
            ld.add_action(cm_node)
            ld.add_action(
                launch.actions.RegisterEventHandler(
                    launch.event_handlers.OnProcessStart(
                        target_action=cm_node,
                        on_start=[
                            launch_ros.actions.Node(
                                package='arena_runtime',
                                executable='urdf_publisher',
                                name='urdf_publisher',
                                output='screen',
                                parameters=[{'robot_description': description}],
                            )
                        ],
                    )
                )
            )
        return await self.node.do_launch_tracked(ld)

    async def _release(self, sim_path: str) -> bool:
        """Remove one robot from the world and stop its launched nodes."""
        handle = self._robots.pop(sim_path, None)
        if handle is None:
            return False
        self._forget_agent_robot(sim_path)
        removed, _ = await asyncio.gather(self._delete_robot.call_timeout(DeleteRobot.Request(name=self._name(sim_path))), handle.shutdown(), return_exceptions=True)
        return removed is not None and not isinstance(removed, BaseException)

    async def _spawn_robot(self, robot: Robot) -> bool:
        handle: LaunchHandle | None = None
        try:
            await self._release(robot.sim_path)

            robot_config = arena_robots.Robot.RobotIdentifier(robot.model.name).resolve_sync()
            served = render_robot(robot, robot_config, optim=declare(self.node, NodeParams.OPTIM).value, sensor_prefix='', effort=False)
            description = mock_arm_hardware(served.path.read_text())

            caps = robot.caps_of(robot_config)
            mobile = caps.mobile
            position = robot.pose.position
            request = SpawnRobot.Request(
                name=self._name(robot.sim_path),
                robot_namespace=str(self.node.service_namespace(robot.name)),
                tf_topic=self.node.resolve_topic_name('/tf'),
                world_frame='map',
                frame_prefix=robot.frame.tf(),
                odom_frame=mobile.odom_frame,
                base_frame=caps.body.base_frame,
                x=position.x,
                y=position.y,
                z=self._rebase_planar_robot_z(position.x, position.y, position.z),
                yaw=robot.pose.orientation.to_yaw(),
                footprint=body_ring(caps, robot.name, self._logger),
                radius=robot_footprint_radius(caps),
                drive=drive_model(mobile.planar, holonomic=mobile.is_holonomic, min_turning_radius=mobile.min_turning_radius),
                urdf=description,
                sensors=self._sensors(robot, robot_config),
            )

            handle = await self._launch_robot_stack(robot, description)
            response = _answer(await self._spawn_robot_client.call_timeout(request))
            if not response.success:
                raise RuntimeError(f'flatsim refused robot {robot.sim_path!r}: {response.message}')
            self._robots[robot.sim_path] = handle
            self._register_agent_robot(robot, robot_config)
            return True

        except Exception as e:
            self._logger.error(f'{e!r}\n{traceback.format_exc()}')
            if handle is not None:
                await handle.shutdown()
            return False

    async def robot_spawn(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return await asyncio.gather(*map(self._spawn_robot, robots))

    async def set_robot_pose(self, sim_path: str, pose: Pose) -> bool:
        if sim_path not in self._robots:
            return False
        rebased_z = self._rebase_planar_robot_z(pose.position.x, pose.position.y, pose.position.z)
        request = SetRobotPose.Request(name=self._name(sim_path), x=pose.position.x, y=pose.position.y, z=rebased_z, yaw=pose.orientation.to_yaw())
        return _answer(await self._set_robot_pose.call_timeout(request)).success

    async def robot_move(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return await asyncio.gather(*(self.set_robot_pose(robot.sim_path, robot.pose) for robot in robots))

    async def robot_delete(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return await asyncio.gather(*(self._release(robot.sim_path) for robot in robots))

    def _planar_floor_z_at_point(self, sim_x: float, sim_y: float, *, level_hint: str = '', placement_zone: str = '') -> float:
        levels: dict[str, Level] = getattr(self, '_planar_levels', None) or {}
        wm = getattr(getattr(self, '_NodeInterface__node', None), '_world_manager', None)
        if not levels and wm is not None:
            world = getattr(wm, 'world', None)
            levels = {str(k): v for k, v in (getattr(world, 'levels', None) or {}).items()}
        if not levels:
            return 0.0

        realizer = getattr(self, '_realizer', None)
        cfg = realizer.get_config() if realizer is not None and callable(getattr(realizer, 'get_config', None)) else None
        abs_x = sim_x - (float(cfg.x) if cfg is not None else 0.0)
        abs_y = sim_y - (float(cfg.y) if cfg is not None else 0.0)

        resolved_id = ''
        if not placement_zone and level_hint and str(level_hint) in levels:
            resolved_id = str(level_hint)
        if not resolved_id and wm is not None and callable(getattr(wm, 'level_of_point', None)):
            resolved_id = str(wm.level_of_point(abs_x, abs_y))
        if not resolved_id and len(levels) > 1:
            origins_map: dict[str, tuple[float, float]] = dict(getattr(realizer, '_level_origins', None) or {})
            for lid, cand_lvl in levels.items():
                ox, oy = origins_map.get(lid, (0.0, 0.0))
                corners = [c for z in cand_lvl.zones for c in z.polygon]
                if corners:
                    xs = [c.x + ox for c in corners]
                    ys = [c.y + oy for c in corners]
                    if min(xs) <= abs_x <= max(xs) and min(ys) <= abs_y <= max(ys):
                        resolved_id = lid
                        break
        if not resolved_id and realizer is not None and callable(getattr(realizer, 'placement_level', None)):
            resolved_id = str(realizer.placement_level(placement_zone, level_hint, next(iter(levels)) if len(levels) == 1 else ''))
        if not resolved_id and len(levels) == 1:
            resolved_id = next(iter(levels))

        level = levels.get(resolved_id)
        if level is None:
            return 0.0

        ox, oy = 0.0, 0.0
        rel_origins: dict[str, tuple[float, float]] = dict(getattr(realizer, '_level_origins', None) or {})
        if resolved_id in rel_origins:
            ox, oy = rel_origins[resolved_id]
        elif wm is not None:
            wm_origins = getattr(getattr(wm, '_map', None), 'level_origins', None) or {}
            if resolved_id in wm_origins:
                ox, oy = wm_origins[resolved_id]
        return float(level.floor_z_at(abs_x - ox, abs_y - oy))

    @staticmethod
    def _rebase_planar_span(span: Extent, floor_z: float, *, preserve_2d_zero_base: bool = False) -> Extent:
        if floor_z == 0.0:
            return span
        if floor_z < 0.0 and preserve_2d_zero_base and abs(span[0]) < _EPS and span[1] >= 0.5:
            return span
        if floor_z > 0.0 and -_FLOOR_REBASE_MARGIN <= span[0] < floor_z - _FLOOR_REBASE_MARGIN:
            return span
        return (span[0] - floor_z, span[1] - floor_z)

    def _rebase_planar_robot_z(self, sim_x: float, sim_y: float, z: float) -> float:
        floor_z = self._planar_floor_z_at_point(sim_x, sim_y)
        if abs(floor_z) > _FLOOR_REBASE_MARGIN and abs(z - floor_z) <= 0.5 and abs(z - floor_z) < abs(z):
            return z - floor_z
        return z

    def _planar_floor_z(self, obstacle: Obstacle) -> float:
        pos = obstacle.pose.position
        return self._planar_floor_z_at_point(pos.x, pos.y, level_hint=obstacle.level, placement_zone=obstacle.placement_zone)

    async def _obstacle_outline(self, key: str, obstacle: Obstacle) -> Outline | None:
        poly = await obstacle.footprint()
        if poly is None:
            self._logger.warning(f'obstacle {obstacle.name!r} has no annotated footprint, not spawned')
            return None
        z = obstacle.pose.position.z
        span = await obstacle.span() or (z, z + _OBSTACLE_HEIGHT)
        span = self._rebase_planar_span(span, self._planar_floor_z(obstacle))
        return _outline(key, [_ring(poly.exterior), *map(_ring, poly.interiors)], span)

    async def _send_outlines(self, outlines: Sequence[Outline]) -> bool:
        if not outlines:
            return True
        response = _answer(await self._add_outlines.call_timeout(AddOutlines.Request(outlines=list(outlines))))
        if not response.success:
            self._logger.error(f'flatsim refused {len(outlines)} outlines: {response.message}')
        return response.success

    async def _add_obstacles(self, obstacles: Sequence[tuple[str, Obstacle]]) -> tuple[bool, ...]:
        outlines = await asyncio.gather(*(self._obstacle_outline(key, obstacle) for key, obstacle in obstacles))
        sent = await self._send_outlines([outline for outline in outlines if outline is not None])
        return tuple(sent and outline is not None for outline in outlines)

    async def _remove(self, names: Sequence[str]) -> list[bool]:
        if not names:
            return []
        return list(_answer(await self._delete_entities.call_timeout(DeleteEntities.Request(names=list(names)))).removed)

    async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return await self._add_obstacles([(self._name(obstacle.sim_path), obstacle) for obstacle in obstacles])

    async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return await self._add_obstacles([(self._name(obstacle.sim_path), obstacle) for obstacle in obstacles])

    async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
        return await self._remove([self._name(obstacle.sim_path) for obstacle in obstacles])

    async def _carry_lift(self, obstacles: Sequence[Obstacle]) -> None:
        await self.obstacle_delete(obstacles)

    async def _carry_follow(self, obstacles: Sequence[Obstacle]) -> None:
        del obstacles

    async def _carry_drop(self, obstacles: Sequence[Obstacle]) -> None:
        await self.obstacle_spawn(obstacles)

    async def pedestrian_spawn(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        names = [self._name(pedestrian.sim_path) for pedestrian in pedestrians]
        for name in names:
            self._pedestrians.setdefault(name, 0.0)
        self._discs.publish(Discs(discs=[_disc(name, pedestrian.pose, self._pedestrians[name]) for name, pedestrian in zip(names, pedestrians, strict=True)]))
        return tuple(True for _ in pedestrians)

    async def pedestrian_move(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        names = [self._name(pedestrian.sim_path) for pedestrian in pedestrians]
        known = [name in self._pedestrians for name in names]
        self._discs.publish(Discs(discs=[_disc(name, pedestrian.pose, self._pedestrians[name]) for name, pedestrian, ok in zip(names, pedestrians, known, strict=True) if ok]))
        return tuple(known)

    async def pedestrian_delete(self, pedestrians: Sequence[DynamicObstacle]) -> Sequence[bool]:
        names = [self._name(pedestrian.sim_path) for pedestrian in pedestrians]
        known = tuple(name in self._pedestrians for name in names)
        for name in names:
            self._pedestrians.pop(name, None)
        self._discs.publish(Discs(removed=names))
        return known

    async def pedestrian_update(self, pedestrians: Pedestrians) -> Sequence[bool]:
        discs: list[Disc] = []
        resized: list[str] = []
        for pedestrian in pedestrians.pedestrians:
            name = self._name(pedestrian.name)
            known = self._pedestrians.get(name)
            # a message without a radius (a teleport, a possessed ped) keeps the disc's size
            radius = pedestrian.radius if pedestrian.radius > 0.0 else known or 0.0
            if known is not None and ped_radius(radius) != ped_radius(known):
                resized.append(name)
            self._pedestrians[name] = radius
            position = pedestrian.pose.position
            z_min, z_max = _ped_extent(position.z)
            discs.append(Disc(name=name, radius=ped_radius(radius), x=position.x, y=position.y, vx=pedestrian.twist.linear.x, vy=pedestrian.twist.linear.y, z_min=z_min, z_max=z_max))
        if resized:
            # the server sizes a disc only when it first sees it
            self._discs.publish(Discs(removed=resized))
        self._discs.publish(Discs(discs=discs))
        return tuple(True for _ in pedestrians.pedestrians)

    async def spawn_walls(self, walls: Sequence[Wall], clear_existing: bool = True) -> bool:
        if clear_existing:
            await self.remove_world()

        outlines: list[Outline] = []
        embedded: list[tuple[str, Obstacle]] = []
        for wall_segments, wall_obstacles in await asyncio.gather(*(wall.assets() for wall in walls)):
            for segment in wall_segments:
                name = self._name(self._realizer.realize(f'wall_{next(self._wall_counter)}'))
                raw_span = (min(segment.start.z, segment.end.z), max(segment.start.z, segment.end.z) + segment.height)
                mid_x = 0.5 * (segment.start.x + segment.end.x)
                mid_y = 0.5 * (segment.start.y + segment.end.y)
                span = self._rebase_planar_span(raw_span, self._planar_floor_z_at_point(mid_x, mid_y), preserve_2d_zero_base=True)
                outlines.append(_outline(name, [_segment_ring(segment)], span))
            for obstacle in wall_obstacles:
                embedded.append((self._name(self._realizer.realize(f'obstacle_{next(self._wall_counter)}')), obstacle))

        outlines.extend(outline for outline in await asyncio.gather(*(self._obstacle_outline(key, obstacle) for key, obstacle in embedded)) if outline is not None)
        if await self._send_outlines(outlines):
            self._wall_names.extend(outline.name for outline in outlines)
        return True

    async def spawn_floors(self, floors: Sequence[Floor]) -> bool:
        named = [FloorMsg(name=self._name(self._realizer.realize(f'floor_{next(self._wall_counter)}')), z=floor.pos.z) for floor in floors]
        response = _answer(await self._add_floors.call_timeout(AddFloors.Request(floors=named)))
        if not response.success:
            self._logger.error(f'flatsim refused the floors: {response.message}')
            return False
        self._floor_names.extend(floor.name for floor in named)
        return True

    async def remove_world(self) -> bool:
        """Remove the walls, floors and every pedestrian disc."""
        names, self._wall_names, self._floor_names = [*self._wall_names, *self._floor_names], [], []
        discs = list(self._pedestrians)
        self._pedestrians.clear()
        if discs:
            self._discs.publish(Discs(removed=discs))
        await self._remove(names)
        return True

    def _planar_box_extent(self, pose: Pose, height: float) -> Extent:
        floor_z = self._planar_floor_z_at_point(pose.position.x, pose.position.y)
        return self._rebase_planar_span(_box_extent(pose, height), floor_z, preserve_2d_zero_base=True)

    async def spawn_box(self, name: str, size: tuple[float, float, float], pose: Pose, material: MaterialIdentifier | None = None, *, velocity: tuple[float, float, float] | None = None, comb: bool = False) -> bool:
        del material, velocity, comb
        raw_min, _ = _box_extent(pose, size[2])
        z_min, z_max = self._planar_box_extent(pose, size[2])
        box = Box(name=self._name(name), size_x=size[0], size_y=size[1], x=pose.position.x, y=pose.position.y, yaw=pose.orientation.to_yaw(), z_min=z_min, z_max=z_max)
        response = _answer(await self._spawn_boxes.call_timeout(SpawnBoxes.Request(boxes=[box])))
        if response.success:
            self._box_sizes[name] = size
            getattr(self, '_box_z_offsets', {}).setdefault(name, 0.0)
            if hasattr(self, '_box_z_offsets'):
                self._box_z_offsets[name] = z_min - raw_min
        return response.success

    def _box_pose(self, name: str, pose: Pose) -> EntityPose | None:
        size = self._box_sizes.get(name)
        if size is None:
            return None
        z_offsets = getattr(self, '_box_z_offsets', None)
        if isinstance(z_offsets, dict) and name in z_offsets:
            raw_min, raw_max = _box_extent(pose, size[2])
            shift = z_offsets[name]
            z_min, z_max = raw_min + shift, raw_max + shift
        else:
            z_min, z_max = self._planar_box_extent(pose, size[2])
        return EntityPose(name=self._name(name), x=pose.position.x, y=pose.position.y, yaw=pose.orientation.to_yaw(), z_min=z_min, z_max=z_max)

    async def move_box(self, name: str, pose: Pose) -> bool:
        placed = self._box_pose(name, pose)
        if placed is None:
            return False
        self._poses.publish(EntityPoses(poses=[placed]))
        return True

    async def move_boxes(self, poses: Mapping[str, Pose]) -> bool:
        placed = [entity for name, pose in poses.items() if (entity := self._box_pose(name, pose)) is not None]
        if placed:
            self._poses.publish(EntityPoses(poses=placed))
        return len(placed) == len(poses)

    async def set_box_velocities(self, velocities: Mapping[str, tuple[float, float, float]]) -> bool:
        """Box2D boxes follow move_boxes alone."""
        return all(name in self._box_sizes for name in velocities)

    async def delete_box(self, name: str) -> bool:
        self._box_sizes.pop(name, None)
        if hasattr(self, '_box_z_offsets'):
            self._box_z_offsets.pop(name, None)
        return all(await self._remove([self._name(name)]))

    async def _leave_world(self) -> None:
        if self._delete_prefix.client.service_is_ready():
            await self._delete_prefix.call_timeout(DeletePrefix.Request(prefix=self._prefix), _SHUTDOWN_TIMEOUT)

    async def shutdown(self) -> None:
        await self.stop_mechanisms()
        handles = list(self._robots.values())
        for sim_path in self._robots:
            self._forget_agent_robot(sim_path)
        self._robots.clear()
        await asyncio.gather(self._leave_world(), *(handle.shutdown() for handle in handles), return_exceptions=True)
        self.node.destroy_publisher(self._discs)
        self.node.destroy_publisher(self._poses)
        self._pedestrians.clear()
        self._wall_names.clear()
        self._floor_names.clear()
        self._box_sizes.clear()
        if hasattr(self, '_box_z_offsets'):
            self._box_z_offsets.clear()
