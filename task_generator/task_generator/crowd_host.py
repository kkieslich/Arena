"""An env whose crowd runs alone, in this process: Arena's world and scenario loading with no launch and no ROS graph.

The world manager, the environment manager, the scenario mode and the HumanSim adapter are the ones an episode runs on,
so the engine gets the inputs an episode gives it. Only what carries them differs: the adapter's service clients hand
their requests to the engine's own callbacks (`_Direct`), and the caller gives the engine its clock.
"""

from __future__ import annotations

import asyncio
import typing
from collections.abc import Mapping, Sequence

import rclpy
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.params import MODE_SUBSYSTEM
from arena_rclpy_mixins.Async import ClientWrapper
from arena_rclpy_mixins.Time import Time
from arena_runtime.acoustics.noop import NoopAcousticsSimulator
from arena_runtime.env.environment_manager import EnvironmentManager, authored_statics
from arena_runtime.env.node import EnvNode
from arena_runtime.env.realizer import Realizer
from arena_runtime.env.robot_manager import RobotsManager
from arena_runtime.env.task_layer import EpisodeContext, TaskConfiguration, TaskContext
from arena_runtime.env.world_manager.world_manager_ros import WorldManagerROS
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
from arena_runtime.registry import EnvRegistry
from arena_runtime.sim.dummy_simulator import DummySimulator
from arena_runtime_msgs.msg import LockstepChannel
from arena_runtime_msgs.srv import ConfirmWorld
from arena_simulation_setup.tree.World import World, point_scenario_assets
from builtin_interfaces.msg import Time as TimeMsg
from rclpy.parameter import Parameter
from rclpy.serialization import deserialize_message, serialize_message
from rosgraph_msgs.msg import Clock

from task_generator.modes import Modes
from task_generator.tasks.obstacles.scenario.impl import TM_Scenario
from task_generator.tasks.registry import OBSTACLES_MODES
from task_generator.tasks.robots.fleet.impl import CROWD_OFF_KEY

Answer = typing.Callable[[str, typing.Any, typing.Any], typing.Any]


class _Direct:
    """A service client that is answered in place by `answer(service, request, response)`. A request goes through its wire
    format all the same: single-precision fields are rounded there, and a crowd that differs in the seventh digit is
    another crowd a minute later."""

    client = None

    def __init__(self, answer: Answer, service_type: typing.Any, name: str) -> None:  # noqa: ANN401 - a generated srv class
        self._answer = answer
        self._type = service_type
        self._name = name.rsplit("/", 1)[-1]

    async def ensure(self) -> None:
        pass

    async def call_timeout(self, request: object, *_args: object, **_kwargs: object) -> typing.Any:  # noqa: ANN401
        return self._answer(self._name, deserialize_message(serialize_message(request), self._type.Request), self._type.Response())


class _Crowd(ArenaHumanSimulator):
    """The HumanSim adapter without what follows a live clock: nothing is rendered, relayed or acknowledged."""

    async def _lockstep_gates(self, timeout: float = 3.0) -> bool:
        del timeout
        return False

    async def _register_lockstep_channels(self, channels: Sequence[LockstepChannel]) -> None:
        del channels

    async def unpause(self) -> None:
        pass


class _Simulator(DummySimulator):
    """Nobody looks at the bodies, so no model or material is resolved for them (a crowd takes the walls it walks round and
    the boxes its objects are annotated with from the adapter)."""

    async def safe_resolve(self, *_args: object, **_kwargs: object) -> None:
        pass


def _no_timeline(entries: Sequence[object], seed: int) -> None:
    del seed
    if entries:
        raise ValueError("a crowd alone plays no timeline")


def _ignored(*_args: object) -> None:
    """What a scenario tells the episode, with none running."""


class CrowdHost(EnvNode):
    """An env node that loads worlds and crowd scenarios into an engine of its own and ticks it."""

    def __init__(self, world: str, engine: Mapping[str, object] | None = None) -> None:
        self._crowd_engine: AgentManager | None = None
        settings = {"world": world, "human.check.models": "warn"}
        super().__init__("arena_env_node", namespace="/arena/env_0", automatically_declare_parameters_from_overrides=True, parameter_overrides=[Parameter(name, value=value) for name, value in settings.items()])
        self._engine_params = dict(engine or {})
        self._placing = EnvRegistry()
        self._placing.reserve(self._env_id, now=TimeMsg())

    async def _set_up_task(self) -> None:
        pass

    def create_client_wrapper(self, srv_type: type, srv_name: str, *_args: object, **_kwargs: object) -> ClientWrapper:
        return typing.cast("ClientWrapper", _Direct(self._answer, srv_type, str(srv_name)))

    def _answer(self, service: str, request: object, response: typing.Any) -> object:  # noqa: ANN401 - a srv response
        if service == "confirm_world":  # the one request to the runtime: where the world lies, there as here
            placement = self._placing.place(self._env_id, typing.cast("ConfirmWorld.Request", request).extent)
            response.success, response.reallocated = True, True
            response.reference, response.slot_extent, response.prespawn = (list(xy) for xy in (placement.reference, placement.slot_extent, placement.prespawn))
            return response
        for served in self.engine.services:
            if served.srv_name.rsplit("/", 1)[-1] == service:
                return typing.cast("typing.Any", served.callback)(request, response)
        raise LookupError(f"the engine has no service {service!r}")

    @property
    def engine(self) -> AgentManager:
        assert self._crowd_engine is not None, "set up first"
        return self._crowd_engine

    async def set_up(self) -> None:
        """Start the engine and the managers, which load the world."""
        params = {"mode": MODE_SUBSYSTEM, "publish_markers": 0, **self._engine_params}
        self._crowd_engine = AgentManager(namespace=self.get_fully_qualified_name(), parameter_overrides=[Parameter(name, value=value) for name, value in params.items()])
        realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=f"env_{self._env_id}"))
        simulator = _Simulator(node=self, namespace=self._namespace, realizer=realizer)
        acoustics = NoopAcousticsSimulator(node=self, namespace=self._namespace)
        self._realizer, self._simulator = realizer, simulator
        self._human_simulator = await _Crowd.create(node=self, namespace=self._namespace, simulator=simulator, realizer=realizer, acoustics=acoustics)
        self._environment_manager = EnvironmentManager(node=self, simulator=simulator, human_simulator=self._human_simulator, realizer=realizer)
        self._world_manager = WorldManagerROS(node=self, environment_manager=self._environment_manager)
        await self._world_manager.start()
        if any(level.all_elevators for level in self._world_manager.world.all_levels):
            raise NotImplementedError("a crowd alone takes no elevators: a simulator drives their doors")
        self._robots_manager = RobotsManager(node=self, environment_manager=self._environment_manager)
        self._scenario = TM_Scenario(
            node=self,
            namespace=OBSTACLES_MODES.meta(Modes.TM_Obstacles.SCENARIO).namespace,
            ctx=TaskContext(
                environment_manager=self._environment_manager,
                robots_manager=self._robots_manager,
                world_manager=self._world_manager,
                realizer=realizer,
                simulator=simulator,
                acoustics_simulator=acoustics,
                reset_lock=asyncio.Lock(),
                conf=TaskConfiguration.of(self.conf),
                episode=EpisodeContext(
                    compromise=self._compromise,
                    abort_episode=_ignored,
                    force_reset=_ignored,
                    register_timeline=_no_timeline,
                    register_conditions=_ignored,
                    register_sound_levels=_ignored,
                    publish_task_entity=_ignored,
                    task_event=_ignored,
                ),
            ),
        )

    @property
    def world(self) -> World:
        return self._world_manager.world

    async def begin(self, scenario: str, seed: int, *, parked: Sequence[str] = ()) -> None:
        """Start the crowd of `scenario` at `seed`, its first tick to come, with the floor of the `parked` spots closed to it
        (the docked objects robots stand at, as the fleet mode closes them)."""
        environment = self._environment_manager
        self.conf.General.RNG.reseed(seed)
        point_scenario_assets(None)
        self.rosparam[str].set("task.scenario.file", scenario)
        await environment.before_reset_episode()
        await environment.configure_humans([])
        world = authored_statics(self._world_manager.world_compacted())
        polygons = {spot: world.lookup_zone_polygon(spot) for spot in parked}
        if missing := sorted(spot for spot, polygon in polygons.items() if polygon is None):
            raise ValueError(f"{missing} are no spots of world {self._world_manager.loaded_world!r}")
        await environment.keep_crowd_off(CROWD_OFF_KEY, [polygon for polygon in polygons.values() if polygon is not None])
        objects, people = await self._scenario.reset(seed=seed)
        if people:
            raise ValueError(f"scenario {scenario!r} places {len(people)} people of its own, a crowd alone comes from sources")

        async def respawn() -> None:
            await environment.spawn_obstacles(objects)

        await environment.respawn(respawn)
        await environment.after_reset_episode()
        await self._human_simulator.start_clock(Time(0, 0))
        self._ticks = 0

    @property
    def dt(self) -> float:
        return float(self.engine._dt)

    def tick(self) -> None:
        """One engine tick: the clock reaches it."""
        stamp = self._ticks * self.engine._dt_ns
        clock = Clock()
        clock.clock.sec, clock.clock.nanosec = divmod(stamp, 1_000_000_000)
        self.engine._subsystem_timer_callback(clock)
        self._ticks += 1

    def destroy_node(self) -> None:
        self._heartbeat_stop.set()
        if self._crowd_engine is not None:
            self._crowd_engine.destroy_node()
        super().destroy_node()


async def crowd_host(world: str, engine: Mapping[str, object] | None = None) -> CrowdHost:
    """A host with `world` loaded; rclpy is initialized if it is not."""
    if not rclpy.ok():
        rclpy.init()
    host = CrowdHost(world, engine)
    await host.set_up()
    return host
