"""Env node adapter for arena_humansim."""

import array
import asyncio
import contextlib
import json
import math
import time
import traceback
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path

import attrs
import numpy as np
import rclpy.time
import yaml
from arena_humansim.core.interaction_kinds import InteractionType, MembershipRole
from arena_humansim.utils.types import InteractionOutcome
from arena_humansim_msgs.msg import (
    AgentFrame as AgentFrameMsg,
)
from arena_humansim_msgs.msg import (
    AgentGestures as AgentGesturesMsg,
)
from arena_humansim_msgs.msg import (
    AgentMeta as AgentMetaMsg,
)
from arena_humansim_msgs.msg import (
    AgentState as AgentStateMsg,
)
from arena_humansim_msgs.msg import (
    AgentStates as AgentStatesMsg,
)
from arena_humansim_msgs.msg import (
    Gesture as EngineGestureMsg,
)
from arena_humansim_msgs.msg import (
    InteractionFrame as InteractionFrameMsg,
)
from arena_humansim_msgs.msg import (
    ObstacleConfig as ObstacleConfigMsg,
)
from arena_humansim_msgs.msg import (
    RateKeyframe as RateKeyframeMsg,
)
from arena_humansim_msgs.msg import (
    Shape as ShapeMsg,
)
from arena_humansim_msgs.msg import (
    SinkConfig as SinkConfigMsg,
)
from arena_humansim_msgs.msg import (
    SourceConfig as SourceConfigMsg,
)
from arena_humansim_msgs.msg import (
    TeleportZone as TeleportZoneMsg,
)
from arena_humansim_msgs.msg import (
    Waypoint as WaypointMsg,
)
from arena_humansim_msgs.msg import (
    Waypoints as WaypointsMsg,
)
from arena_humansim_msgs.msg import (
    WorldObjectInfo as WorldObjectInfoMsg,
)
from arena_humansim_msgs.srv import (
    AddObstacles,
    AddSink,
    AddSource,
    AddWalls,
    AddWorldObjects,
    Feedback,
    GetProfile,
    NotifyStimulus,
    RemoveAgents,
    RemoveObstacles,
    RemoveSink,
    RemoveSource,
    RemoveWalls,
    RemoveWorldObjects,
    ResetSimulation,
    SetFlow,
    SetTeleportZones,
    SetWaypoints,
    SetZoneAccess,
    SpawnAgents,
    TeleportAgents,
    UpdateRobot,
)
from arena_people_msgs.msg import Gesture as GestureMsg
from arena_people_msgs.msg import Pedestrian, Pedestrians
from arena_rclpy_mixins.Async import ClientWrapper
from arena_rclpy_mixins.lazy import LazySubscription
from arena_rclpy_mixins.shared import FrameNamespace
from arena_rclpy_mixins.Time import Time
from arena_runtime_msgs.msg import LockstepChannel, LockstepStatus, RecordedTopic
from arena_simulation_setup.metrics import use_points
from arena_simulation_setup.shared.world import CABIN_DOOR_INSET, CABIN_DOOR_THRESHOLD, CABIN_DOOR_WIDTH, Stairs
from arena_simulation_setup.tree.assets.Human import HumanIdentifier
from arena_simulation_setup.tree.World import World, WorldView
from arena_simulation_setup.tree.World.model import elevator_doorway_pose
from arena_simulation_setup.tree.World.Scenario import Scenario, TeleportZone
from arena_simulation_setup.utils import affordance
from arena_simulation_setup.utils.affordance import AffordanceClaims, AffordanceKind, AffordanceSlot, SlotOccupied, conflicts, has_z, max_occupancy, placed_slots, seat_reach, seat_slot
from arena_simulation_setup.utils.face import front_angle, queue_theta
from geometry_msgs.msg import (
    Point,
    Point32,
    Vector3,
)
from geometry_msgs.msg import Pose as PoseMsg
from geometry_msgs.msg import (
    Pose2D as Pose2DMsg,
)
from rcl_interfaces.msg import Parameter as ParameterMsg
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters, SetParameters, SetParametersAtomically
from rclpy.parameter import Parameter
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from std_msgs.msg import String as StringMsg
from std_msgs.msg import UInt32
from visualization_msgs.msg import MarkerArray

from arena_runtime.env.constants import Constants
from arena_runtime.env.constants.rng import stable_int
from arena_runtime.env.realizer import Realizer
from arena_runtime.humans import PED_RADIUS, BaseHumanSimulator, Disc, HumanSimulatorOptions, MechanismStep, RegionSetupError, ScenarioCheckError, Segment, ped_radius, wire_radius
from arena_runtime.humans.arena_humansim.engine_inputs import EngineInputs, SequencedClient
from arena_runtime.humans.arena_humansim.lane_config import lane_msg_from_config
from arena_runtime.humans.itinerary import STIMULUS_TELEPORTED, ItineraryDriver, Stop, semantic_atom
from arena_runtime.humans.support import Support, seat_stand
from arena_runtime.shared import Door, DynamicObstacle, Elevator, Obstacle, Orientation, Pose, Position, Region, Robot, Wall

from .agent import ArenaHumanDynamicObstacle, agent_type_def, agent_type_stimuli, flow_agent_template, path_agent_type_name
from .blank import blank_factory
from .rng_keys import AgentSource, flow_model_key, seats_key, walker_key

try:
    from arena_humansim_msgs.srv import StartClock
except ImportError:  # an engine built before start_clock: its crowd starts at its first clock after a reset
    StartClock = None

try:
    from arena_humansim_msgs.srv import SetTactilePaths
except ImportError:
    SetTactilePaths = None

_DEFERRED_ID_BASE = 1 << 24

# a region call is keyed by the region's name (the engine replaces a source or sink of that name), so one that timed out is sent again
REGION_CALL_ATTEMPTS = 3

_QUEUE_FRONT_OFFSET = 0.7
TELEPORT_JUMP_M = 2.0
RENDER_LAG_FRAMES = 2
THIN_WALL_M = 0.1
BODY_HEIGHT_M = 2.0
STAIRS_QUEUE_M = 0.8
_QUEUE_STEP = 0.8


@attrs.frozen
class PedMechanics:
    """Scenario fields of a `dynamic:` entry that the arena adapter acts on besides the agent block."""

    spawn_delay: float = 0.0
    # alias -> authored entity
    semantic_alias: dict[str, str] = attrs.Factory(dict)
    # aligned with the waypoint list
    itinerary: list[dict] = attrs.Factory(list)

    @classmethod
    def from_dynamic_obstacle(cls, obs: DynamicObstacle) -> "PedMechanics":
        delay = float(obs.spawn_delay)
        if delay < 0.0 or delay != delay:
            raise ValueError(f"{obs.name}: spawn_delay must be >= 0, got {obs.spawn_delay!r}")
        alias = obs.semantic_alias or {}
        if not isinstance(alias, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in alias.items()):
            raise ValueError(f"{obs.name}: semantic_alias must map alias names to entity names, got {alias!r}")
        itinerary = obs.extra.get("itinerary") or []
        if not isinstance(itinerary, list):
            raise ValueError(f"{obs.name}: itinerary must be a list")
        return cls(spawn_delay=delay, semantic_alias=dict(alias), itinerary=list(itinerary))

    def stops(self, points: list[tuple[float, float]]) -> list[Stop] | None:
        """Itinerary stops at the given (engine-frame) waypoint positions, None when nothing holds the ped."""
        if not self.itinerary or len(self.itinerary) != len(points):
            return None
        stops = [Stop.from_dict({**meta, "x": x, "y": y}) for meta, (x, y) in zip(self.itinerary, points, strict=True)]
        return stops if any(stop.holds for stop in stops) else None


class _TargetOnly(Exception):
    """A target-only object (empty model) has no annotation to read: it is a world object without an obstacle."""


#: grid of the robot state an acknowledgement carries (m, rad, m/s): the simulator's resting robot jitters by ~1e-15 m and
#: its finite-difference velocity by ~1e-13 m/s, which the crowd amplifies over a minute; a micrometre grid takes it out
_ROBOT_STATE_GRID = 1e-6


def _quantize(agent: AgentStateMsg) -> None:
    """Snap a fed robot's pose and velocity to `_ROBOT_STATE_GRID` (0.0, not -0.0, for a resting robot)."""

    def snap(value: float) -> float:
        return round(value / _ROBOT_STATE_GRID) * _ROBOT_STATE_GRID + 0.0

    agent.pose.x, agent.pose.y, agent.pose.theta = snap(agent.pose.x), snap(agent.pose.y), snap(agent.pose.theta)
    agent.velocity.x, agent.velocity.y = snap(agent.velocity.x), snap(agent.velocity.y)


def facing_pose(pose: Pose2DMsg, front: float) -> Pose2DMsg:
    """The pose the engine approaches and queues an object from (`queue_theta`)."""
    return Pose2DMsg(x=pose.x, y=pose.y, theta=queue_theta(pose.theta, front))


def seat_capacity(humansim: Mapping[str, typing.Any], slots: Sequence[AffordanceSlot]) -> int:
    """Queue length at which needs-driven agents pass the object over: the scenario's capacity or seat count, else the most of its sit slots held together, at least 1."""
    if "capacity" in humansim:
        return int(humansim["capacity"])
    if "seats" in humansim:
        return max(1, len(humansim["seats"]))
    return max(1, max_occupancy(slots))


def slot_height(slot: AffordanceSlot) -> float:
    """Height of a sit slot's surface in the object frame, the object standing on its floor, NaN for a slot without a z range."""
    return slot.bbox[2][1] if has_z(slot.bbox) else math.nan


def seat_height(seat: Pose, slots: Sequence[AffordanceSlot]) -> float:
    """Surface height of a scenario seat in the object frame, NaN when unknown.

    Its z when the scenario gives one, else the height of the sit slot it lies in or next to (within SEAT_SLOT_REACH);
    among overlapping slots, the one whose center is nearest.
    """
    if seat.position.z > 0.0:
        return seat.position.z
    slot = seat_slot(seat, slots)
    return math.nan if slot is None else slot_height(slot)


def seat_approach(seat: Pose, front: float | None, bounding_box: Sequence[Sequence[float]] | None) -> float:
    """Where a sitter stands ahead of a seat before it sits (`seat_stand`), never inside the object's bounding box, 0 for a seat outside every slot."""
    return affordance.seat_approach(seat, front, bounding_box, seat_stand)


@attrs.frozen
class SeatHold:
    """The object seat an agent holds for a sit or lie interaction."""

    kind: InteractionType
    object_id: str
    seat: int


#: a default Pedestrian, copied (`blank_factory`): the roster builds one per walker and render
_blank_pedestrian = blank_factory(Pedestrian)


def _items(mapping: Mapping[typing.Any, object]) -> tuple[list[object], list[object]]:
    """A mapping's keys and values in order: equal to another's exactly when `tuple(mapping.items())` would be, without a tuple per item."""
    return list(mapping), list(mapping.values())


@attrs.frozen
class Seat:
    """An object seat in engine coordinates, the height of its surface above the floor (NaN when unknown) and how far ahead and behind its slot ends."""

    x: float
    y: float
    height: float
    front: float | None = None
    back: float | None = None


SEAT_PARK_TOLERANCE = 0.05  # m


def seat_holds(frame: InteractionFrameMsg) -> dict[int, SeatHold]:
    """Seats the participants of active sit and lie interactions hold, by agent."""
    holds: dict[int, SeatHold] = {}
    objects, offsets, members, seats, roles = list(frame.object_id), list(frame.member_offset), list(frame.member_id), list(frame.member_seat), list(frame.member_role)
    for index, (kind, outcome) in enumerate(zip(frame.interaction_type, frame.outcome, strict=True)):
        if kind not in (InteractionType.SIT_ON, InteractionType.LIE_ON) or outcome != InteractionOutcome.ACTIVE or not objects[index]:
            continue
        for m in range(offsets[index], offsets[index + 1]):
            if roles[m] == MembershipRole.PARTICIPANT and seats[m] >= 0:
                holds[int(members[m])] = SeatHold(kind=InteractionType(kind), object_id=objects[index], seat=int(seats[m]))
    return holds


def held_seats(frame: InteractionFrameMsg) -> dict[str, list[int]]:
    """Seat indices the participants of sit and lie interactions hold, by object."""
    held: dict[str, list[int]] = {}
    objects, offsets, seats, roles = list(frame.object_id), list(frame.member_offset), list(frame.member_seat), list(frame.member_role)
    for index, kind in enumerate(frame.interaction_type):
        if kind not in (InteractionType.SIT_ON, InteractionType.LIE_ON) or not objects[index]:
            continue
        held.setdefault(objects[index], []).extend(int(seats[m]) for m in range(offsets[index], offsets[index + 1]) if roles[m] == MembershipRole.PARTICIPANT and seats[m] >= 0)
    return held


def seat_violation(slots_by_object: Mapping[str, Sequence[AffordanceSlot]], held: Mapping[str, Sequence[int]]) -> str | None:
    """The first object whose held seats overlap or fall outside its slots, None when every held set fits."""
    for object_id, seats in sorted(held.items()):
        slots = slots_by_object.get(object_id)
        if slots is None:
            continue
        claims = AffordanceClaims(list(slots))
        for seat in seats:
            if not 0 <= seat < len(slots):
                return f"affordance invariant: {object_id} holds seat {seat} of {len(slots)}"
            try:
                claims.claim(slots[seat])
            except SlotOccupied as e:
                return f"affordance invariant: {object_id}: {e}"
    return None


def conflict_offsets(slots: Sequence[AffordanceSlot]) -> tuple[list[int], list[int]]:
    """Per-slot overlap lists flattened into offsets and indices for WorldObjectInfo."""
    offsets, flat = [0], []
    for overlapping in conflicts(slots):
        flat.extend(overlapping)
        offsets.append(len(flat))
    return offsets, flat


def reach_radius(bounding_box: Sequence[Sequence[float]]) -> float:
    """Distance from the object origin within which an agent standing beside it reaches any point of its footprint."""
    (x_min, x_max), (y_min, y_max) = bounding_box[0], bounding_box[1]
    return max(math.hypot(x, y) for x in (x_min, x_max) for y in (y_min, y_max)) + PED_RADIUS


def _drain_ticks(rate: asyncio.Queue[float]) -> int:
    """Take every tick already queued on a sim-time rate and return how many: the loop then acts once for all of them."""
    dropped = 0
    while True:
        try:
            rate.get_nowait()
        except asyncio.QueueEmpty:
            return dropped
        dropped += 1


class ArenaHumanSimulator(BaseHumanSimulator):
    PARAM_NAMESPACE = Constants.HUMAN_PARAM_NAMESPACES[Constants.HumanSimulator.ARENA]

    SERVICE_SPAWN_AGENTS = "spawn_agents"
    SERVICE_REMOVE_AGENTS = "remove_agents"
    SERVICE_UPDATE_ROBOT = "update_robot"
    SERVICE_SET_WAYPOINTS = "set_waypoints"
    SERVICE_SET_FLOW = "set_flow"
    SERVICE_ADD_SOURCE = "add_source"
    SERVICE_REMOVE_SOURCE = "remove_source"
    SERVICE_ADD_SINK = "add_sink"
    SERVICE_REMOVE_SINK = "remove_sink"
    SERVICE_ADD_WALLS = "add_walls"
    SERVICE_REMOVE_WALLS = "remove_walls"
    SERVICE_ADD_OBSTACLES = "add_obstacles"
    SERVICE_REMOVE_OBSTACLES = "remove_obstacles"
    SERVICE_ADD_WORLD_OBJECTS = "add_world_objects"
    SERVICE_REMOVE_WORLD_OBJECTS = "remove_world_objects"
    SERVICE_RESET = "reset"
    SERVICE_GET_PROFILE = "get_profile"
    SERVICE_FEEDBACK = "feedback"
    SERVICE_NOTIFY_STIMULUS = "notify_stimulus"
    SERVICE_SET_TELEPORT_ZONES = "set_teleport_zones"
    SERVICE_SET_ZONE_ACCESS = "set_zone_access"
    SERVICE_TELEPORT_AGENTS = "teleport_agents"
    SERVICE_START_CLOCK = "start_clock"
    SERVICE_SET_TACTILE_PATHS = "set_tactile_paths"
    TAKES_STIMULI = True

    def __init__(self, **kwargs: typing.Unpack[HumanSimulatorOptions]) -> None:
        super().__init__(**kwargs)

        self._spawn_client: ClientWrapper = self.node.create_client_wrapper(
            SpawnAgents,
            self.node.service_namespace(self.SERVICE_SPAWN_AGENTS),
        )
        self._remove_client: ClientWrapper = self.node.create_client_wrapper(
            RemoveAgents,
            self.node.service_namespace(self.SERVICE_REMOVE_AGENTS),
        )
        self._set_flow_client: ClientWrapper = self.node.create_client_wrapper(
            SetFlow,
            self.node.service_namespace(self.SERVICE_SET_FLOW),
        )
        self._add_source_client: ClientWrapper = self.node.create_client_wrapper(
            AddSource,
            self.node.service_namespace(self.SERVICE_ADD_SOURCE),
        )
        self._remove_source_client: ClientWrapper = self.node.create_client_wrapper(
            RemoveSource,
            self.node.service_namespace(self.SERVICE_REMOVE_SOURCE),
        )
        self._add_sink_client: ClientWrapper = self.node.create_client_wrapper(
            AddSink,
            self.node.service_namespace(self.SERVICE_ADD_SINK),
        )
        self._remove_sink_client: ClientWrapper = self.node.create_client_wrapper(
            RemoveSink,
            self.node.service_namespace(self.SERVICE_REMOVE_SINK),
        )
        self._add_walls_client: ClientWrapper = self.node.create_client_wrapper(
            AddWalls,
            self.node.service_namespace(self.SERVICE_ADD_WALLS),
        )
        self._remove_walls_client: ClientWrapper = self.node.create_client_wrapper(
            RemoveWalls,
            self.node.service_namespace(self.SERVICE_REMOVE_WALLS),
        )
        self._add_obstacles_client: ClientWrapper = self.node.create_client_wrapper(
            AddObstacles,
            self.node.service_namespace(self.SERVICE_ADD_OBSTACLES),
        )
        self._remove_obstacles_client: ClientWrapper = self.node.create_client_wrapper(
            RemoveObstacles,
            self.node.service_namespace(self.SERVICE_REMOVE_OBSTACLES),
        )
        self._add_world_objects_client: ClientWrapper = self.node.create_client_wrapper(
            AddWorldObjects,
            self.node.service_namespace(self.SERVICE_ADD_WORLD_OBJECTS),
        )
        self._remove_world_objects_client: ClientWrapper = self.node.create_client_wrapper(
            RemoveWorldObjects,
            self.node.service_namespace(self.SERVICE_REMOVE_WORLD_OBJECTS),
        )
        self._update_robot_client: ClientWrapper = self.node.create_client_wrapper(
            UpdateRobot,
            self.node.service_namespace(self.SERVICE_UPDATE_ROBOT),
        )
        self._set_waypoints_client: ClientWrapper = self.node.create_client_wrapper(
            SetWaypoints,
            self.node.service_namespace(self.SERVICE_SET_WAYPOINTS),
        )
        self._reset_client: ClientWrapper = self.node.create_client_wrapper(
            ResetSimulation,
            self.node.service_namespace(self.SERVICE_RESET),
        )
        self._get_profile_client: ClientWrapper = self.node.create_client_wrapper(
            GetProfile,
            self.node.service_namespace(self.SERVICE_GET_PROFILE),
        )
        self._feedback_client: ClientWrapper = self.node.create_client_wrapper(
            Feedback,
            self.node.service_namespace(self.SERVICE_FEEDBACK),
        )
        self._set_params_client: ClientWrapper = self.node.create_client_wrapper(
            SetParametersAtomically,
            self.node.service_namespace("arena_humansim", "set_parameters_atomically"),
        )
        self._set_viz_params_client: ClientWrapper = self.node.create_client_wrapper(
            SetParameters,
            self.node.service_namespace("arena_humansim_viz", "set_parameters"),
        )
        self._viz_config: Realizer._Configuration | None = None
        self._rendered: tuple[tuple[object, ...], tuple[object, ...]] | None = None
        self._viz_config_task: asyncio.Task[None] | None = None
        self._publish_pending = False
        self._notify_stimulus_client: ClientWrapper = self.node.create_client_wrapper(
            NotifyStimulus,
            self.node.service_namespace(self.SERVICE_NOTIFY_STIMULUS),
        )
        self._set_teleport_zones_client: ClientWrapper = self.node.create_client_wrapper(
            SetTeleportZones,
            self.node.service_namespace(self.SERVICE_SET_TELEPORT_ZONES),
        )
        self._set_zone_access_client: ClientWrapper = self.node.create_client_wrapper(
            SetZoneAccess,
            self.node.service_namespace(self.SERVICE_SET_ZONE_ACCESS),
        )
        self._teleport_agents_client: ClientWrapper = self.node.create_client_wrapper(
            TeleportAgents,
            self.node.service_namespace(self.SERVICE_TELEPORT_AGENTS),
        )
        self._start_clock_client: ClientWrapper | None = None if StartClock is None else self.node.create_client_wrapper(StartClock, self.node.service_namespace(self.SERVICE_START_CLOCK))
        self._set_tactile_paths_client: ClientWrapper | None = None if SetTactilePaths is None else self.node.create_client_wrapper(SetTactilePaths, self.node.service_namespace(self.SERVICE_SET_TACTILE_PATHS))
        # whether the engine waits for start_clock after every remove-all, set in setup()
        self._clock_on_request = False
        # since the last start_clock: the engine ticks (held again by every remove-all)
        self._clock_started = False
        # this episode's last catch-up state from the engine, and whether its lag flagged the episode
        self._catch_up_state: dict[str, typing.Any] | None = None
        self._catch_up_flagged = False
        # whether the engine waits for this adapter's acknowledgement of each frame (input_barrier), set in setup()
        self._input_barrier = False
        # stamp of the newest engine frame acknowledged with a world_state
        self._acked_ns: int = -1
        self._frame_ready = asyncio.Event()
        # the world mechanisms' tick, run in each step (see drives_mechanisms), and the sim time of its last run
        self._mechanism_step: MechanismStep | None = None
        self._mechanism_last_ns: int | None = None
        # the episode's first tick: the mechanisms' clock counts from it (see _step_mechanisms)
        self._episode_epoch_ns: int | None = None
        # engine-changing calls go through here: while the engine ticks under the barrier, a call made outside the step
        # waits for the step after the frame it was decided on, so it lands on the same tick in every run
        self._engine_inputs = EngineInputs(self._clock_ns, self._clock_stopped)
        self._clock_seen: tuple[int, float] = (-1, 0.0)
        for attr in (
            "_spawn_client",
            "_remove_client",
            "_set_flow_client",
            "_add_source_client",
            "_remove_source_client",
            "_add_sink_client",
            "_remove_sink_client",
            "_add_walls_client",
            "_remove_walls_client",
            "_add_obstacles_client",
            "_remove_obstacles_client",
            "_add_world_objects_client",
            "_remove_world_objects_client",
            "_update_robot_client",
            "_set_waypoints_client",
            "_notify_stimulus_client",
            "_set_teleport_zones_client",
            "_set_zone_access_client",
            "_teleport_agents_client",
        ):
            setattr(self, attr, typing.cast("ClientWrapper", SequencedClient(getattr(self, attr), self._engine_inputs)))
        if self._set_tactile_paths_client is not None:
            self._set_tactile_paths_client = typing.cast("ClientWrapper", SequencedClient(self._set_tactile_paths_client, self._engine_inputs))

        self._spawns_in_flight: int = 0
        self._contact_config: tuple[str, float] = ("enabled", 1.2)
        self._gesture_config: str = "enabled"

        self._agents_lock: asyncio.Lock = asyncio.Lock()
        self._older_agent_states: AgentFrameMsg | None = None
        self._prev_agent_states: AgentFrameMsg | None = None
        self._curr_agent_states: AgentFrameMsg | None = None
        self._frame_history: tuple[tuple[int, AgentFrameMsg], ...] = ()
        self._frame_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._engine_stamp_ns: int | None = None
        self._engine_dt_ns: int = round(self._ENGINE_DT_DEFAULT * 1e9)
        # sim time of the last reset that removed every agent: an engine frame stamped at or before it is the old episode's
        self._removed_at_ns: int | None = None
        self._agent_gestures: dict[int, list[EngineGestureMsg]] = {}
        self._agent_types: dict[int, str] = {}
        self._agent_sources: dict[int, AgentSource] = {}
        self._agent_type_paths: dict[str, str] = {}
        self._arena_pedestrians: Pedestrians = Pedestrians()
        self._arena_pedestrians.header.frame_id = "map"

        # IDs managed by the bridge (scenario-defined agents)
        self._bridge_agent_ids: set[int] = set()
        # IDs of flow agents (source/sink) with a live actor in the simulator
        self._flow_agent_ids: set[int] = set()
        self._removals = 0
        self._flow_meta_wait: dict[int, int] = {}
        #: rate ticks the render and relay loops coalesced under lag this episode (reset at the episode start)
        self._ticks_coalesced = dict.fromkeys(self._COALESCING_LOOPS, 0)
        self._tagged_models: dict[tuple[str, ...], list[HumanIdentifier]] = {}
        self._warned_untagged_types: set[str] = set()
        # agent_id → human-readable name (scenario YAML name or flow source label)
        self._agent_names: dict[int, str] = {}
        self._teleport_stamps: dict[int, int] = {}

        self._tick_loop_task: asyncio.Task | None = None
        self._update_loop_task: asyncio.Task | None = None
        self._feedback_loop_task: asyncio.Task | None = None

        # world mechanisms
        self._deferred_spawns: list[tuple[float, AgentStateMsg, dict[str, str]]] = []
        # delayed walkers spawned while the engine's clock waits for start_clock: (delay, msg, alias), timed from the epoch
        self._deferred_unanchored: list[tuple[float, AgentStateMsg, dict[str, str]]] = []
        self._next_deferred_id = _DEFERRED_ID_BASE
        self._itineraries: dict[int, ItineraryDriver] = {}
        self._semantic_aliases: dict[int, dict[str, str]] = {}
        self._mech_walls_desired: dict[str, list[Segment] | None] = {}
        self._mech_walls_applied: dict[str, list[str]] = {}
        self._mech_objects: dict[str, list[str]] = {}
        self._wall_pieces: dict[str, list[str]] = {}
        self._mech_walls_syncing = False

        # Publish robot poses on world_state topic (consumed by arena_humansim)
        self._world_state_pub = self.node.create_publisher(
            AgentStatesMsg,
            self.node.service_namespace("world_state"),
            10,
        )

        # Subscribe to agent_states topic from arena_humansim
        self.node.create_subscription(
            AgentFrameMsg,
            self.node.service_namespace("agent_states"),
            self._agent_states_callback,
            10,
        )

        self._held_seats: dict[str, list[int]] = {}
        self._seat_slots: dict[str, list[AffordanceSlot]] = {}
        self._seats: dict[str, list[Seat]] = {}
        self._warned_faces: set[str] = set()
        self._warned_models: set[str] = set()
        self._seat_holds: dict[int, SeatHold] = {}
        self._supports: dict[int, Support] = {}
        self._seat_violation_reported = False
        self.node.create_subscription(
            InteractionFrameMsg,
            self.node.service_namespace("interactions"),
            self._interactions_callback,
            QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.node.create_subscription(
            UInt32,
            self.node.service_namespace("input_barrier_timeouts"),
            self._barrier_timeouts_callback,
            QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.node.create_subscription(
            StringMsg,
            self.node.service_namespace("catch_up"),
            self._catch_up_callback,
            QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL),
        )

        self._debug_markers_sub = LazySubscription(
            self.node,
            self._marker_publisher,
            MarkerArray,
            self.node.service_namespace("viz"),
            self._forward_debug_markers,
            QoSProfile(
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                durability=QoSDurabilityPolicy.VOLATILE,
                history=QoSHistoryPolicy.KEEP_LAST,
                depth=5,
            ),
        )

        static_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._static_walls_pub = self.node.create_publisher(
            MarkerArray,
            self._namespace("pedestrian_markers", "static_walls"),
            static_qos,
        )
        self._static_objects_pub = self.node.create_publisher(
            MarkerArray,
            self._namespace("pedestrian_markers", "static_objects"),
            static_qos,
        )
        self.node.create_subscription(
            MarkerArray,
            self.node.service_namespace("viz_static", "walls"),
            lambda msg: self._static_walls_pub.publish(self._markers_from_engine(msg)),
            static_qos,
        )
        self.node.create_subscription(
            MarkerArray,
            self.node.service_namespace("viz_static", "objects"),
            lambda msg: self._static_objects_pub.publish(self._markers_from_engine(msg)),
            static_qos,
        )
        self.node.create_subscription(
            AgentGesturesMsg,
            self.node.service_namespace("agent_gestures"),
            self._agent_gestures_callback,
            static_qos,
        )
        self.node.create_subscription(
            AgentMetaMsg,
            self.node.service_namespace("agent_meta"),
            self._agent_meta_callback,
            static_qos,
        )

    def _forward_debug_markers(self, msg: MarkerArray):
        self._marker_publisher.publish(lambda: self._markers_from_engine(msg))

    def _markers_from_engine(self, msg: MarkerArray) -> MarkerArray:
        """Engine markers into the env frame: marker poses shift, points are pose-relative and stay."""
        cfg = self._realizer.get_config()
        for marker in msg.markers:
            marker.header.frame_id = "map"
            marker.pose.position.x += cfg.x
            marker.pose.position.y += cfg.y
        return msg

    def _interactions_callback(self, msg: InteractionFrameMsg) -> None:
        self.node.event_loop.call_soon_threadsafe(self._apply_interactions, held_seats(msg), seat_holds(msg))

    def _apply_interactions(self, held: dict[str, list[int]], holds: dict[int, SeatHold]) -> None:
        self._seat_holds = holds
        self._apply_held_seats(held)

    def _parked_support(self, agent_id: int, ex: float, ey: float) -> Support | None:
        """The seat the agent is parked on, None while it is on its feet or the seat's height is unknown."""
        hold = self._seat_holds.get(agent_id)
        seats = self._seats.get(hold.object_id, []) if hold is not None else []
        if hold is None or not 0 <= hold.seat < len(seats):
            return None
        seat = seats[hold.seat]
        if math.isnan(seat.height) or math.dist((ex, ey), (seat.x, seat.y)) > SEAT_PARK_TOLERANCE:
            return None
        return Support(kind="lie" if hold.kind == InteractionType.LIE_ON else "sit", height=seat.height, front=seat.front, back=seat.back)

    def _support(self, ped: Pedestrian) -> Support | None:
        return self._supports.get(ped.id)

    def _interaction(self, ped: Pedestrian) -> str | None:
        return InteractionType(ped.interaction_type).name if ped.interaction_id >= 0 else None

    def _apply_held_seats(self, held: dict[str, list[int]]) -> None:
        if held == self._held_seats:
            return
        self._held_seats = held
        if not self._seat_violation_reported and (violation := seat_violation(self._seat_slots, held)) is not None:
            self._seat_violation_reported = True
            self._report_incident(violation)
        self._notify_held_seats()

    def held_seats(self) -> dict[str, list[int]]:
        return {object_id: seats for object_id, seats in self._held_seats.items() if object_id in self._seat_slots}

    def _agent_states_callback(self, msg: AgentFrameMsg):
        """Cache the three newest snapshots from arena_humansim for local interpolation, a frame repeating curr's stamp only republishes the roster; drop a frame the engine sent before the
        last reset that removed every agent, which would put the old episode's walkers back."""
        stamp_ns = msg.header.stamp.sec * int(1e9) + msg.header.stamp.nanosec
        if self._removed_at_ns is not None and stamp_ns <= self._removed_at_ns:
            return
        curr = self._curr_agent_states
        if curr is None or msg.header.stamp != curr.header.stamp:
            self._older_agent_states = self._prev_agent_states
            self._prev_agent_states = curr
            self._curr_agent_states = msg
            hist = getattr(self, "_frame_history", ())
            self._frame_history = (*hist[-2:], (stamp_ns, msg))
            self._engine_stamp_ns = stamp_ns
            waiters = getattr(self, "_frame_waiters", None)
            if waiters:
                for waiter_loop, waiter_ev in tuple(waiters):
                    with contextlib.suppress(RuntimeError):
                        waiter_loop.call_soon_threadsafe(waiter_ev.set)
            if self._input_barrier:
                self.node.event_loop.call_soon_threadsafe(self._on_new_frame)
        # publish on receipt (the rate loop can race a stepped clock burst), but
        # coalesced: one roster compute per burst, not per engine tick
        if self._publish_pending:
            return
        self._publish_pending = True
        loop = self.node.event_loop
        loop.call_soon_threadsafe(lambda: loop.create_task(self._publish_on_receipt()))

    def _agent_gestures_callback(self, msg: AgentGesturesMsg):
        """Group the latest engine gestures by owner."""
        grouped: dict[int, list[EngineGestureMsg]] = {}
        for agent_id, gesture in zip(msg.agent_id, msg.gestures, strict=True):
            grouped.setdefault(agent_id, []).append(gesture)
        self._agent_gestures = grouped

    def _agent_meta_callback(self, msg: AgentMetaMsg):
        """Latest agent type, and the source and release index the engine draws a released agent from, per engine agent."""
        n = len(msg.agent_id)
        types = msg.agent_type if len(msg.agent_type) == n else [""] * n
        self._agent_types = dict(zip(msg.agent_id, types, strict=True))
        sources = msg.source_name if len(msg.source_name) == n else [""] * n
        seqs = msg.source_seq if len(msg.source_seq) == n else [0] * n
        names = msg.name if len(msg.name) == n else [""] * n
        self._agent_sources = {int(i): AgentSource(str(s), int(q), self._realizer.unprefix(str(m))) for i, s, q, m in zip(msg.agent_id, sources, seqs, names, strict=True)}
        self.preload_pose_profiles(self._agent_type_of(agent_id) for agent_id in msg.agent_id)

    def _remember_agent_type_path(self, agent_type: str) -> None:
        """File a path-based agent type under the name the engine reports for it."""
        name = path_agent_type_name(agent_type)
        if name is not None:
            self._agent_type_paths[name] = agent_type

    def _agent_type_of(self, agent_id: int) -> str:
        """Agent type of an engine agent, the spawned yaml path when its type came from a file."""
        name = self._agent_types.get(agent_id, "")
        return self._agent_type_paths.get(name, name)

    BARRIER_TIMEOUT_INCIDENT = "humansim input barrier timed out: some crowd inputs may have landed a tick early or late, the crowd is not input-deterministic"

    def _barrier_timeouts_callback(self, msg: UInt32) -> None:
        """Record against the episode that the engine ran ticks without their acknowledgement (the count is per crowd since tick 0)."""
        if msg.data > 0 and self._input_barrier and self._clock_started:
            self._logger.error(f"engine input barrier timed out {msg.data} time(s) this episode")
            self._report_incident(self.BARRIER_TIMEOUT_INCIDENT)

    #: a crowd this far behind its clock is flagged: above the 0.55 s peak of a healthy 1680 s, 357-walker fleet episode and
    #: the 0.76 s maximum lag of 8 quiet lockstep-off lanes, below the 2.8-14 s batches of the crowds that fell behind for
    #: good (HUMANSIM_STEP_PERF.md, LOCKSTEP_TEST.md); at 1.3 m/s it is 1.3 m, two thirds of the 2 m exposure radius
    CATCH_UP_LAG_LIMIT_S = 1.0
    CATCH_UP_INCIDENT = f"humansim crowd fell more than {CATCH_UP_LAG_LIMIT_S:.1f} s behind its clock: walkers stood at earlier positions than the sim time"

    def _catch_up_callback(self, msg: StringMsg) -> None:
        """The engine's catch-up state (peaks since the crowd's tick 0): flag the episode once its crowd lagged the clock by
        more than CATCH_UP_LAG_LIMIT_S. A state from before this episode's first tick (the latched one of the last crowd)
        is not this episode's."""
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(state, dict):
            return
        epoch_ns = self._episode_epoch_ns
        clock_s = state.get("clock_s")
        if not self._clock_started or epoch_ns is None or not isinstance(clock_s, int | float) or clock_s * 1e9 < epoch_ns - 1e6:
            return
        self._catch_up_state = state
        lag = state.get("peak_lag_s", 0.0)
        if isinstance(lag, int | float) and lag > self.CATCH_UP_LAG_LIMIT_S and not self._catch_up_flagged:
            self._catch_up_flagged = True
            peaks = {key: value for key, value in state.items() if key.startswith("peak_")}
            self._logger.error(f"humansim crowd behind its clock at sim {state.get('sim_s')} s: {peaks}")
            self._report_incident(self.CATCH_UP_INCIDENT)

    def recorded_topics(self) -> tuple[RecordedTopic, ...]:
        """The engine's catch-up state and input-barrier timeout count, latched: the peaks of every episode are in its record."""
        return (
            RecordedTopic(key="humansim_catch_up", topic="{tg}/catch_up", msg_type="std_msgs/msg/String", qos_transient_local=True, reliable=True, depth=1, recorded=True),
            RecordedTopic(key="humansim_input_barrier_timeouts", topic="{tg}/input_barrier_timeouts", msg_type="std_msgs/msg/UInt32", qos_transient_local=True, reliable=True, depth=1, recorded=True),
        )

    def _clock_ns(self) -> int:
        now = self.node.sim_time
        return now.sec * 1_000_000_000 + now.nanosec

    _CLOCK_STOPPED_S = 0.3

    def _clock_stopped(self) -> bool:
        """The clock has stood at or before the newest acknowledged frame for _CLOCK_STOPPED_S wall seconds: the engine waits for
        the clock, not for a step (a reset holds the lockstep clock)."""
        clock_ns, wall = self._clock_ns(), time.monotonic()
        if clock_ns != self._clock_seen[0]:
            self._clock_seen = (clock_ns, wall)
        return clock_ns <= self._acked_ns and wall - self._clock_seen[1] >= self._CLOCK_STOPPED_S

    def _on_new_frame(self) -> None:
        """Hand a new engine frame to the step loop, or, while the loops are paused, acknowledge it at once (a held-back
        engine would stall the lockstep clock the reset may still move)."""
        if self._feedback_loop_task is not None and not self._feedback_loop_task.done():
            self._frame_ready.set()
        elif self._engine_stamp_ns is not None and self._engine_stamp_ns > self._acked_ns:
            self._acknowledge(self._engine_stamp_ns)

    def _acknowledge(self, stamp_ns: int) -> None:
        """Tell the engine every input for the frame stamped `stamp_ns` is in: its next tick may run, and takes these poses."""
        self._acked_ns = stamp_ns
        self._publish_world_state(stamp_ns, always=True)

    async def _publish_on_receipt(self) -> None:
        self._publish_pending = False
        cfg = self._realizer.get_config()
        if cfg != self._viz_config and (self._viz_config_task is None or self._viz_config_task.done()):
            self._viz_config_task = asyncio.create_task(self._configure_viz(cfg))
        await self._publish_interpolated()

    async def _configure_viz(self, cfg: Realizer._Configuration) -> None:
        """Point the engine's marker node at this env's marker topic, shifted by the env offset."""
        parameters = [
            Parameter("output_topic", value=self._marker_publisher.publisher.topic_name).to_parameter_msg(),
            Parameter("offset_x", value=float(cfg.x)).to_parameter_msg(),
            Parameter("offset_y", value=float(cfg.y)).to_parameter_msg(),
            Parameter("robot_bodies", value=False).to_parameter_msg(),
        ]
        response = await self._set_viz_params_client.call_timeout(SetParameters.Request(parameters=parameters))
        if response is not None and all(result.successful for result in response.results):
            self._viz_config = cfg

    def _render_ns(self, now_ns: int) -> int:
        """Sim time shown to receivers: a constant RENDER_LAG_FRAMES engine dt behind now, so it advances with the clock and stays inside the buffered frames while the next one is in flight."""
        if self._curr_agent_states is None or self._prev_agent_states is None:
            return now_ns
        return now_ns - RENDER_LAG_FRAMES * self._engine_dt_ns

    async def _publish_interpolated(self, *, at_ns: int | None = None) -> None:
        """Interpolate the buffered engine frames at the render time and publish the roster.

        Without the skeleton a render of the inputs and render time the last one had is skipped: the roster would come out
        the same but for the animation, which it does not carry (`_render_inputs`).
        """
        now = self.node.sim_time
        now_ns = at_ns if at_ns is not None else (now.sec * int(1e9) + now.nanosec)
        render_ns = self._render_ns(now_ns)
        if not self._skeleton:
            inputs = self._render_inputs(render_ns)
            last, self._rendered = self._rendered, inputs
            if inputs is not None and last is not None and all(a is b for a, b in zip(inputs[0], last[0], strict=True)) and inputs[1] == last[1]:
                return
        states = self._interpolate_agent_states(render_ns)
        if states is None:
            return
        peds = self._agent_states_to_pedestrians(states)
        async with self._agents_lock:
            self._arena_pedestrians = peds
        self.publish_arena_peds(peds)

    def _render_inputs(self, render_ns: int) -> tuple[tuple[object, ...], tuple[object, ...]] | None:
        """Everything a render at `render_ns` reads but the animation clock: the objects it reads that are replaced on change
        (compared by identity, held so their ids stay theirs) and the values of the ones changed in place; None while a
        render also moves a ped by that clock.

        A render differs from the last one only when its render time, a frame, the gestures, names, types, sources, seats,
        held seats, model paths, stairs or the env offset changed, or a ped rests, tilts or is possessed (their poses
        follow the animation clock).
        """
        if self._rests or self._tilted or len(self._possession):
            return None
        cfg = self._realizer.get_config()
        replaced = (self._curr_agent_states, self._prev_agent_states, self._older_agent_states, self._agent_gestures, self._agent_types, self._agent_sources, self._seat_holds, self._known_stairs)
        in_place = (
            render_ns,
            self._engine_stamp_ns,
            _items(self._teleport_stamps),
            _items(self._agent_names),
            _items(self._agent_type_paths),
            _items(self._ped_model_uris),
            _items(self._seats),
            (cfg.x, cfg.y, cfg.prefix),
        )
        return replaced, in_place

    def _interpolate_agent_states(self, now_ns: int) -> AgentFrameMsg | None:
        """Lerp between the two buffered agent states around the given timestamp, an empty frame at the engine's latest stamp once its agents are removed."""
        history: tuple[tuple[int, AgentFrameMsg], ...] = getattr(self, "_frame_history", ())
        if history:
            if len(history) == 1:
                return history[0][1]
            prev_ns, prev = history[-2]
            curr_ns, curr = history[-1]
            for idx in range(len(history) - 2, -1, -1):
                a_ns, a_msg = history[idx]
                b_ns, b_msg = history[idx + 1]
                prev_ns, prev = a_ns, a_msg
                curr_ns, curr = b_ns, b_msg
                if now_ns >= a_ns:
                    break
        else:
            curr = self._curr_agent_states
            if curr is None:
                if self._engine_stamp_ns is None:
                    return None
                empty = AgentFrameMsg()
                empty.header.stamp.sec = self._engine_stamp_ns // int(1e9)
                empty.header.stamp.nanosec = self._engine_stamp_ns % int(1e9)
                return empty
            prev = self._prev_agent_states
            if prev is None:
                return curr
            older = self._older_agent_states
            if older is not None and now_ns < prev.header.stamp.sec * int(1e9) + prev.header.stamp.nanosec:
                prev, curr = older, prev
            prev_ns = prev.header.stamp.sec * int(1e9) + prev.header.stamp.nanosec
            curr_ns = curr.header.stamp.sec * int(1e9) + curr.header.stamp.nanosec
        dt_ns = curr_ns - prev_ns
        if dt_ns <= 0:
            return curr

        alpha = max(0.0, min(1.0, (now_ns - prev_ns) / dt_ns))
        inv = 1.0 - alpha
        _, ci, pi = np.intersect1d(np.asarray(curr.agent_id), np.asarray(prev.agent_id), assume_unique=True, return_indices=True)
        if self._teleport_stamps:
            self._teleport_stamps = {agent_id: stamp for agent_id, stamp in self._teleport_stamps.items() if prev_ns < stamp}
            keep = ~np.isin(np.asarray(curr.agent_id)[ci], list(self._teleport_stamps))
            ci, pi = ci[keep], pi[keep]
        speed = np.maximum(np.hypot(np.asarray(curr.vx)[ci], np.asarray(curr.vy)[ci]), np.hypot(np.asarray(prev.vx)[pi], np.asarray(prev.vy)[pi]))
        jumped = np.hypot(np.asarray(curr.x)[ci] - np.asarray(prev.x)[pi], np.asarray(curr.y)[ci] - np.asarray(prev.y)[pi]) > TELEPORT_JUMP_M + speed * dt_ns / 1e9
        ci, pi = ci[~jumped], pi[~jumped]

        # stamp with the time the lerped pose corresponds to, receivers dead-reckon from it
        pose_ns = prev_ns + int(alpha * dt_ns)
        msg = AgentFrameMsg(**{field: getattr(curr, field) for field in curr.get_fields_and_field_types() if field != "header"})
        msg.header.stamp.sec = int(pose_ns // int(1e9))
        msg.header.stamp.nanosec = int(pose_ns % int(1e9))
        msg.header.frame_id = curr.header.frame_id

        fields = ("x", "y", "vx", "vy", "gait_phase") if len(curr.gait_phase) and len(prev.gait_phase) else ("x", "y", "vx", "vy")
        for field in fields:
            values = np.array(getattr(curr, field))
            values[ci] = inv * np.asarray(getattr(prev, field))[pi] + alpha * values[ci]
            setattr(msg, field, array.array("d", values.tobytes()))
        theta = np.array(curr.theta)
        prev_theta = np.asarray(prev.theta)[pi]
        d_theta = np.arctan2(np.sin(theta[ci] - prev_theta), np.cos(theta[ci] - prev_theta))
        theta[ci] = prev_theta + alpha * d_theta
        msg.theta = array.array("d", theta.tobytes())
        return msg

    async def _hold_clock_until_start(self) -> None:
        """Have the engine hold its tick clock after every remove-all until `start_clock` gives it the episode start.

        Without it the engine's first tick after the reset's remove-all lands wherever the clock is then, and the reset moves
        the clock by a varying amount afterwards (robot placement steps, bringup windows): the crowd starts a varying number of
        ticks and a varying phase of a tick before the episode, so the same world and seed do not give the same crowd.
        """
        if self._start_clock_client is None:
            self._logger.warning("arena_humansim_msgs has no StartClock: the crowd starts at the engine's first clock after a reset, so seed-paired episodes can differ")
            return
        held = Parameter("start_on_request", value=True).to_parameter_msg()
        barrier = Parameter("input_barrier", value=True).to_parameter_msg()
        gated = await self._lockstep_gates()
        response = await self._set_params_client.call_timeout(SetParametersAtomically.Request(parameters=[held, barrier])) if gated else None
        if response is not None and response.result.successful:
            self._input_barrier = True
        elif not gated:
            self._logger.info("no gating lockstep run: the engine does not wait for frame acknowledgements (a wall-clock sim would leave it behind)")
            response = await self._set_params_client.call_timeout(SetParametersAtomically.Request(parameters=[held]))
        else:
            reason = response.result.reason if response is not None else "timeout"
            self._logger.warning(f"arena_humansim takes no input barrier ({reason}): inputs land a tick early or late as messages race the clock, so seed-paired episodes can differ")
            response = await self._set_params_client.call_timeout(SetParametersAtomically.Request(parameters=[held]))
        if response is None or not response.result.successful:
            reason = response.result.reason if response is not None else "timeout"
            self._logger.warning(f"arena_humansim does not hold its clock for the episode start ({reason}): the crowd starts at its first clock after a reset, so seed-paired episodes can differ")
            return
        await self._start_clock_client.ensure()
        self._clock_on_request = True

    _LOCKSTEP_STATUS = "/arena/state/lockstep"

    async def _lockstep_gates(self, timeout: float = 3.0) -> bool:
        """Whether a lockstep run gates the clock (active, not ungated), from the runtime's latched status. Only then can
        the engine wait for each frame's acknowledgement: a clock that runs on wall time would leave it behind."""
        if self.node.count_publishers(self._LOCKSTEP_STATUS) == 0:
            return False  # no runtime lockstep at all: do not wait for a status nobody sends
        loop = asyncio.get_running_loop()
        status: asyncio.Future[LockstepStatus] = loop.create_future()

        def receive(msg: LockstepStatus) -> None:
            loop.call_soon_threadsafe(lambda: status.done() or status.set_result(msg))

        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        subscription = self.node.create_subscription(LockstepStatus, self._LOCKSTEP_STATUS, receive, qos)
        began = time.monotonic()
        try:
            msg = await asyncio.wait_for(status, timeout)
        except TimeoutError:
            self._logger.warning(f"no lockstep status on {self._LOCKSTEP_STATUS} in {timeout:.0f} s: the engine does not wait for frame acknowledgements")
            return False
        finally:
            self.node.destroy_subscription(subscription)
        self._logger.info(f"lockstep status after {time.monotonic() - began:.3f} s: active={msg.active} ungated={msg.ungated}")
        return bool(msg.active and not msg.ungated)

    _SEMANTICS_WAIT_S = 2.0

    async def _semantics_delivered(self) -> None:
        """Wait (a bounded while) until the semantic changes the reset made are with the engine: they go out from a background
        task, which would otherwise land them before tick 0 or a few ticks later, as it races start_clock."""
        deadline = time.monotonic() + self._SEMANTICS_WAIT_S
        while (getattr(self, "_semantic_draining", False) or getattr(self, "_semantic_backlog", None)) and time.monotonic() < deadline:
            await asyncio.sleep(0.001)
        self._mechanism_last_ns = None

    #: the loops that coalesce queued rate ticks
    _COALESCING_LOOPS = ("render", "relay")

    def coalesced_ticks(self) -> dict[str, int]:
        return dict(getattr(self, "_ticks_coalesced", {}))  # a simulator built without __init__ (tests) has none

    async def _await_engine_frame_for_clock(self, t_ns: int) -> bool:
        if not self._clock_started or self._episode_epoch_ns is None or self._engine_dt_ns <= 0:
            return False
        if t_ns < self._episode_epoch_ns:
            return False
        max_due_ns = self._episode_epoch_ns + ((t_ns - self._episode_epoch_ns) // self._engine_dt_ns) * self._engine_dt_ns
        render_ns = max(self._episode_epoch_ns, t_ns - RENDER_LAG_FRAMES * self._engine_dt_ns)
        needed_ns = self._episode_epoch_ns + ((render_ns - self._episode_epoch_ns + self._engine_dt_ns - 1) // self._engine_dt_ns) * self._engine_dt_ns
        needed_ns = min(needed_ns, max_due_ns)
        if self._engine_stamp_ns is None or self._engine_stamp_ns < needed_ns - 1_000_000:
            waiters = getattr(self, "_frame_waiters", None)
            if waiters is None:
                waiters = set()
                self._frame_waiters = waiters
            loop = asyncio.get_running_loop()
            ev = asyncio.Event()
            entry = (loop, ev)
            waiters.add(entry)
            deadline = time.monotonic() + 5.0
            try:
                while self._engine_stamp_ns is None or self._engine_stamp_ns < needed_ns - 1_000_000:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    ev.clear()
                    if self._engine_stamp_ns is not None and self._engine_stamp_ns >= needed_ns - 1_000_000:
                        break
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=remaining)
                    except TimeoutError:
                        break
            finally:
                waiters.discard(entry)
        if self._engine_stamp_ns is None or self._engine_stamp_ns < needed_ns - 1_000_000:
            self._logger.warning(f"sync_to_clock timed out waiting for engine frame {needed_ns / 1e9:.3f}s (latest={None if self._engine_stamp_ns is None else round(self._engine_stamp_ns / 1e9, 3)}s)")
        return True

    def _has_body_pose_override(self) -> bool:
        if len(self._possession):
            return True
        for owned in self._agent_gestures.values():
            for g in owned:
                if g.slot == "body" and g.render_pose_override:
                    return True
        return False

    def _lerp_xyv_arrays(
        self,
        now_ns: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        history: tuple[tuple[int, AgentFrameMsg], ...] = getattr(self, "_frame_history", ())
        if history:
            if len(history) == 1:
                only = history[0][1]
                return (
                    np.asarray(only.agent_id),
                    np.asarray(only.x, dtype=np.float64),
                    np.asarray(only.y, dtype=np.float64),
                    np.asarray(only.vx, dtype=np.float64),
                    np.asarray(only.vy, dtype=np.float64),
                )
            prev_ns, prev = history[-2]
            curr_ns, curr = history[-1]
            for idx in range(len(history) - 2, -1, -1):
                a_ns, a_msg = history[idx]
                b_ns, b_msg = history[idx + 1]
                prev_ns, prev = a_ns, a_msg
                curr_ns, curr = b_ns, b_msg
                if now_ns >= a_ns:
                    break
        else:
            curr = self._curr_agent_states
            if curr is None:
                if self._engine_stamp_ns is None:
                    return None
                empty = np.empty((0,), dtype=np.float64)
                return np.empty((0,), dtype=np.int64), empty, empty, empty, empty
            prev = self._prev_agent_states
            if prev is None:
                return (
                    np.asarray(curr.agent_id),
                    np.asarray(curr.x, dtype=np.float64),
                    np.asarray(curr.y, dtype=np.float64),
                    np.asarray(curr.vx, dtype=np.float64),
                    np.asarray(curr.vy, dtype=np.float64),
                )
            older = self._older_agent_states
            if older is not None and now_ns < prev.header.stamp.sec * int(1e9) + prev.header.stamp.nanosec:
                prev, curr = older, prev
            prev_ns = prev.header.stamp.sec * int(1e9) + prev.header.stamp.nanosec
            curr_ns = curr.header.stamp.sec * int(1e9) + curr.header.stamp.nanosec

        curr_ids = np.asarray(curr.agent_id)
        cx = np.array(curr.x, dtype=np.float64)
        cy = np.array(curr.y, dtype=np.float64)
        cvx = np.array(curr.vx, dtype=np.float64)
        cvy = np.array(curr.vy, dtype=np.float64)
        dt_ns = curr_ns - prev_ns
        if dt_ns <= 0 or len(curr_ids) == 0:
            return curr_ids, cx, cy, cvx, cvy

        alpha = max(0.0, min(1.0, (now_ns - prev_ns) / dt_ns))
        inv = 1.0 - alpha
        prev_ids = np.asarray(prev.agent_id)
        _, ci, pi = np.intersect1d(curr_ids, prev_ids, assume_unique=True, return_indices=True)
        if self._teleport_stamps:
            self._teleport_stamps = {agent_id: stamp for agent_id, stamp in self._teleport_stamps.items() if prev_ns < stamp}
            keep = ~np.isin(curr_ids[ci], list(self._teleport_stamps))
            ci, pi = ci[keep], pi[keep]
        px = np.asarray(prev.x, dtype=np.float64)
        py = np.asarray(prev.y, dtype=np.float64)
        pvx = np.asarray(prev.vx, dtype=np.float64)
        pvy = np.asarray(prev.vy, dtype=np.float64)
        speed = np.maximum(np.hypot(cvx[ci], cvy[ci]), np.hypot(pvx[pi], pvy[pi]))
        jumped = np.hypot(cx[ci] - px[pi], cy[ci] - py[pi]) > TELEPORT_JUMP_M + speed * dt_ns / 1e9
        ci, pi = ci[~jumped], pi[~jumped]

        cx[ci] = inv * px[pi] + alpha * cx[ci]
        cy[ci] = inv * py[pi] + alpha * cy[ci]
        cvx[ci] = inv * pvx[pi] + alpha * cvx[ci]
        cvy[ci] = inv * pvy[pi] + alpha * cvy[ci]
        return curr_ids, cx, cy, cvx, cvy

    async def sync_to_clock(self, t: Time) -> Pedestrians | None:
        t_ns = t.sec * 1_000_000_000 + t.nanosec
        if not await self._await_engine_frame_for_clock(t_ns):
            return None
        states = self._interpolate_agent_states(self._render_ns(t_ns))
        if states is None:
            return None
        peds = self._agent_states_to_pedestrians(states)
        if len(self._possession):
            peds.pedestrians = self._possession.substitute(peds.pedestrians, t.to_seconds())
        return peds

    async def sync_planner_observations(
        self,
        t: Time,
    ) -> tuple[np.ndarray | Pedestrians, dict[str, tuple[float, float]]] | None:
        if self._has_body_pose_override():
            peds = await self.sync_to_clock(t)
            if peds is None:
                return None
            cfg = self._realizer.get_config()
            lx, ly = self._realizer.get_level_origin("")
            ox_total = cfg.x + lx
            oy_total = cfg.y + ly
            fallback_map = {self.authored_name(p.name): (p.pose.position.x - ox_total, p.pose.position.y - oy_total) for p in peds.pedestrians}
            return peds, fallback_map

        t_ns = t.sec * 1_000_000_000 + t.nanosec
        if not await self._await_engine_frame_for_clock(t_ns):
            return None
        arrays = self._lerp_xyv_arrays(self._render_ns(t_ns))
        if arrays is None:
            return None
        agent_ids, xs, ys, vxs, vys = arrays
        n = int(agent_ids.shape[0])
        cfg = self._realizer.get_config()
        ox, oy = cfg.x, cfg.y
        det = np.empty((n, 5), dtype=np.float32)
        if n > 0:
            det[:, 0] = agent_ids.astype(np.float32)
            det[:, 1] = (xs + ox).astype(np.float32)
            det[:, 2] = (ys + oy).astype(np.float32)
            det[:, 3] = vxs.astype(np.float32)
            det[:, 4] = vys.astype(np.float32)
        lx, ly = self._realizer.get_level_origin("")
        names = self._agent_names
        authored = self.authored_name
        ped_map: dict[str, tuple[float, float]] = {authored(names.get(aid, str(aid))): (ex - lx, ey - ly) for aid, ex, ey in zip(agent_ids.tolist(), xs.tolist(), ys.tolist(), strict=True)}
        return det, ped_map

    async def start_clock(self, epoch: Time) -> None:
        """Start the engine's tick clock, held since the reset's remove-all, at the episode start: its first tick is stamped `epoch`."""
        self._ticks_coalesced = dict.fromkeys(self._COALESCING_LOOPS, 0)
        if not self._clock_on_request or self._start_clock_client is None:
            return
        assert StartClock is not None
        # a walker delayed by d s comes in at epoch + d, however long the reset took after it was spawned (with the barrier
        # the step loop counts in episode seconds, see _episode_s)
        self._episode_epoch_ns = epoch.sec * 1_000_000_000 + epoch.nanosec
        base_s = 0.0 if self._input_barrier else epoch.to_seconds()
        self._deferred_spawns.extend((base_s + delay, msg, alias) for delay, msg, alias in self._deferred_unanchored)
        self._deferred_unanchored.clear()
        self._deferred_spawns.sort(key=lambda entry: entry[0])
        if self._input_barrier:
            await self._semantics_delivered()
        response = await self._start_clock_client.call_timeout(StartClock.Request(epoch=epoch.to_msg()))
        self._clock_started = response is not None and response.success
        self._catch_up_flagged = False
        self._catch_up_state = None
        # from the first tick on, calls made outside a step wait for the step (a held clock sends no frame to step on)
        self._engine_inputs.active = self._clock_started and self._input_barrier and self._feedback_loop_task is not None
        if response is None or not response.success:
            # a reset that failed before its remove-all leaves the engine ticking; a held one would stall the lockstep gate
            self._logger.error(f"arena_humansim did not start its clock at {epoch.to_seconds():.3f} s: {'timeout' if response is None else response.message}")

    _ENGINE_DT_DEFAULT = 0.05

    async def _engine_dt(self) -> float:
        """Read the engine's tick length from its dt param."""
        client = self.node.create_client_wrapper(
            GetParameters,
            self.node.service_namespace("arena_humansim", "get_parameters"),
        )
        try:
            response = await client.call_timeout(GetParameters.Request(names=["dt"]))
        except Exception as e:
            self._logger.warning(f"engine dt read failed ({e}), assuming {self._ENGINE_DT_DEFAULT}")
            return self._ENGINE_DT_DEFAULT
        values = response.values if response is not None else []
        if values and values[0].type == ParameterType.PARAMETER_DOUBLE and values[0].double_value > 0.0:
            return values[0].double_value
        self._logger.warning(f"engine dt param unavailable, assuming {self._ENGINE_DT_DEFAULT}")
        return self._ENGINE_DT_DEFAULT

    async def configure_contact(self, mode: str, standing_distance: float) -> None:
        if self._contact_config == (mode, standing_distance):
            return
        request = SetParametersAtomically.Request(
            parameters=[
                Parameter("contact_mode", value=mode).to_parameter_msg(),
                Parameter("locomotion_standing_distance", value=float(standing_distance)).to_parameter_msg(),
            ],
        )
        response = await self._set_params_client.call_timeout(request)
        if response is None or not response.result.successful:
            reason = response.result.reason if response is not None else "timeout"
            raise RuntimeError(f"arena_humansim rejected contact_mode={mode!r} standing_distance={standing_distance}: {reason}")
        self._contact_config = (mode, standing_distance)
        self._logger.info(f"contact_mode={mode} standing_distance={standing_distance}")

    async def configure_gestures(self, mode: str) -> None:
        if self._gesture_config == mode:
            return
        request = SetParametersAtomically.Request(parameters=[Parameter("gesture_mode", value=mode).to_parameter_msg()])
        response = await self._set_params_client.call_timeout(request)
        if response is None or not response.result.successful:
            reason = response.result.reason if response is not None else "timeout"
            raise RuntimeError(f"arena_humansim rejected gesture_mode={mode!r}: {reason}")
        self._gesture_config = mode
        self._logger.info(f"gesture_mode={mode}")

    async def _configure_impl(self, params: Sequence[ParameterMsg]) -> set[str]:
        accepted: set[str] = set()
        if params:
            response = await self._set_params_client.call_timeout(SetParametersAtomically.Request(parameters=list(params)))
            if response is not None and response.result.successful:
                accepted = {p.name for p in params}
            elif response is not None:
                self._logger.error(f"engine rejected human params {[p.name for p in params]}: {response.result.reason}")
        await self._reset_client.call_timeout(ResetSimulation.Request(soft=True))
        return accepted

    async def setup(self):
        await asyncio.gather(
            *(
                client.ensure()
                for client in (
                    self._spawn_client,
                    self._remove_client,
                    self._set_flow_client,
                    self._add_source_client,
                    self._remove_source_client,
                    self._add_sink_client,
                    self._remove_sink_client,
                    self._add_walls_client,
                    self._remove_walls_client,
                    self._add_obstacles_client,
                    self._remove_obstacles_client,
                    self._add_world_objects_client,
                    self._remove_world_objects_client,
                    self._update_robot_client,
                    self._set_waypoints_client,
                    self._reset_client,
                    self._get_profile_client,
                    self._feedback_client,
                    self._notify_stimulus_client,
                    self._set_teleport_zones_client,
                    self._set_zone_access_client,
                    self._teleport_agents_client,
                    self._set_params_client,
                )
            )
        )
        self._logger.info("All arena_humansim services available")
        await self._hold_clock_until_start()

        # gate period = engine dt: one sample per window paces the sim to the
        # engine's true coverage, so the clock cannot outrun the ped simulation
        engine_dt = await self._engine_dt()
        self._engine_dt_ns = round(engine_dt * 1e9)
        await self._register_lockstep_channels(
            [
                LockstepChannel(
                    name="engine",
                    topic=str(self.node.service_namespace("agent_states")),
                    type="arena_humansim_msgs/msg/AgentFrame",
                    period_s=engine_dt,
                    hard=True,
                ),
                # hard: a starved roster makes consumers dead-reckon and snap, a slow one should pace the sim down
                LockstepChannel(
                    name="peds",
                    topic=str(self._namespace("arena_peds")),
                    type="arena_people_msgs/msg/Pedestrians",
                    period_s=(RENDER_LAG_FRAMES + 1) * engine_dt,
                    hard=True,
                ),
            ]
        )

        await self.unpause()

    @classmethod
    async def create(cls, **kwargs: typing.Unpack[HumanSimulatorOptions]) -> "ArenaHumanSimulator":
        self = cls(**kwargs)
        await self.setup()
        return self

    async def pause(self):
        tasks = [t for t in (self._tick_loop_task, self._update_loop_task, self._feedback_loop_task) if t is not None]
        self._tick_loop_task = self._update_loop_task = self._feedback_loop_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # paused, nothing steps: held calls go out now and new ones at once, and frames are acknowledged on arrival
        self._engine_inputs.active = False
        await self._engine_inputs.flush()
        if self._input_barrier and self._engine_stamp_ns is not None and self._engine_stamp_ns > self._acked_ns:
            self._acknowledge(self._engine_stamp_ns)

    async def unpause(self):
        await self.pause()
        self._tick_loop_task = asyncio.create_task(self._interpolation_loop())
        self._update_loop_task = asyncio.create_task(self._pedestrian_update_loop())
        if self._input_barrier:
            # while the engine waits for start_clock calls go out at once: they land before tick 0 (the reset awaits them)
            self._engine_inputs.active = self._clock_started
            self._frame_ready.set()
            self._feedback_loop_task = asyncio.create_task(self._step_loop())
        else:
            self._feedback_loop_task = asyncio.create_task(self._feedback_loop())

    @property
    def agent_states(self) -> AgentFrameMsg | None:
        return self._curr_agent_states

    TICK_RATE = 50.0  # Hz, local interpolation rate
    FLOW_META_TICKS = 50
    FLOW_MODEL = "default"
    FEEDBACK_RATE = 20.0  # Hz, matches the possession stream rate

    async def _interpolation_loop(self):
        """Interpolate agent states locally at TICK_RATE and publish pedestrians."""
        try:
            with self.node.sim_time_rate(self.TICK_RATE) as (done, rate):
                while not done.is_set():
                    await rate.get()
                    # a backlog of ticks renders once: every render reads the current sim time, so the queued ones would
                    # only repeat the newest frame back to back, holding the event loop for seconds on a loaded lane
                    self._ticks_coalesced["render"] += _drain_ticks(rate)
                    await self._publish_interpolated()
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self._logger.error(f"Error in interpolation loop: {e}\n{traceback.format_exc()}")

    def _runtime_obstacle(
        self,
        name: str,
        pose: Pose,
        *,
        model: str | HumanIdentifier = FLOW_MODEL,
        velocity: float = 0.0,
    ) -> DynamicObstacle:
        """Build a runtime DynamicObstacle with env-prefixed sim_path."""
        obs = DynamicObstacle(
            name=name,
            pose=pose,
            model=model,
            waypoints=[],
            velocity=velocity,
        )
        obs.sim_path = self._realizer.prefix(name)
        return obs

    def _make_flow_dynamic_obstacle(self, frame: AgentFrameMsg, i: int, model: str | HumanIdentifier) -> DynamicObstacle:
        """Create a DynamicObstacle for the source-spawned agent at index i."""
        return self._runtime_obstacle(
            name=f"flow_{frame.agent_id[i]}",
            pose=Pose(Position(*self._from_engine(frame.x[i], frame.y[i]))),
            model=model,
            velocity=frame.desired_velocity[i],
        )

    async def _flow_model(self, agent_id: int) -> str | HumanIdentifier:
        """A human model on disk carrying every asset tag of the flow agent's type, FLOW_MODEL when the type lists none or nothing matches."""
        agent_type = self._agent_type_of(agent_id)
        definition = agent_type_def(agent_type) if agent_type else None
        if definition is None or not definition.assets:
            return self.FLOW_MODEL
        if definition.assets not in self._tagged_models:
            self._tagged_models[definition.assets] = await HumanIdentifier.tagged(definition.assets)
        matches = self._tagged_models[definition.assets]
        if not matches:
            if agent_type not in self._warned_untagged_types:
                self._warned_untagged_types.add(agent_type)
                self._logger.warning(f"agent type {agent_type!r} asks for a human model tagged {list(definition.assets)}, no bundle on disk carries them; using {self.FLOW_MODEL!r}")
            return self.FLOW_MODEL
        rng = self.node.conf.General.RNG.stream(*flow_model_key(agent_id, self._agent_sources.get(agent_id, AgentSource())))
        return matches[int(rng.integers(len(matches)))]

    # The engine runs in the world frame (authored coordinates, levels laid out), this adapter owns the env offset:
    # everything sent in is un-shifted, everything coming out is shifted back.
    def _to_engine(self, x: float, y: float) -> tuple[float, float]:
        cfg = self._realizer.get_config()
        return float(x - cfg.x), float(y - cfg.y)

    def _from_engine(self, x: float, y: float) -> tuple[float, float]:
        cfg = self._realizer.get_config()
        return float(x + cfg.x), float(y + cfg.y)

    def _engine_pose(self, pose: Pose) -> Pose2DMsg:
        x, y = self._to_engine(pose.position.x, pose.position.y)
        return Pose2DMsg(x=x, y=y, theta=pose.orientation.to_yaw())

    def _queue_pose(self, obstacle: Obstacle, pose: Pose2DMsg, annotation: Mapping[str, typing.Any]) -> Pose2DMsg:
        """The object's pose with theta turned to its annotated front, the pose itself without one."""
        face = annotation.get("face")
        if face is None:
            return pose
        front = front_angle(face)
        if front is None:
            if obstacle.model.name not in self._warned_faces:
                self._warned_faces.add(obstacle.model.name)
                self._logger.warning(f"Ignoring the face {face!r} of model '{obstacle.model.name}': not one of +x, -x, +y, -y, xy or a legacy angle")
            return pose
        return facing_pose(pose, front)

    def _seat_pose(self, object_pose: Pose, seat: Pose) -> Pose2DMsg:
        """An object-local seat pose in the engine frame."""
        placed = object_pose * seat
        x, y = self._to_engine(placed.position.x, placed.position.y)
        return Pose2DMsg(x=x, y=y, theta=placed.orientation.to_yaw())

    def _seat_poses(self, obstacle: Obstacle, slots: Sequence[AffordanceSlot], bounding_box: Sequence[Sequence[float]] | None) -> tuple[list[Pose2DMsg], list[float], list[tuple[float, float] | None], list[float]]:
        """Seats, the heights of their surfaces above the floor (NaN where unknown, see `seat_height`), how far their slots reach ahead and behind (`seat_reach`) and their standing points (`seat_approach`).

        Scenario seats override the annotation's sit slots, including an empty list. A bad seat costs the seats, not the
        object; bad sit slots cost scenario seats only their heights. Heights add the object's own z (a raised bed) and
        assume it stands upright.
        """
        humansim = obstacle.humansim
        try:
            if "seats" in humansim:
                seats = [Pose.parse(seat) for seat in humansim["seats"]]
                heights = [seat_height(seat, slots) for seat in seats]
                edges: list[tuple[float, float] | None] = [None if (slot := seat_slot(seat, slots)) is None else (seat_reach(seat, slot), seat_reach(seat, slot, behind=True)) for seat in seats]
            else:
                rng = self.node.conf.General.RNG.stream(*seats_key(self._realizer.unprefix(obstacle.sim_path)))
                seats = [slot.pose(rng) for slot in slots]
                heights = [slot_height(slot) for slot in slots]
                edges = [(seat_reach(seat, slot), seat_reach(seat, slot, behind=True)) for seat, slot in zip(seats, slots, strict=True)]
            floor = obstacle.pose.position.z
            approaches = [seat_approach(seat, None if edge is None else edge[0], bounding_box) for seat, edge in zip(seats, edges, strict=True)]
            return [self._seat_pose(obstacle.pose, seat) for seat in seats], [floor + height for height in heights], edges, approaches
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            self._logger.warning(f"Ignoring seats of '{obstacle.sim_path}': {e}")
            return [], [], [], []

    async def _pedestrian_update_loop(self):
        """Spawn an actor for each flow agent a source creates, delete it when a
        sink removes the agent, and push the latest pedestrian set to the simulator.

        Under lag the rate's ticks queue up: they are coalesced into one relay of the latest roster (it reads the newest
        state anyway), counted in `coalesced_ticks`, and the loop yields after each relay, so no step runs a backlog.
        """
        try:
            with self.node.sim_time_rate(self.TICK_RATE) as (done, rate):
                while not done.is_set():
                    await rate.get()
                    dropped = _drain_ticks(rate)
                    self._ticks_coalesced["relay"] += dropped
                    await self._relay_once(1 + dropped)
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self._logger.error(f"Error in pedestrian update loop: {e}\n{traceback.format_exc()}")

    async def _relay_once(self, ticks: int) -> None:
        """One relay of the latest roster, `ticks` rate ticks after the last (a flow agent waits its metadata in ticks)."""
        async with self._agents_lock:
            peds = self._arena_pedestrians
        if not peds.pedestrians:
            return
        removals = self._removals

        states = self._curr_agent_states
        if states is not None and not self._spawns_in_flight:
            current_ids = set(states.agent_id)
            flow_ids = current_ids - self._bridge_agent_ids
            new_ids = flow_ids - self._flow_agent_ids
            gone_ids = self._flow_agent_ids - current_ids

            if new_ids:
                index_by_id = {aid: i for i, aid in enumerate(states.agent_id)}
                to_spawn: list[tuple[int, DynamicObstacle]] = []
                for aid in sorted(new_ids):
                    waited = self._flow_meta_wait.get(aid, 0)
                    if aid not in self._agent_types and waited < self.FLOW_META_TICKS:
                        self._flow_meta_wait[aid] = waited + ticks
                        continue
                    self._flow_meta_wait.pop(aid, None)
                    to_spawn.append((aid, self._make_flow_dynamic_obstacle(states, index_by_id[aid], await self._flow_model(aid))))
                spawnable = await self._ensure_spawnable([obs for _, obs in to_spawn]) if to_spawn else []
                if self._removals != removals:
                    return
                for aid, obs in to_spawn:
                    self._flow_agent_ids.add(aid)
                    self._agent_names[aid] = obs.sim_path
                if spawnable:
                    await self._simulator.pedestrian_spawn(spawnable)

            for aid in self._flow_meta_wait.keys() - current_ids:
                del self._flow_meta_wait[aid]

            if gone_ids:
                to_delete: list[DynamicObstacle] = []
                for aid in sorted(gone_ids):
                    self._flow_agent_ids.discard(aid)
                    self._agent_names.pop(aid, None)
                    to_delete.append(self._runtime_obstacle(name=f"flow_{aid}", pose=Pose(Position(0.0, 0.0))))
                await self._simulator.pedestrian_delete(to_delete)

        if self._removals != removals:
            return
        await self.relay_pedestrian_update(self._named(peds))

    def _named(self, peds: Pedestrians) -> Pedestrians:
        """The roster's pedestrians that go by the name of their simulator body."""
        out = Pedestrians()
        out.header = peds.header
        out.pedestrians = [ped for ped in peds.pedestrians if self._agent_names.get(ped.id) == ped.name]
        return out

    async def _feedback_loop(self):
        """Publish dirty robot and possessed pedestrian poses on world_state topic, step delayed spawns and itineraries."""
        try:
            with self.node.sim_time_rate(self.FEEDBACK_RATE) as (done, rate):
                while not done.is_set():
                    await rate.get()
                    self._publish_world_state()
                    try:
                        await self._step_peds(self._now_s())
                    except Exception as e:
                        self._logger.error(f"ped mechanics step failed: {e!r}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self._logger.error(f"Error in feedback loop: {e}\n{traceback.format_exc()}")

    async def _step_loop(self):
        """One step per engine frame, in sim time the frame's stamp: release the delayed walkers due, advance the itineraries
        on that frame, send the engine inputs held for it, then acknowledge the frame with the robot and possessed poses.

        The engine's next tick waits for the acknowledgement (input_barrier), so all of it lands between the same two ticks
        in every run, however the messages race the lockstep clock.
        """
        try:
            while True:
                await self._frame_ready.wait()
                self._frame_ready.clear()
                frame, stamp_ns = self._curr_agent_states, self._engine_stamp_ns
                if frame is None or stamp_ns is None or stamp_ns <= self._acked_ns:
                    continue
                with self._engine_inputs.step():
                    try:
                        await self._step_peds(self._episode_s(stamp_ns), frame)
                    except Exception as e:
                        self._logger.error(f"ped mechanics step failed: {e!r}")
                    await self._step_mechanisms(stamp_ns, frame)
                    # inputs decided on the clock up to this frame's stamp belong to this step (one decided later may
                    # still be on its way while the clock moves on, it waits for the next step)
                    await self._engine_inputs.flush(stamp_ns + 1)
                if self._robots_visible:
                    await self._robots_at(stamp_ns)
                self._acknowledge(stamp_ns)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self._logger.error(f"Error in step loop: {e}\n{traceback.format_exc()}")

    _ROBOT_TF_WAIT_S = 0.2

    async def _robots_at(self, stamp_ns: int) -> None:
        """Wait (a bounded while) until TF has every robot at the frame's time: the pose sent with the frame is then TF
        there in every run, not the newest sample, which is one flatsim step earlier or later as the messages race."""
        frames = [tracked.tf_frame for tracked in self._robots.values() if tracked.tf_frame]
        if not frames:
            return
        when = rclpy.time.Time(nanoseconds=stamp_ns)
        buffer = self.node.tf_buffer
        deadline = time.monotonic() + self._ROBOT_TF_WAIT_S
        while not all(buffer.can_transform("map", frame, when) for frame in frames) and time.monotonic() < deadline:
            await asyncio.sleep(0.0005)

    def _episode_s(self, stamp_ns: int | None) -> float:
        """Seconds since the episode's first tick, from whole nanoseconds: the same float on every epoch, so a delay or a
        dwell that ends on a tick ends on that tick in every run (sums of absolute sim seconds round either way)."""
        epoch_ns = self._episode_epoch_ns
        if stamp_ns is None or epoch_ns is None or stamp_ns < epoch_ns:
            return 0.0
        return (stamp_ns - epoch_ns) / 1e9

    def drives_mechanisms(self) -> bool:
        """Under the input barrier the step loop runs the world mechanisms once per engine frame."""
        return self._input_barrier

    def set_mechanism_step(self, step: MechanismStep | None) -> None:
        self._mechanism_step = step
        self._mechanism_last_ns = None

    def _frame_discs(self, frame: AgentFrameMsg) -> list[Disc]:
        """Every walker of the frame at its position (map frame), as the mechanisms take them. A source's walker whose
        simulator body is not spawned yet (that waits on its meta, a varying number of frames) goes by the name its body
        will get, so a door sees it from its first tick in every run."""
        n = len(frame.agent_id)
        radii = frame.radius if len(frame.radius) == n else [0.0] * n
        names = self._agent_names
        return [(names.get(agent_id) or self._realizer.prefix(f"flow_{agent_id}"), self._from_engine(x, y), ped_radius(wire_radius(radius))) for agent_id, x, y, radius in zip(frame.agent_id, frame.x, frame.y, radii, strict=True)]

    async def _step_mechanisms(self, stamp_ns: int, frame: AgentFrameMsg) -> None:
        """One mechanism tick at the frame's time on the frame's walkers, then wait until what it changed is with the
        engine (door walls and semantics go out from background tasks, which started inside this step and so send at once)."""
        step = self._mechanism_step
        if step is None:
            return
        # in whole nanoseconds since the episode's first tick: a door that closes in 0.95 s then closes on the same tick
        # whatever the epoch, where the float sums of absolute sim seconds round one tick either way
        last = self._mechanism_last_ns
        step_ns = stamp_ns - last if last is not None and 0 < stamp_ns - last <= 1_000_000_000 else self._engine_dt_ns
        self._mechanism_last_ns = stamp_ns
        now = self._episode_s(stamp_ns) if self._episode_epoch_ns is not None else stamp_ns / 1e9
        await step(now, step_ns / 1e9, self._frame_discs(frame))
        await self._background_delivered(stamp_ns + 1)

    _BACKGROUND_WAIT_S = 2.0

    async def _background_delivered(self, before_ns: int) -> None:
        """Wait (a bounded while) until the semantic changes and mechanism walls queued so far are with the engine, sending the
        calls held for this step meanwhile (a drain that started outside a step has its calls held)."""
        deadline = time.monotonic() + self._BACKGROUND_WAIT_S
        while time.monotonic() < deadline and (getattr(self, "_semantic_draining", False) or getattr(self, "_semantic_backlog", None) or self._mech_walls_syncing or self._mech_walls_desired):
            await self._engine_inputs.flush(before_ns)
            await asyncio.sleep(0.0005)

    def _publish_world_state(self, stamp_ns: int | None = None, always: bool = False):
        """Publish robot and possessed pedestrian poses and velocities as AgentStates on world_state topic, each robot also as `robot_<i>` by spawn order, no robots when they are not visible.

        `stamp_ns` (an engine frame's stamp) and `always` make it the acknowledgement of that frame, sent even when empty.
        """
        robots = self.tracked_robots(stamp_ns) if self._robots_visible else []
        possessed = self.possessed_peds()
        if not robots and not possessed and not always:
            return
        msg = AgentStatesMsg()
        if stamp_ns is None:
            msg.header.stamp = self.node.sim_time.to_msg()
        else:
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
        msg.header.frame_id = FrameNamespace(self._realizer.get_config().prefix).tf("map")
        named = [(tracked.robot.name, tracked) for tracked in robots]
        own_names = {name for name, _ in named}
        named += [(alias, tracked) for i, tracked in enumerate(robots) if (alias := f"robot_{i}") not in own_names]
        for name, tracked in named:
            a = AgentStateMsg()
            a.agent_id = stable_int(tracked.robot.name) & 0x7FFFFFFF
            a.name = name
            a.pose = self._engine_pose(tracked.pose)
            a.velocity.x, a.velocity.y = tracked.velocity
            if stamp_ns is not None:
                _quantize(a)
            a.radius = tracked.radius
            msg.agents.append(a)  # pyright: ignore[reportAttributeAccessIssue]
        ids = self._agent_ids()
        for name, ped in possessed.items():
            a = AgentStateMsg()
            aid = self._agent_id(name, ids)
            a.agent_id = aid if aid is not None else stable_int(name) & 0x7FFFFFFF
            a.name = name
            a.pose = self._engine_pose(Pose.from_msg(ped.pose))
            a.velocity = ped.twist.linear
            a.radius = 0.35
            msg.agents.append(a)  # pyright: ignore[reportAttributeAccessIssue]
        self._world_state_pub.publish(msg)

    def _agent_states_to_pedestrians(self, msg: AgentFrameMsg) -> Pedestrians:
        """One Pedestrian per engine agent, in the frame's order.

        Runs for every render (50 Hz and on every engine frame) over the whole crowd: the per-ped body holds only what differs
        per ped, the lookups and the env offset are bound once, and each message starts as a copy of a default one
        (`_blank_pedestrian`), not through the generated constructor.
        """
        peds = Pedestrians()
        peds.header.stamp = msg.header.stamp
        peds.header.frame_id = "map"
        gestures_by_id = self._agent_gestures
        supports: dict[int, Support] = {}
        self._supports = supports
        n = len(msg.agent_id)
        gait_phase = msg.gait_phase if len(msg.gait_phase) == n else [0.0] * n
        gait_cadence = msg.gait_cadence if len(msg.gait_cadence) == n else [0.0] * n
        interaction_ids = msg.interaction_id if len(msg.interaction_id) == n else [-1] * n
        interaction_types = msg.interaction_type if len(msg.interaction_type) == n else [0] * n
        radii = msg.radius if len(msg.radius) == n else [0.0] * n
        cfg = self._realizer.get_config()
        ox, oy = cfg.x, cfg.y
        names, types, type_paths, seat_holds = self._agent_names, self._agent_types, self._agent_type_paths, self._seat_holds
        sin, cos, blank = math.sin, math.cos, _blank_pedestrian
        out: list[Pedestrian] = []
        for agent_id, ex, ey, yaw, vx, vy, animation_state, phase, cadence, interaction_id, interaction_type, radius in zip(msg.agent_id, msg.x, msg.y, msg.theta, msg.vx, msg.vy, msg.animation_state, gait_phase, gait_cadence, interaction_ids, interaction_types, radii, strict=True):
            ped = blank()
            ped.id = agent_id
            ped.name = names.get(agent_id, str(agent_id))
            ped.gait_phase = float(phase)
            ped.gait_cadence = float(cadence)
            ped.radius = float(radius)
            agent_type = types.get(agent_id, "")
            ped.agent_type = type_paths.get(agent_type, agent_type)

            # `_from_engine`, the env offset read once per render
            x, y = float(ex + ox), float(ey + oy)

            gestures: list[GestureMsg] = []
            owned = gestures_by_id.get(agent_id)
            if owned:
                gestures = [GestureMsg(slot=g.slot, at=Point(x=float(g.at.x + ox), y=float(g.at.y + oy), z=g.at.z), clip=g.clip, hand=g.hand, render_pose_override=g.render_pose_override) for g in owned]
                # contact kinds (hug, handshake) draw on the formation slot, physics stays put
                override = next((g for g in gestures if g.slot == "body" and g.render_pose_override), None)
                if override is not None:
                    x, y = override.at.x, override.at.y

            # into the message's own (default) pose and twist: the same values, five fewer messages per ped and render
            pose = ped.pose
            position, orientation, linear = pose.position, pose.orientation, ped.twist.linear
            position.x, position.y = x, y
            orientation.z, orientation.w = sin(yaw / 2.0), cos(yaw / 2.0)
            linear.x, linear.y = vx, vy

            ped.animation_state = animation_state
            ped.gestures = gestures
            ped.interaction_id = int(interaction_id)
            ped.interaction_type = int(interaction_type)
            if agent_id in seat_holds and (support := self._parked_support(agent_id, ex, ey)) is not None:
                supports[agent_id] = support

            out.append(ped)
        peds.pedestrians = out
        return peds

    def _polygon_to_shape_msg(self, polygon: Sequence[Position], centroid: tuple[float, float] | None = None) -> ShapeMsg:
        """Convert a polygon (list of Position) to a Shape msg with POLYGON type.

        Vertices are stored relative to *centroid* (the pose sent alongside
        the shape), because the arena_humansim manager and visualisation
        interpret shape vertices as local offsets from the pose.
        """
        cx, cy = centroid if centroid is not None else self._polygon_centroid(polygon)
        shape = ShapeMsg()
        shape.type = ShapeMsg.POLYGON  # = 2
        shape.vertices = [Point32(x=float(p.x - cx), y=float(p.y - cy), z=0.0) for p in polygon]
        return shape

    def _polygon_centroid(self, polygon: Sequence[Position]) -> tuple[float, float]:
        """The point a region is sent around (`use_points.region_point`).

        arena_humansim takes the pose as the region's goal. A walker bound for a sink heads for the sink's pose and is
        removed only while that waypoint lies inside the sink's polygon, so a sink posed outside its own polygon (the mean of
        a concave region's vertices, e.g. a square cut to the floor along a wall) never removes anyone.
        """
        return use_points.region_point([(p.x, p.y) for p in polygon])

    async def check_scenario(self, view: WorldView, world: World, scenario: Scenario, scenario_dir: Path, origins: Mapping[str, tuple[float, float]]) -> None:
        """Raise ScenarioCheckError listing what of `scenario` the crowd cannot reach (`use_points.check`), unless `human.check` is
        off; models that do not resolve only warn, once per model, under `human.check.models:=warn`."""
        if not self.node.conf.Human.CHECK.value:
            return
        findings = await asyncio.to_thread(use_points.check, view, world, scenario, scenario_dir=scenario_dir, origins=origins, stand=seat_stand)
        if self.node.conf.Human.CHECK_MODELS.value == "warn":
            models = [f for f in findings if f.point == "model" and f.why not in self._warned_models]
            self._warned_models.update(f.why for f in models)
            if models:
                self._logger.warning(f"scenario {scenario_dir.name!r} of world {view.path.name!r} (human.check.models:=warn): {use_points.describe(models)}")
            findings = [f for f in findings if f.point != "model"]
        if detours := [f for f in findings if f.detour]:
            self._logger.warning(f"scenario {scenario_dir.name!r} of world {view.path.name!r}: walkers may take detours, outside the building too: {use_points.describe(detours)}")
        if findings := use_points.blocking(findings):
            raise ScenarioCheckError(f"scenario {scenario_dir.name!r} of world {view.path.name!r}: {use_points.describe(findings)}. Fix them, or launch with human.check:=false (human.check.models:=warn lets models that do not resolve pass)")

    async def _add_regions_impl(self, regions: Sequence[Region]) -> bool:
        """Add the sinks, then the other regions, one at a time in scenario order, the engine registering its sources (and numbering their agents) in that order.

        arena_humansim's services keep the rmw default request queue (KEEP_LAST, depth 10) and one executor: of more requests
        waiting out a tick it drops the oldest unanswered, so the regions are not sent all at once.

        Raises:
            RegionSetupError: at the first region arena_humansim did not add.
        """
        ordered = [r for r in regions if r.type == "sink"] + [r for r in regions if r.type != "sink"]
        for added, region in enumerate(ordered):
            if not await self._add_region_single(region):
                raise RegionSetupError(f"arena_humansim did not add region {region.name!r} ({added} of {len(ordered)} added)")
        return True

    async def _add_region_single(self, region: Region) -> bool:
        if region.type == "source":
            return await self._add_source_region(region)
        elif region.type == "sink":
            return await self._add_sink_region(region)
        else:
            self._logger.error(f"Unknown region type: {region.type}")
            return False

    async def _add_source_region(self, region: Region) -> bool:
        request = AddSource.Request()
        src_msg = SourceConfigMsg()
        src_msg.name = region.name
        centroid = self._polygon_centroid(region.polygon)
        cx, cy = self._to_engine(*centroid)
        src_msg.pose = Pose2DMsg(x=cx, y=cy, theta=0.0)
        src_msg.shape = self._polygon_to_shape_msg(region.polygon, centroid)

        cfg = region.config
        for kf in cfg.get("rate_profile", []):
            src_msg.rate_profile.append(RateKeyframeMsg(t=kf.get("t", 0.0), rate=kf.get("rate", 0.0)))  # pyright: ignore[reportAttributeAccessIssue]
        src_msg.max_concurrent = cfg.get("max_concurrent", -1)
        src_msg.max_total = cfg.get("max_total", -1)

        tmpl = flow_agent_template(cfg.get("agent", {}), region.included_from)
        self._remember_agent_type_path(tmpl.agent_type)
        src_msg.agent = tmpl
        lane = lane_msg_from_config(region.name, cfg)
        if lane is not None:
            src_msg.lane = lane

        request.source = src_msg
        return await self._region_call(self._add_source_client, request, f"AddSource {region.name!r}")

    async def _add_sink_region(self, region: Region) -> bool:
        request = AddSink.Request()
        sink_msg = SinkConfigMsg()
        sink_msg.name = region.name
        centroid = self._polygon_centroid(region.polygon)
        cx, cy = self._to_engine(*centroid)
        sink_msg.pose = Pose2DMsg(x=cx, y=cy, theta=0.0)
        sink_msg.shape = self._polygon_to_shape_msg(region.polygon, centroid)

        cfg = region.config
        sink_msg.absorption_radius = cfg.get("absorption_radius", 0.5)
        sink_msg.capacity = cfg.get("capacity", -1)

        request.sink = sink_msg
        return await self._region_call(self._add_sink_client, request, f"AddSink {region.name!r}")

    async def _region_call(self, client: ClientWrapper, request: object, what: str) -> bool:
        """Whether arena_humansim took one region call, sent again in place up to REGION_CALL_ATTEMPTS times in all while it times out."""
        for attempt in range(1, REGION_CALL_ATTEMPTS + 1):
            try:
                response = await client.call_timeout(request)
            except Exception as e:
                self._logger.error(f"{what} call failed: {e}")
                return False
            if response is None:
                if attempt < REGION_CALL_ATTEMPTS:
                    self._logger.warning(f"{what} timed out (attempt {attempt} of {REGION_CALL_ATTEMPTS}), sending it again")
                continue
            if not response.success:
                self._logger.error(f"{what} failed: {response.message}")
                return False
            return True
        self._logger.error(f"{what} timed out {REGION_CALL_ATTEMPTS} times")
        return False

    async def _remove_regions_impl(self, regions: Sequence[Region]) -> bool:
        """Clear every source and every sink of the engine, one call each (an empty name clears all), when there are regions to remove.

        The answer comes after the engine cleared them, so a next episode starts from none of the last one's regions.

        Raises:
            RegionSetupError: arena_humansim did not confirm a clear.
        """
        if not regions:
            return True
        if not await self._region_call(self._remove_source_client, RemoveSource.Request(name=""), "RemoveSource (all)"):
            raise RegionSetupError(f"arena_humansim did not clear its sources ({len(regions)} regions to remove)")
        if not await self._region_call(self._remove_sink_client, RemoveSink.Request(name=""), "RemoveSink (all)"):
            raise RegionSetupError(f"arena_humansim did not clear its sinks ({len(regions)} regions to remove)")
        return True

    async def _spawn_obstacles_impl(self, obstacles: Sequence[Obstacle]) -> Sequence[Obstacle | None]:
        """Send obstacle configs (pose + bounding box + metadata) to arena_humansim.

        Each obstacle is also registered as a WorldObject with optional overrides
        (capacity / satisfies / interaction_radius / formation / type) read from
        ``obstacle.humansim``.
        """
        if not obstacles:
            return obstacles

        # Resolve all asset paths concurrently so the NetResolver can batch them
        resolved_paths = await asyncio.gather(
            *(obstacle.model.resolve_path() for obstacle in obstacles),
            return_exceptions=True,
        )

        obstacles_request = AddObstacles.Request()
        world_objects_request = AddWorldObjects.Request()
        for obstacle, resolved in zip(obstacles, resolved_paths, strict=False):
            try:
                pose = self._engine_pose(obstacle.pose)

                obstacle_type = ""
                raw_slots: list = []
                bounding_box = None
                annotation: dict = {}
                try:
                    if obstacle.target_only:
                        # no model: a world object with its demand, no obstacle
                        raise _TargetOnly
                    if isinstance(resolved, BaseException):
                        raise resolved
                    with open(resolved / "annotation.yaml") as f:
                        annotation = yaml.safe_load(f.read()) or {}
                    raw_slots = list((annotation.get("affordances") or {}).get("sit") or [])
                    bounding_box = annotation["bounding_box"]
                    (x_min, x_max), (y_min, y_max), (z_min, z_max) = bounding_box
                    obstacle_type = annotation.get("name", "") or annotation.get("desc", "")
                    msg = ObstacleConfigMsg()
                    msg.name = obstacle.sim_path
                    msg.pose = pose
                    msg.bb_x_min = float(x_min)
                    msg.bb_x_max = float(x_max)
                    msg.bb_y_min = float(y_min)
                    msg.bb_y_max = float(y_max)
                    msg.bb_z_min = float(z_min)
                    msg.bb_z_max = float(z_max)
                    msg.interaction_types = [str(h) for h in annotation.get("hoi", [])]
                    msg.obstacle_type = obstacle_type
                    obstacles_request.obstacles.append(msg)  # pyright: ignore[reportAttributeAccessIssue]
                except _TargetOnly:
                    pass
                except Exception as e:
                    self._logger.warning(f"Failed to build obstacle bbox for '{obstacle.sim_path}': {e}")

                try:
                    slots = placed_slots({AffordanceKind.SIT: raw_slots})
                except (TypeError, ValueError) as e:
                    self._logger.warning(f"Ignoring the sit slots of '{obstacle.sim_path}': {e}")
                    slots = []
                humansim = obstacle.humansim
                info = WorldObjectInfoMsg()
                info.object_id = obstacle.sim_path
                info.type = str(humansim.get("type", obstacle_type))
                info.pose = self._queue_pose(obstacle, pose, annotation)
                info.capacity = seat_capacity(humansim, slots)
                satisfies: dict = humansim.get("satisfies") or {}
                info.satisfies_keys = list(satisfies.keys())
                info.satisfies_values = [float(v) for v in satisfies.values()]
                info.seats, heights, edges, info.seat_approach = self._seat_poses(obstacle, slots, bounding_box)
                self._seats[obstacle.sim_path] = [Seat(x=seat.x, y=seat.y, height=height, front=None if edge is None else edge[0], back=None if edge is None else edge[1]) for seat, height, edge in zip(info.seats, heights, edges, strict=True)]
                if "seats" not in humansim and slots and len(info.seats) == len(slots):
                    info.seat_conflict_offset, info.seat_conflicts = conflict_offsets(slots)
                    self._seat_slots[obstacle.sim_path] = slots
                else:
                    self._seat_slots.pop(obstacle.sim_path, None)
                interaction_radius = humansim.get("interaction_radius")
                if interaction_radius is None and info.seats and bounding_box is not None:
                    interaction_radius = reach_radius(bounding_box)
                info.interaction_radius = float(interaction_radius) if interaction_radius is not None else 0.0
                formation: dict = humansim.get("formation") or {}
                formation_type = formation.get("type", "")
                if formation_type:
                    formation_params: dict = formation.get("params") or {}
                    info.formation_type = str(formation_type)
                    info.formation_param_keys = list(formation_params.keys())
                    info.formation_param_values = [float(v) for v in formation_params.values()]
                world_objects_request.objects.append(info)  # pyright: ignore[reportAttributeAccessIssue]
            except Exception as e:
                self._logger.warning(f"Failed to build world object for '{obstacle.sim_path}': {e}")

        if obstacles_request.obstacles:
            try:
                response = await self._add_obstacles_client.call_timeout(obstacles_request)
                if response is None:
                    self._logger.error("AddObstacles timed out")
                elif response.success:
                    self._logger.info(response.message)
                else:
                    self._logger.error(f"AddObstacles failed: {response.message}")
            except Exception as e:
                self._logger.error(f"AddObstacles call failed: {e}")

        if world_objects_request.objects:
            try:
                response = await self._add_world_objects_client.call_timeout(world_objects_request)
                if response is None:
                    self._logger.error("AddWorldObjects timed out")
                elif not response.success:
                    self._logger.error(f"AddWorldObjects failed: {response.message}")
            except Exception as e:
                self._logger.error(f"AddWorldObjects call failed: {e}")

        return obstacles

    async def _spawn_dynamic_obstacles_impl(self, obstacles: Sequence[DynamicObstacle]) -> Sequence[DynamicObstacle | None]:
        """Forward dynamic obstacles to arena_humansim AgentManager via SpawnAgents."""
        if not obstacles:
            return obstacles

        request = SpawnAgents.Request()
        immediate: list[tuple[DynamicObstacle, ItineraryDriver | None, dict[str, str]]] = []
        now = self._episode_s(self._engine_stamp_ns) if self._input_barrier else self._now_s()
        for obstacle in obstacles:
            try:
                mechanics = PedMechanics.from_dynamic_obstacle(obstacle)
            except ValueError as e:
                self._logger.error(f"ignoring spawn_delay/semantic_alias/itinerary: {e}")
                mechanics = PedMechanics()
            agent_msg = AgentStateMsg()
            if mechanics.spawn_delay > 0.0:
                agent_msg.agent_id = self._next_deferred_id
                self._next_deferred_id += 1
                self._bridge_agent_ids.add(agent_msg.agent_id)
                self._agent_names[agent_msg.agent_id] = obstacle.sim_path
            agent_msg.name = obstacle.sim_path

            agent_msg.pose = self._engine_pose(obstacle.pose)
            agent_msg.velocity = Vector3(x=0.0, y=0.0, z=0.0)

            parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(obstacle)
            params = parsed.sample_params(self.node.conf.General.RNG.stream(*walker_key(self._realizer.unprefix(obstacle.sim_path)))) if parsed is not None else None

            if parsed is not None and params is not None:
                agent_msg.desired_velocity = params.desired_velocity
                agent_msg.radius = params.agent_radius
                agent_msg.vision_range = params.perception.vision_range
                agent_msg.vision_fov = params.perception.vision_fov
                lp = params.local_planner_params
                agent_msg.relaxation_time = lp.get("relaxation_time", 0.0)
                agent_msg.repulsion_strength = lp.get("repulsion_strength", 0.0)
                agent_msg.repulsion_range = lp.get("repulsion_range", 0.0)
                agent_msg.agent_type = parsed.agent_type
                agent_msg.handedness = params.handedness
                self._remember_agent_type_path(parsed.agent_type)
            else:
                agent_msg.desired_velocity = float(obstacle.velocity)
                agent_msg.radius = 0.35
                agent_msg.vision_range = 0.0
                agent_msg.vision_fov = 0.0
                agent_msg.relaxation_time = 0.0
                agent_msg.repulsion_strength = 0.0
                agent_msg.repulsion_range = 0.0
                agent_msg.agent_type = ""
                agent_msg.handedness = ""

            wp_msg = WaypointsMsg()
            wp_msg.mode = parsed.waypoint_mode if parsed is not None else WaypointsMsg.MODE_REPEAT
            points = [self._to_engine(wp.x, wp.y) for wp in obstacle.waypoints]
            stops = mechanics.stops(points)
            if mechanics.itinerary and stops is None and len(mechanics.itinerary) != len(points):
                self._logger.warning(f"{obstacle.name}: itinerary does not match its {len(points)} waypoints, ignoring dwell/rides")
            driver: ItineraryDriver | None = None
            if stops is not None:
                mode = obstacle.waypoint_mode
                driver = ItineraryDriver(stops, mode)
                points = driver.start()
                wp_msg.mode = WaypointsMsg.MODE_ONCE
            for wx, wy in points:
                wp_msg.points.append(WaypointMsg(pose=Pose2DMsg(x=wx, y=wy, theta=0.0)))  # pyright: ignore[reportAttributeAccessIssue]
            agent_msg.waypoints = wp_msg
            if mechanics.spawn_delay > 0.0:
                if driver is not None:
                    self._itineraries[agent_msg.agent_id] = driver
                if self._clock_on_request and not self._clock_started:
                    self._deferred_unanchored.append((mechanics.spawn_delay, agent_msg, mechanics.semantic_alias))
                else:
                    self._deferred_spawns.append((now + mechanics.spawn_delay, agent_msg, mechanics.semantic_alias))
                continue
            immediate.append((obstacle, driver, mechanics.semantic_alias))
            request.agents.append(agent_msg)  # pyright: ignore[reportAttributeAccessIssue]

        if not request.agents:
            return obstacles
        self._spawns_in_flight += 1
        try:
            response = await self._spawn_client.call_timeout(request)
            if response is None:
                self._logger.error("SpawnAgents timed out")
                return [None] * len(obstacles)
            if response.success:
                aliases: dict[int, dict[str, str]] = {}
                for agent_id, (obstacle, driver, alias) in zip(response.spawned_ids, immediate, strict=True):
                    self._bridge_agent_ids.add(agent_id)
                    self._agent_names[agent_id] = obstacle.sim_path
                    if driver is not None:
                        self._itineraries[agent_id] = driver
                    if alias:
                        aliases[agent_id] = alias
                self._logger.info(f"Spawned {len(response.spawned_ids)} agents")
                await self._bind_aliases(aliases)
                return obstacles
            else:
                self._logger.error(f"SpawnAgents failed: {response.message}")
                return [None] * len(obstacles)
        except Exception as e:
            self._logger.error(f"SpawnAgents call failed: {e}")
            return [None] * len(obstacles)
        finally:
            self._spawns_in_flight -= 1

    def _agent_ids(self) -> dict[str, int]:
        """Engine id of every spawned agent by ``sim_path``."""
        return {name: aid for aid, name in self._agent_names.items()}

    def _agent_id(self, agent: str, ids: Mapping[str, int] | None = None) -> int | None:
        """Engine id of a spawned agent by name or ``sim_path``, looked up in `ids` (an `_agent_ids()` result) when given."""
        known = self._known_obstacles.get(agent)
        sim_path = known.obstacle.sim_path if known is not None else agent
        return (self._agent_ids() if ids is None else ids).get(sim_path)

    async def notify_stimulus(self, agent: int | str, stimulus: str, intensity: float) -> bool:
        if isinstance(agent, str):
            agent_id = self._agent_id(agent)
            if agent_id is None:
                self._logger.warning(f"NotifyStimulus: {agent!r} is not a known agent")
                return False
            agent = agent_id
        request = NotifyStimulus.Request()
        request.agent_id = agent
        request.stimulus = stimulus
        request.intensity = intensity
        try:
            response = await self._notify_stimulus_client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"NotifyStimulus call failed: {e}")
            return False
        if response is None:
            self._logger.error("NotifyStimulus timed out")
            return False
        if not response.success:
            self._logger.error(f"NotifyStimulus failed: {response.message}")
        return bool(response.success)

    def stimuli_taken(self, obstacle: DynamicObstacle) -> tuple[str, frozenset[str]] | None:
        parsed = ArenaHumanDynamicObstacle.from_dynamic_obstacle(obstacle)
        definition = agent_type_def(parsed.agent_type) if parsed is not None else None
        if parsed is None or definition is None:
            return None
        return parsed.agent_type, agent_type_stimuli(definition)

    def _on_ped_moved(self, name: str, pose: PoseMsg) -> None:
        self._ped_orientations[name] = pose.orientation
        self._in_background(self._teleport_moved(name, pose.position.x, pose.position.y))

    async def _teleport_moved(self, name: str, x: float, y: float) -> None:
        await self.pedestrian_teleport({name: (x, y)})

    async def pedestrian_teleport(self, destinations: Mapping[str, tuple[float, float]]) -> bool:
        """Teleport pedestrians by published name to (x, y) in the engine, keeping their facing."""
        if not destinations:
            return True
        agent_ids = {name: agent_id for agent_id, name in self._agent_names.items()}
        request = TeleportAgents.Request()
        unknown: list[str] = []
        for name, (x, y) in destinations.items():
            agent_id = agent_ids.get(name, int(name) if name.isdigit() else None)
            if agent_id is None:
                unknown.append(name)
                continue
            orientation = self._ped_orientations.get(name)
            ex, ey = self._to_engine(x, y)
            request.agent_id.append(agent_id)  # pyright: ignore[reportAttributeAccessIssue]
            request.pose.append(Pose2DMsg(x=ex, y=ey, theta=Orientation.from_msg(orientation).to_yaw() if orientation is not None else 0.0))  # pyright: ignore[reportAttributeAccessIssue]
        if unknown:
            self._logger.error(f"TeleportAgents: no engine agent for {unknown}")
        if not request.agent_id:
            return False
        try:
            response = await self._teleport_agents_client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"TeleportAgents call failed: {e}")
            return False
        if response is None:
            self._logger.error("TeleportAgents timed out")
            return False
        if not response.success:
            self._logger.error(f"TeleportAgents failed: {response.message}")
            return False
        now = self.node.sim_time
        stamp = now.sec * int(1e9) + now.nanosec
        for agent_id in request.agent_id:
            self._teleport_stamps[agent_id] = stamp
        for agent_id in request.agent_id:
            driver = self._itineraries.get(agent_id)
            if driver is not None:
                step = driver.on_teleport()
                if step.waypoints is not None:
                    await self._send_leg(agent_id, step.waypoints)
            await self.notify_stimulus(agent_id, STIMULUS_TELEPORTED, 1.0)
        return not unknown

    def _zone_msg(self, elevator: Elevator) -> TeleportZoneMsg:
        """A realized cabin as a teleport zone in the engine frame, riders waiting clear of the door threshold and holding inside facing the door, clear of the band where a body blocks the closing door, teleported by Arena only."""
        doorway = elevator_doorway_pose(elevator, standoff=PED_RADIUS / 2.0)
        queue = elevator_doorway_pose(elevator, standoff=CABIN_DOOR_THRESHOLD + PED_RADIUS)
        facing_in = doorway.orientation.to_yaw()
        cx, cy = self._to_engine(elevator.position.x, elevator.position.y)
        dx, dy = self._to_engine(doorway.position.x, doorway.position.y)
        qx, qy = self._to_engine(queue.position.x, queue.position.y)
        reach = math.hypot(doorway.position.x - elevator.position.x, doorway.position.y - elevator.position.y)
        ox, oy = (doorway.position.x - elevator.position.x) / reach, (doorway.position.y - elevator.position.y) / reach
        band = CABIN_DOOR_INSET + CABIN_DOOR_WIDTH / 2.0 + PED_RADIUS
        footprint = []
        for corner in elevator.cabin_corners():
            inset = band if (corner.x - elevator.position.x) * ox + (corner.y - elevator.position.y) * oy > 0.0 else 0.0
            x, y = self._to_engine(corner.x - ox * inset, corner.y - oy * inset)
            footprint.append(Point32(x=x, y=y, z=0.0))
        return TeleportZoneMsg(
            name=elevator.name,
            destinations=list(elevator.destinations),
            entry=Pose2DMsg(x=dx, y=dy, theta=facing_in),
            wait=Pose2DMsg(x=qx, y=qy, theta=facing_in),
            hold=Pose2DMsg(x=cx, y=cy, theta=math.remainder(facing_in + math.pi, math.tau)),
            footprint=footprint,
            open=False,
            delay=-1.0,
        )

    def _stair_zone_msg(self, stair: Stairs) -> TeleportZoneMsg:
        """A realized stair half as a self-teleporting zone in the engine frame, walked from the mouth to the seam, the belt running towards the seam on a boarding escalator half and away from it on an exit half, still and the boarding half closed while the escalator is stopped."""
        zone = stair.teleport_zone({other.name for other in self._known_stairs}, running=self._stair_runs(stair))

        def pose(p: tuple[float, float, float]) -> Pose2DMsg:
            x, y = self._to_engine(p[0], p[1])
            return Pose2DMsg(x=x, y=y, theta=p[2])

        footprint = [Point32(x=x, y=y, z=0.0) for x, y in (self._to_engine(cx, cy) for cx, cy in zone.footprint)]
        return TeleportZoneMsg(name=zone.name, destinations=list(zone.destinations), entry=pose(zone.entry), wait=pose(zone.wait), hold=pose(zone.hold), footprint=footprint, open=zone.open, delay=zone.delay, kind=zone.kind, belt=zone.belt)

    def _scenario_zone_msg(self, zone: TeleportZone) -> TeleportZoneMsg:
        """A scenario teleport zone (realized) in the engine frame."""

        def pose(p: tuple[float, float, float]) -> Pose2DMsg:
            x, y = self._to_engine(p[0], p[1])
            return Pose2DMsg(x=x, y=y, theta=p[2])

        return TeleportZoneMsg(
            name=zone.name,
            destinations=list(zone.destinations),
            entry=pose(zone.entry),
            wait=pose(zone.wait),
            hold=pose(zone.hold),
            footprint=[Point32(x=x, y=y, z=0.0) for x, y in (self._to_engine(px, py) for px, py in zone.footprint)],
            open=zone.open,
            delay=zone.delay,
            kind=zone.kind,
            belt=zone.belt,
        )

    async def _set_elevators_impl(self, elevators: Sequence[Elevator]) -> bool:
        request = SetTeleportZones.Request(zones=[self._zone_msg(elevator) for elevator in elevators] + [self._stair_zone_msg(stair) for stair in self._known_stairs if stair.kind != 'ramp'] + [self._scenario_zone_msg(zone) for zone in self._scenario_zones])
        try:
            response = await self._set_teleport_zones_client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"SetTeleportZones call failed: {e}")
            return False
        if response is None:
            self._logger.error("SetTeleportZones timed out")
            return False
        if not response.success:
            self._logger.error(f"SetTeleportZones failed: {response.message}")
        return response.success

    async def _set_elevator_doors_impl(self, doors: Mapping[str, bool]) -> bool:
        request = SetZoneAccess.Request(name=list(doors), open=list(doors.values()))
        try:
            response = await self._set_zone_access_client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"SetZoneAccess call failed: {e}")
            return False
        if response is None:
            self._logger.error("SetZoneAccess timed out")
            return False
        if not response.success:
            self._logger.error(f"SetZoneAccess failed: {response.message}")
        return response.success

    async def _remove_obstacles_impl(self, obstacles: Sequence[Obstacle]) -> bool:
        """Remove static obstacles and their world objects from arena_humansim, which keys both by sim_path."""
        if not obstacles:
            return True
        names_list = [obstacle.sim_path for obstacle in obstacles]
        ok = True
        try:
            request = RemoveObstacles.Request()
            request.names = names_list
            response = await self._remove_obstacles_client.call_timeout(request)
            if response is None:
                self._logger.error("RemoveObstacles timed out")
                ok = False
            elif not response.success:
                self._logger.error(f"RemoveObstacles failed: {response.message}")
                ok = False
        except Exception as e:
            self._logger.warning(f"RemoveObstacles call failed: {e}")
            ok = False

        try:
            wo_request = RemoveWorldObjects.Request()
            wo_request.object_ids = names_list
            wo_response = await self._remove_world_objects_client.call_timeout(wo_request)
            if wo_response is None:
                self._logger.error("RemoveWorldObjects timed out")
                ok = False
            elif not wo_response.success:
                self._logger.error(f"RemoveWorldObjects failed: {wo_response.message}")
                ok = False
        except Exception as e:
            self._logger.warning(f"RemoveWorldObjects call failed: {e}")
            ok = False

        return ok

    async def _seed_engine(self) -> None:
        """Hand the engine a seed from this episode's RNG."""
        seed = int(self.node.conf.General.RNG.stream("humansim", "engine").integers(2**63 - 1))
        request = SetParametersAtomically.Request(parameters=[Parameter("seed", value=seed).to_parameter_msg()])
        response = await self._set_params_client.call_timeout(request)
        if response is None or not response.result.successful:
            reason = response.result.reason if response is not None else "timeout"
            self._logger.warning(f"arena_humansim kept its seed, the crowd will not follow the episode seed: {reason}")

    async def _remove_pedestrians_impl(self) -> bool:
        """Remove all dynamic agents from arena_humansim and the simulator bodies of its flow agents."""
        request = RemoveAgents.Request()
        request.agent_ids = []  # empty = remove all

        try:
            await self._seed_engine()
            response = await self._remove_client.call_timeout(request)
            self._removals += 1
            now = self.node.sim_time
            removed_at_ns = now.sec * 1_000_000_000 + now.nanosec
            self._removed_at_ns = removed_at_ns
            flow = [self._runtime_obstacle(name=f"flow_{aid}", pose=Pose(Position(0.0, 0.0))) for aid in sorted(self._flow_agent_ids)]
            self._next_deferred_id = _DEFERRED_ID_BASE
            self._deferred_spawns.clear()
            self._deferred_unanchored.clear()
            self._clock_started = False
            self._acked_ns = removed_at_ns
            self._itineraries.clear()
            self._semantic_aliases.clear()
            self._bridge_agent_ids.clear()
            self._flow_agent_ids.clear()
            self._flow_meta_wait.clear()
            self._tagged_models.clear()
            self._agent_names.clear()
            self._teleport_stamps.clear()
            self._ped_model_uris.clear()
            self._older_agent_states = None
            self._prev_agent_states = None
            self._curr_agent_states = None
            self._frame_history = ()
            self._agent_gestures = {}
            self._agent_types = {}
            self._agent_sources = {}
            self._seat_violation_reported = False
            self._apply_interactions({}, {})
            self._arena_pedestrians = Pedestrians()
            self._arena_pedestrians.header.frame_id = "map"
            if flow:
                try:
                    await self._simulator.pedestrian_delete(flow)
                except Exception as e:
                    self._logger.error(f"deleting the simulator bodies of {len(flow)} removed walkers failed: {e}")
            await self._publish_interpolated()
            if response is None:
                self._logger.error("RemoveAgents timed out")
                return False
            if response.success:
                self._logger.info(response.message)
                return True
            else:
                self._logger.error(f"RemoveAgents failed: {response.message}")
                return False
        except Exception as e:
            self._logger.error(f"RemoveAgents call failed: {e}")
            return False

    async def _set_tactile_paths_impl(self, segments: Sequence[tuple[str, Segment]]) -> bool:
        client: ClientWrapper | None = getattr(self, "_set_tactile_paths_client", None)
        if client is None or SetTactilePaths is None:
            return True
        raw_client: typing.Any = getattr(client, "client", None)
        if raw_client is not None and not raw_client.service_is_ready():
            wait_s = 0.5 if segments else 0.05
            ready = await self.node.wait_for_service_async(raw_client, timeout=wait_s, interval=0.05)
            if not ready:
                if segments:
                    self._logger.warning("SetTactilePaths service is not advertised by arena_humansim; skipping tactile guide paths")
                return True
        request = SetTactilePaths.Request()
        for seg_name, (start, end) in segments:
            sx, sy = self._to_engine(*start)
            ex, ey = self._to_engine(*end)
            request.names.append(seg_name)  # pyright: ignore[reportAttributeAccessIssue]
            request.starts.append(Point32(x=sx, y=sy, z=0.0))  # pyright: ignore[reportAttributeAccessIssue]
            request.ends.append(Point32(x=ex, y=ey, z=0.0))  # pyright: ignore[reportAttributeAccessIssue]
        try:
            response = await client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"SetTactilePaths call failed: {e}")
            return False
        if response is None:
            self._logger.error("SetTactilePaths timed out")
            return False
        if not response.success:
            self._logger.error(f"SetTactilePaths failed: {response.message}")
            return False
        return True

    async def _spawn_walls_impl(self, walls: Mapping[str, Wall]) -> bool:
        return await self._add_walls(walls)

    async def _spawn_doors_impl(self, doors: Mapping[str, Door]) -> bool:
        objects = [self._door_object(door) for door in doors.values()]
        await self._remove_world_objects([obj.object_id for obj in objects])
        for door, obj in zip(doors.values(), objects, strict=True):
            self._mech_objects[f"door_object:{door.name}"] = [obj.object_id]
        return await self._add_world_objects(objects)

    async def _remove_walls_impl(self, names: Sequence[str]) -> bool:
        return await self._remove_walls(names)

    async def _remove_doors_impl(self, names: Sequence[str]) -> bool:
        ids = [oid for name in names for oid in self._mech_objects.pop(f"door_object:{name}", [])]
        return await self._remove_world_objects(ids)

    async def _add_walls(self, walls: Mapping[str, Wall]) -> bool:
        """Send wall/door segments to arena_humansim via AddWalls."""
        if not walls:
            return True

        request = AddWalls.Request()
        for name, wall in walls.items():
            pieces = await _footprint(wall)
            names = [name] if len(pieces) == 1 else [f"{name}/{index}" for index in range(len(pieces))]
            self._wall_pieces[name] = names
            for piece_name, (start, end) in zip(names, pieces, strict=True):
                request.names.append(piece_name)  # pyright: ignore[reportAttributeAccessIssue]
                sx, sy = self._to_engine(*start)
                ex, ey = self._to_engine(*end)
                request.starts.append(Point32(x=sx, y=sy, z=0.0))  # pyright: ignore[reportAttributeAccessIssue]
                request.ends.append(Point32(x=ex, y=ey, z=0.0))  # pyright: ignore[reportAttributeAccessIssue]

        try:
            response = await self._add_walls_client.call_timeout(request)
            if response is None:
                self._logger.error("AddWalls timed out")
                return False
            if response.success:
                return True
            self._logger.error(f"AddWalls failed: {response.message}")
            return False
        except Exception as e:
            self._logger.error(f"AddWalls call failed: {e}")
            return False

    async def _remove_walls(self, names: Sequence[str]) -> bool:
        """Remove wall/door segments from arena_humansim via RemoveWalls."""
        if not names:
            return True

        request = RemoveWalls.Request()
        request.names = [piece for name in names for piece in self._wall_pieces.pop(name, [name])]

        try:
            response = await self._remove_walls_client.call_timeout(request)
            if response is None:
                self._logger.error("RemoveWalls timed out")
                return False
            if response.success:
                return True
            self._logger.error(f"RemoveWalls failed: {response.message}")
            return False
        except Exception as e:
            self._logger.error(f"RemoveWalls call failed: {e}")
            return False

    async def _spawn_robot_impl(self, robots: Sequence[Robot]) -> Sequence[bool]:
        """Register robot poses: published to arena_humansim via world_state topic (while the step loop acknowledges frames,
        its next acknowledgement carries them, a world_state of its own would not be one)."""
        if not self._engine_inputs.active:
            self._publish_world_state()
        return (True,) * len(robots)

    async def _remove_robot_impl(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return (True,) * len(robots)

    async def _move_robot_impl(self, robots: Sequence[Robot]) -> Sequence[bool]:
        return (True,) * len(robots)

    # world mechanisms

    async def _step_peds(self, now: float, states: AgentFrameMsg | None = None) -> None:
        """Release delayed scenario peds that are due and advance itineraries on the engine states `states` (default the latest)."""
        due = [entry for entry in self._deferred_spawns if entry[0] <= now]
        if due:
            self._deferred_spawns = [entry for entry in self._deferred_spawns if entry[0] > now]
            request = SpawnAgents.Request()
            request.agents = [msg for _, msg, _ in due]
            response = await self._spawn_client.call_timeout(request)
            if response is not None and response.success:
                await self._bind_aliases({msg.agent_id: alias for _, msg, alias in due if alias})
            else:
                self._logger.error(f"delayed SpawnAgents failed: {response.message if response is not None else 'no response'}")
        if states is None:
            states = self._curr_agent_states
        if not self._itineraries or states is None:
            return
        for aid, x, y in zip(states.agent_id, states.x, states.y, strict=True):
            driver = self._itineraries.get(aid)
            if driver is None:
                continue
            step = driver.update((x, y), now)
            if step.boarded is not None and step.boarded.target:
                self._write_elevator_target(step.boarded)
            if step.waypoints is not None:
                await self._send_leg(aid, step.waypoints)

    def _write_elevator_target(self, stop: Stop) -> None:
        """Press the button: a ped boarding a multi-destination elevator selects its destination."""
        if stop.elevator:
            self.node._set_semantic(stop.elevator, "target", stop.target)

    async def _send_leg(self, aid: int, points: Sequence[tuple[float, float]]) -> None:
        request = SetWaypoints.Request()
        request.agent_id = aid
        request.waypoints = WaypointsMsg(mode=WaypointsMsg.MODE_ONCE, points=[WaypointMsg(pose=Pose2DMsg(x=float(x), y=float(y), theta=0.0)) for x, y in points])
        try:
            response = await self._set_waypoints_client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"SetWaypoints call failed: {e}")
            return
        if response is not None and not response.success:
            self._logger.error(f"SetWaypoints failed: {response.message}")

    async def _bind_aliases(self, aliases: Mapping[int, Mapping[str, str]]) -> None:
        """Register per-ped semantic aliases and replay the current value of each aliased entity's fields."""
        for aid, alias in aliases.items():
            self._semantic_aliases[aid] = dict(alias)
            for name, entity in alias.items():
                for (known, field), value in list(self._semantic_values.items()):
                    if known == entity:
                        await self.notify_stimulus(aid, semantic_atom(name, field, value), 1.0)

    async def _apply_semantic_change(self, entity: str, field: str, previous: str | None, value: str) -> None:
        await super()._apply_semantic_change(entity, field, previous, value)
        for aid, aliases in list(self._semantic_aliases.items()):
            for name, target in aliases.items():
                if target != entity:
                    continue
                if previous is not None and previous != value:
                    await self.notify_stimulus(aid, semantic_atom(name, field, previous), 0.0)
                await self.notify_stimulus(aid, semantic_atom(name, field, value), 1.0)

    def set_mechanism_walls(self, key: str, segments: Sequence[Segment] | None) -> None:
        """Named engine wall set (`__mech/<key>/<i>`), applied in the background, latest call wins."""
        self._mech_walls_desired[key] = None if segments is None else [((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))) for a, b in segments]
        if not self._mech_walls_syncing:
            self._mech_walls_syncing = True
            self._in_background(self._sync_mechanism_walls())

    async def set_crowd_walls(self, key: str, segments: Sequence[Segment] | None) -> None:
        """`set_mechanism_walls`, applied before it returns."""
        self._mech_walls_desired.pop(key, None)
        await self._apply_mechanism_walls(key, None if segments is None else [((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))) for a, b in segments])

    async def _sync_mechanism_walls(self) -> None:
        try:
            while self._mech_walls_desired:
                key, segments = next(iter(self._mech_walls_desired.items()))
                del self._mech_walls_desired[key]
                await self._apply_mechanism_walls(key, segments)
        except Exception as e:
            self._logger.error(f"mechanism walls sync failed: {e!r}")
        finally:
            self._mech_walls_syncing = False

    async def _apply_mechanism_walls(self, key: str, segments: Sequence[Segment] | None) -> None:
        old = self._mech_walls_applied.pop(key, [])
        if old:
            await self._remove_walls(old)
        if key.startswith("elevator:"):
            await self._remove_world_objects(self._mech_objects.pop(key, []))
        if not segments:
            return
        walls = {f"__mech/{key}/{i}": Wall(start=Position(a[0], a[1]), end=Position(b[0], b[1])) for i, (a, b) in enumerate(segments)}
        if await self._add_walls(walls):
            self._mech_walls_applied[key] = list(walls)
        if key.startswith("elevator:") and len(segments) == 3:
            objects = self._elevator_objects(key.removeprefix("elevator:"), segments)
            self._mech_objects[key] = [obj.object_id for obj in objects]
            await self._add_world_objects(objects)

    async def _clear_mechanism_walls(self) -> None:
        self._mech_walls_desired.clear()
        names = [name for names in self._mech_walls_applied.values() for name in names]
        self._mech_walls_applied.clear()
        ids = [oid for key, oids in self._mech_objects.items() if key.startswith("elevator:") for oid in oids]
        self._mech_objects = {k: v for k, v in self._mech_objects.items() if not k.startswith("elevator:")}
        await asyncio.gather(self._remove_walls(names), self._remove_world_objects(ids))

    def _elevator_objects(self, realized: str, segments: Sequence[Segment]) -> list[WorldObjectInfoMsg]:
        """`elevator` object at the cabin centre and `elevator_queue` object in the doorway, from the [back, side, side] cabin walls."""
        back, side_a, side_b = segments
        bx, by = self._to_engine((back[0][0] + back[1][0]) / 2.0, (back[0][1] + back[1][1]) / 2.0)
        ax, ay = self._to_engine((side_a[0][0] + side_a[1][0]) / 2.0, (side_a[0][1] + side_a[1][1]) / 2.0)
        sx, sy = self._to_engine((side_b[0][0] + side_b[1][0]) / 2.0, (side_b[0][1] + side_b[1][1]) / 2.0)
        cx, cy = (ax + sx) / 2.0, (ay + sy) / 2.0
        outward = math.atan2(cy - by, cx - bx)
        half_depth = math.hypot(cx - bx, cy - by)
        name = self.authored_name(realized)

        cabin = WorldObjectInfoMsg()
        cabin.object_id = name
        cabin.type = "elevator"
        cabin.pose = Pose2DMsg(x=cx, y=cy, theta=outward)
        cabin.capacity = 0

        queue = WorldObjectInfoMsg()
        queue.object_id = f"{name}/queue"
        queue.type = "elevator_queue"
        queue.pose = Pose2DMsg(x=cx + half_depth * math.cos(outward), y=cy + half_depth * math.sin(outward), theta=outward + math.pi)
        queue.capacity = 0
        queue.formation_type = "line"
        queue.formation_param_keys = ["front_offset", "base_step"]
        queue.formation_param_values = [_QUEUE_FRONT_OFFSET, _QUEUE_STEP]
        return [cabin, queue]

    def _door_object(self, door: Door) -> WorldObjectInfoMsg:
        sx, sy = self._to_engine(door.start.x, door.start.y)
        ex, ey = self._to_engine(door.end.x, door.end.y)
        info = WorldObjectInfoMsg()
        info.object_id = self.authored_name(door.name)
        info.type = "door"
        info.pose = Pose2DMsg(x=(sx + ex) / 2.0, y=(sy + ey) / 2.0, theta=math.atan2(ey - sy, ex - sx) + math.pi / 2.0)
        info.capacity = 0
        return info

    async def _add_world_objects(self, objects: Sequence[WorldObjectInfoMsg]) -> bool:
        if not objects:
            return True
        request = AddWorldObjects.Request()
        request.objects = list(objects)
        try:
            response = await self._add_world_objects_client.call_timeout(request)
        except Exception as e:
            self._logger.error(f"AddWorldObjects call failed: {e}")
            return False
        if response is None or not response.success:
            self._logger.error(f"AddWorldObjects failed: {response.message if response is not None else 'no response'}")
            return False
        return True

    async def _remove_world_objects(self, ids: Sequence[str]) -> bool:
        if not ids:
            return True
        request = RemoveWorldObjects.Request()
        request.object_ids = list(ids)
        try:
            response = await self._remove_world_objects_client.call_timeout(request)
        except Exception as e:
            self._logger.warning(f"RemoveWorldObjects call failed: {e}")
            return False
        return response is not None and response.success


async def _footprint(wall: Wall) -> list[Segment]:
    """The wall as the engine walks around it: its center line when thin, else the outline of its thickest body-height layer."""
    segments, _ = await wall.assets()
    width = max((segment.width for segment in segments if segment.start.z - wall.start.z < BODY_HEIGHT_M), default=0.0)
    dx, dy = wall.end.x - wall.start.x, wall.end.y - wall.start.y
    length = math.hypot(dx, dy)
    if width <= THIN_WALL_M or length == 0.0:
        return [((wall.start.x, wall.start.y), (wall.end.x, wall.end.y))]
    nx, ny = -dy / length * width / 2.0, dx / length * width / 2.0
    corners = [(wall.start.x + nx, wall.start.y + ny), (wall.end.x + nx, wall.end.y + ny), (wall.end.x - nx, wall.end.y - ny), (wall.start.x - nx, wall.start.y - ny)]
    return [(corners[index], corners[(index + 1) % 4]) for index in range(4)]
