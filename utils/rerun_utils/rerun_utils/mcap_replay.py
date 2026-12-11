"""Offline Arena `.mcap` episode to Rerun `.rrd` converter reusing `rerun_utils` stream, TF tree, blueprint and renderers."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import cast

import rerun as rr
import yaml
from arena_people_msgs.msg import Pedestrians
from arena_runtime_msgs.msg import AdapterDisplay, RobotDescriptor
from arena_simulation_setup.tree.World.view import WorldView
from arena_viz import DisplayKind, StyleSpec
from builtin_interfaces.msg import Time
from mcap.reader import make_reader
from mcap.records import Channel, Schema
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from tf2_msgs.msg import TFMessage

from rerun_utils.blueprint import blueprint
from rerun_utils.entity_paths import display_path, env_root, frame_name, in_frame
from rerun_utils.marker_geometry import world_lines
from rerun_utils.renderers import REGISTRY, RendererCtx
from rerun_utils.renderers.pedestrians import HEIGHT, IDLE, RADIUS, WALKING, log_pedestrians
from rerun_utils.renderers.pose import _yaw_to_dir
from rerun_utils.scene import SceneBounds
from rerun_utils.stream import RawSubscriber, Stream
from rerun_utils.tf_mirror import TFMirror

try:
    from rosbags.typesys import Stores as _RosbagsStores
    from rosbags.typesys import get_types_from_msg as _get_types_from_msg
    from rosbags.typesys import get_typestore as _get_typestore
except ImportError:
    _RosbagsStores = None
    _get_types_from_msg = None
    _get_typestore = None

try:
    from mcap_ros2.decoder import DecoderFactory as _Ros2DecoderFactory
except ImportError:
    _Ros2DecoderFactory = None

#: Part of a cached `.rrd`'s key: bump it with every change to what a conversion draws, or old conversions keep being served.
SCHEMA_VERSION = 8

_log = logging.getLogger(__name__)
_ENV_RE = re.compile(r"(?:^|/)env_(\d+)(?:/|$)")
_ROBOT_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 210, 255),
    (255, 145, 0),
    (80, 230, 100),
    (230, 90, 220),
    (255, 215, 60),
    (110, 140, 255),
)
_CHASSIS_SIZE = [0.50, 0.43, 0.25]
_CHASSIS_Z = 0.125
_TRAIL_MIN_STEP_M = 0.05
# A trail is logged in segments of this many points: only the open segment is re-logged as it grows, so a trail costs
# O(points * segment) instead of O(points^2) and closed segments stay visible from their time on.
_TRAIL_SEGMENT_POINTS = 100
_PROGRESS_PERIOD_S = 0.25
# A tf message this long is a crowd's, hundreds of frames that nothing is drawn in: one a period is decoded, to know them.
_CROWD_TF_BYTES = 2048
_CROWD_TF_PERIOD_NS = 1_000_000_000
_SKIP_SCHEMAS = frozenset(
    {
        "sensor_msgs/msg/JointState",
        "arena_robots_msgs/msg/Acoustics",
        "arena_robots_msgs/msg/Energy",
        "nav2_msgs/msg/CollisionMonitorState",
        "arena_people_msgs/msg/AnimationStates",
        "arena_humansim_msgs/msg/InteractionFrame",
        "arena_runtime_msgs/msg/EpisodeRecord",
        "task_generator_msgs/msg/EpisodeRecord",
        "std_msgs/msg/Float32MultiArray",
        "std_msgs/msg/String",
    }
)
_AGENT_STATES_SCHEMAS = frozenset({"arena_humansim_msgs/msg/AgentFrame", "arena_humansim_msgs/msg/AgentStates"})
_ENV_LEVEL_NAMES = frozenset(
    {
        "tf",
        "tf_static",
        "map",
        "door_mask",
        "flow_grid",
        "arena_peds",
        "agent_states",
        "agent_meta",
        "interactions",
        "animation_states",
        "initialpose",
    }
)


def resolve_episode_mcap(episode_path: str | os.PathLike[str]) -> Path:
    """Accept either an episode_NNN directory or a direct .mcap file path and return the .mcap Path."""
    path = Path(episode_path)
    if not path.exists():
        raise FileNotFoundError(f"episode path does not exist: {path}")
    if path.is_file():
        if path.suffix != ".mcap":
            raise ValueError(f"expected .mcap file or episode directory, got {path}")
        return path
    canonical = path / f"{path.name}.mcap"
    if canonical.is_file() and canonical.stat().st_size > 0:
        return canonical
    candidates = sorted(p for p in path.glob("*.mcap") if p.is_file() and p.stat().st_size > 0)
    if candidates:
        return candidates[0]
    inner = path / path.name
    if inner.is_dir():
        nested = sorted(p for p in inner.glob("*.mcap") if p.is_file() and p.stat().st_size > 0)
        if nested:
            return nested[0]
    if canonical.is_file():
        return canonical
    raise FileNotFoundError(f"no .mcap file found in episode directory {path}")


def ensure_episode_rrd(
    episode_path: str | os.PathLike[str],
    *,
    out_path: str | os.PathLike[str] | None = None,
    force: bool = False,
    max_rate_hz: float = 20.0,
    progress: Callable[[float], None] | None = None,
) -> Path:
    """Return a valid cached or freshly built .rrd file for episode_path; `progress` gets the converted fraction of its log time."""
    mcap_path = resolve_episode_mcap(episode_path)
    stat = mcap_path.stat()
    rrd_path = Path(out_path) if out_path is not None else mcap_path.with_suffix(".rrd")
    meta_path = rrd_path.with_name(f"{rrd_path.name}.meta.json")
    rate = float(max_rate_hz)
    expected_meta = {
        "schema_version": SCHEMA_VERSION,
        "mcap_size": stat.st_size,
        "mcap_mtime_ns": stat.st_mtime_ns,
        "max_rate_hz": rate,
    }
    if not force and rrd_path.is_file() and meta_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            if rrd_path.stat().st_size > 0 and json.loads(meta_path.read_text()) == expected_meta:
                return rrd_path

    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{uuid.uuid4().hex[:12]}"
    tmp_path = rrd_path.parent / f".{rrd_path.name}.{token}.tmp.rrd"
    tmp_meta = rrd_path.parent / f".{meta_path.name}.{token}.tmp"
    try:
        _build_rrd(mcap_path, tmp_path, rate, progress)
        os.replace(tmp_path, rrd_path)
        tmp_meta.write_text(json.dumps(expected_meta))
        os.replace(tmp_meta, meta_path)
    finally:
        tmp_path.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)
    return rrd_path


class _SimTimeView:
    def __init__(self, clock: _SimClock) -> None:
        self._clock = clock

    def to_nanoseconds(self) -> int:
        return self._clock.now_ns


class _SimClock:
    """Episode simulation clock driven monotonically by recorded MCAP message timestamps."""

    def __init__(self) -> None:
        self.now_ns: int = 0
        self.sim_s: float = 0.0
        self.rate_s: float = 0.0

    def advance(self, log_time_ns: int) -> None:
        if log_time_ns > self.now_ns:
            self.now_ns = log_time_ns
            self.sim_s = log_time_ns * 1e-9
            self.rate_s = self.sim_s


@dataclasses.dataclass
class _TimerSlot:
    period_s: float
    next_s: float
    cb: Callable[[], object]


class ReplayNode:
    """Offline `BridgeNode` implementation dispatching MCAP messages into `rerun_utils` renderers without `rclpy.init()`."""

    def __init__(self, clock: _SimClock) -> None:
        self._clock = clock
        self._sim_time = _SimTimeView(clock)
        self._subs: dict[str, list[Callable[[object], None]]] = {}
        self._timers: list[_TimerSlot] = []

    @property
    def sim_time(self) -> _SimTimeView:
        return self._sim_time

    def get_logger(self) -> logging.Logger:
        return _log

    def create_subscription[M](self, msg_type: type[M], topic: str, callback: Callable[[M], None], qos_profile: object) -> object:
        del msg_type, qos_profile
        norm = _norm_topic(topic)
        self._subs.setdefault(norm, []).append(cast(Callable[[object], None], callback))
        return callback

    def create_timer(self, timer_period_sec: float, callback: Callable[[], object]) -> object:
        slot = _TimerSlot(period_s=max(timer_period_sec, 1e-3), next_s=self._clock.rate_s + max(timer_period_sec, 1e-3), cb=callback)
        self._timers.append(slot)
        return slot

    def fire_timers(self) -> None:
        now = self._clock.rate_s
        for slot in self._timers:
            if now >= slot.next_s:
                slot.next_s = now + slot.period_s
                slot.cb()

    def dispatch(self, topic: str, decoder: Callable[[bytes], object | None], raw: bytes) -> None:
        callbacks = self._subs.get(_norm_topic(topic))
        if not callbacks:
            return
        memo: list[object | None] = []

        def lazy_decode(payload: bytes) -> object | None:
            if not memo:
                memo.append(decoder(payload))
            return memo[0]

        for cb in callbacks:
            if isinstance(cb, RawSubscriber):
                cb.offer_raw(lazy_decode, raw)
            else:
                msg = lazy_decode(raw)
                if msg is not None:
                    cb(msg)


class _TFSubscriber(RawSubscriber[TFMessage]):
    """Decodes of a crowd's tf messages only those that move a frame something is drawn in, and one a period."""

    def __init__(self, session: _ReplaySession) -> None:
        super().__init__(session.stream, "tf", session.on_tf_dynamic)
        self._session = session
        self._due_ns = 0

    def __call__(self, msg: TFMessage) -> None:
        self._cb(msg)

    def offer_raw(self, decode: Callable[[bytes], TFMessage | None], raw: bytes) -> None:
        if len(raw) >= _CROWD_TF_BYTES:
            now = self._session.node.sim_time.to_nanoseconds()
            drawn = self._session.tf_moving & self._session.tf_mirror.needed
            if now < self._due_ns and not any(frame.encode() in raw for frame in drawn):
                return
            self._due_ns = now + _CROWD_TF_PERIOD_NS
        if (msg := decode(raw)) is not None:
            self._cb(msg)


def _rosbags_decoder(schema: Schema) -> Callable[[bytes], object] | None:
    if _RosbagsStores is None or _get_types_from_msg is None or _get_typestore is None or not schema.data:
        return None
    with contextlib.suppress(Exception):
        store = _get_typestore(_RosbagsStores.ROS2_JAZZY)
        sections = schema.data.decode("utf-8", errors="replace").split("\n" + "=" * 80 + "\n")
        types = {}
        first = True
        for sec in sections:
            body = sec.strip()
            if not body:
                continue
            if first:
                types.update(_get_types_from_msg(body, schema.name))
                first = False
            else:
                hdr, sub_body = body.split("\n", 1)
                sub_name = hdr.removeprefix("MSG: ").strip()
                if "/msg/" not in sub_name and "/" in sub_name:
                    pkg, typ = sub_name.split("/", 1)
                    sub_name = f"{pkg}/msg/{typ}"
                types.update(_get_types_from_msg(sub_body, sub_name))
        store.register(types)
        sname = schema.name
        return lambda raw: store.deserialize_cdr(raw, sname)
    return None


class _DecoderCache:
    """Per-schema CDR decoder cache: C `rclpy.serialization` primary, compiled `rosbags` / `mcap_ros2` fallback."""

    def __init__(self) -> None:
        self._decoders: dict[int, Callable[[bytes], object | None]] = {}
        self._factory = _Ros2DecoderFactory() if _Ros2DecoderFactory is not None else None

    def for_schema(self, schema: Schema | None) -> Callable[[bytes], object | None]:
        if schema is None:
            return _null_decoder
        cached = self._decoders.get(schema.id)
        if cached is not None:
            return cached
        decoder = self._build(schema)
        self._decoders[schema.id] = decoder
        return decoder

    def _build(self, schema: Schema) -> Callable[[bytes], object | None]:
        cls: type | None = None
        with contextlib.suppress(Exception):
            cls = get_message(schema.name)
        dyn: Callable[[bytes], object] | None = _rosbags_decoder(schema)
        if dyn is None and self._factory is not None and schema.data:
            with contextlib.suppress(Exception):
                dyn = self._factory.decoder_for("cdr", schema)

        if cls is None and dyn is None:
            return _null_decoder

        def _decode(raw: bytes) -> object | None:
            nonlocal cls
            if cls is not None:
                try:
                    return deserialize_message(raw, cls)
                except Exception:
                    cls = None
            if dyn is not None:
                with contextlib.suppress(Exception):
                    return dyn(raw)
            return None

        return _decode


def _null_decoder(_raw: bytes) -> None:
    return None


def _norm_topic(topic: str) -> str:
    stripped = topic.strip("/")
    return f"/{stripped}" if stripped else "/"


def _to_time(stamp: object | None) -> Time | None:
    if stamp is None:
        return None
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if isinstance(sec, int) and isinstance(nanosec, int):
        return Time(sec=sec, nanosec=nanosec)
    return None


def _detect_env_id(topics: list[str]) -> int:
    counts: dict[int, int] = {}
    for topic in topics:
        match = _ENV_RE.search(topic)
        if match:
            idx = int(match.group(1))
            counts[idx] = counts.get(idx, 0) + 1
    if not counts:
        return 0
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _split_topic(topic: str) -> tuple[str | None, str]:
    """Return `(robot_name, subtopic)` after stripping `arena`, `env_<N>`, and `arena_env_node` prefixes."""
    parts = [p for p in topic.strip("/").split("/") if p]
    if parts and parts[0] == "arena":
        parts = parts[1:]
    if parts and re.fullmatch(r"env_\d+", parts[0]):
        parts = parts[1:]
    if parts and parts[0] in ("arena_env_node", "task_generator_node"):
        parts = parts[1:]
    if not parts:
        return None, ""
    if parts[0] == "state":
        return None, "/".join(parts)
    if parts[0] == "humans":
        return None, "/".join(parts)
    if len(parts) == 1 or parts[0] in _ENV_LEVEL_NAMES:
        return None, "/".join(parts)
    return parts[0], "/".join(parts[1:])


@dataclasses.dataclass
class _WorldLayout:
    doors: dict[str, tuple[tuple[float, float], tuple[float, float]]] = dataclasses.field(default_factory=dict)
    elevators: dict[str, tuple[float, float, float, float]] = dataclasses.field(default_factory=dict)
    walls: list[list[list[float]]] = dataclasses.field(default_factory=list)


def _load_world_layout(world_name: str, mcap_path: Path) -> _WorldLayout:
    """The walls (those the simulator builds), doors and elevators of the episode's world, from the copy the benchmark
    keeps in `<run>/worlds` (a suite's own worlds are installed nowhere) or else the installed one."""
    layout = _WorldLayout()
    names = [world_name]
    with contextlib.suppress(OSError, yaml.YAMLError):
        names.append(str((yaml.safe_load(mcap_path.with_suffix(".yaml").read_text()) or {}).get("map") or ""))
    candidates = list(dict.fromkeys(c for name in names if name for c in (name, name.split("__", 1)[0])))

    roots: list[Path] = []
    episodes_dir = mcap_path.resolve().parent.parent
    if episodes_dir.name == "episodes":
        roots.append(episodes_dir.parent / "worlds")
    with contextlib.suppress(Exception):
        from ament_index_python.packages import get_package_share_directory

        roots.append(Path(get_package_share_directory("arena_simulation_setup")) / "worlds")
    for parent in Path(__file__).resolve().parents:
        candidate_dir = parent / "arena_simulation_setup" / "worlds"
        if candidate_dir.is_dir():
            roots.append(candidate_dir)
            break

    world_dir = next((root / name for name in candidates for root in roots if (root / name / "world.yaml").is_file()), None)
    if world_dir is None:
        _log.warning("%s: no world.yaml for %s, the replay has no walls and frames everything drawn", mcap_path.name, candidates or "an unnamed world")
        return layout
    try:
        world = WorldView(world_dir).load(validate=False, derive="off")
    except Exception:
        _log.warning("%s: could not load %s, the replay has no walls and frames everything drawn", mcap_path.name, world_dir, exc_info=True)
        return layout

    for lid, level in world.levels.items():
        cabins: dict[str, tuple[float, float, float, float]] = {}
        for zone in level.zones:
            if zone.name.endswith("_cabin") and len(zone.polygon) >= 3:
                xs, ys = [p.x for p in zone.polygon], [p.y for p in zone.polygon]
                cabins[zone.name.removesuffix("_cabin")] = (0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), max(max(xs) - min(xs), 0.5), max(max(ys) - min(ys), 0.5))
        for door in level.doors:
            span = ((door.start.x, door.start.y), (door.end.x, door.end.y))
            layout.doors[f"{door.name}/{lid}"] = span
            layout.doors.setdefault(door.name, span)
        for elevator in level.elevators:
            box = cabins.get(elevator.name, (elevator.position.x, elevator.position.y, elevator.size[0], elevator.size[1]))
            layout.elevators[f"{elevator.name}/{lid}"] = box
            layout.elevators.setdefault(elevator.name, box)
        if lid == "0":
            layout.walls = [[[*start, 0.0], [*end, 0.0]] for start, end in level.closed_wall_segments()]
    return layout


@dataclasses.dataclass
class _RobotVisualState:
    name: str
    descriptor: RobotDescriptor
    color: tuple[int, int, int]
    base_frame: str = ""
    static_chassis_logged: bool = False
    trail_source: str = ""
    trail_frame: str = ""
    trail_points: list[tuple[float, float, float]] = dataclasses.field(default_factory=list)
    trail_segment: int = 0
    collision_points: list[tuple[float, float, float]] = dataclasses.field(default_factory=list)
    collision_frame: str = "map"
    had_active_collision: bool = False


class _ReplaySession:
    def __init__(
        self,
        mcap_path: Path,
        rec: rr.RecordingStream,
        stream: Stream,
        node: ReplayNode,
        env_id: int,
    ) -> None:
        self.mcap_path = mcap_path
        self.rec = rec
        self.stream = stream
        self.node = node
        self.env_id = env_id
        self.tf_mirror = TFMirror(node, stream, env_id, "", defer_roots=True, subscribe=False)
        self.world = SceneBounds()
        self.ctx = RendererCtx(env_id=env_id, node=node, stream=stream, env_namespace="", world=self.world)
        self.dispatched: list[tuple[DisplayKind, str, str]] = []
        self.used_frames: set[str] = set()
        self.tf_children: set[str] = set()
        self.tf_moving: set[str] = set()
        self.series: set[str] = set()
        self.robots: dict[str, _RobotVisualState] = {}
        self.robots_with_cmd_vel: set[str] = set()
        self.has_map_grid: bool = False
        self.walls_logged: bool = False
        self.world_cache: dict[str, _WorldLayout] = {}
        self.agent_meta: dict[int, tuple[str, str]] = {}
        self.speed_series_logged: set[str] = set()
        self.power_series_logged: set[str] = set()
        self.collision_series_logged: set[str] = set()

    def robot(self, name: str | None) -> _RobotVisualState:
        key = name or "robot"
        state = self.robots.get(key)
        if state is None:
            color = _ROBOT_PALETTE[len(self.robots) % len(_ROBOT_PALETTE)]
            desc = RobotDescriptor(name=key)
            state = _RobotVisualState(name=key, descriptor=desc, color=color)
            self.robots[key] = state
        return state

    def note_frame(self, frame_id: str) -> None:
        """Draw in `frame_id`: tie it to the origin at the end if it stays a root, mirror its tf (TFMirror.need_frame)."""
        clean = frame_name(frame_id)
        if clean:
            self.used_frames.add(clean)
            self.tf_mirror.need_frame(clean)

    def note_msg_frame(self, msg: object) -> None:
        header = getattr(msg, "header", None)
        self.note_frame(str(getattr(header, "frame_id", "") or ""))

    def ensure_static_chassis(self, rstate: _RobotVisualState, base_frame: str) -> None:
        clean = frame_name(base_frame)
        if not clean:
            return
        rstate.base_frame = clean
        if rstate.static_chassis_logged:
            return
        rstate.static_chassis_logged = True
        self.note_frame(clean)
        base_entity = display_path(self.env_id, rstate.descriptor, "chassis")
        self.stream.fixed(
            base_entity,
            rr.Boxes3D(
                fill_mode="solid",
                centers=[[0.0, 0.0, _CHASSIS_Z]],
                sizes=[_CHASSIS_SIZE],
                colors=[rstate.color],
                labels=[rstate.name],
            ),
            *in_frame(clean),
        )
        self.stream.fixed(
            f"{base_entity}/heading",
            rr.Arrows3D(
                origins=[[0.0, 0.0, _CHASSIS_SIZE[2] + 0.02]],
                vectors=[[0.38, 0.0, 0.0]],
                colors=[rstate.color],
                radii=[0.025],
            ),
            *in_frame(clean),
        )

    def append_trail(
        self,
        rstate: _RobotVisualState,
        source: str,
        frame_id: str,
        x: float,
        y: float,
        z: float,
        stamp: Time | None,
    ) -> None:
        priority = {"task_pose": 3, "odom": 2, "tf": 1}
        if rstate.trail_source and priority.get(source, 0) < priority.get(rstate.trail_source, 0):
            return
        clean = frame_name(frame_id) or "map"
        trail_entity = display_path(self.env_id, rstate.descriptor, "trail")
        if rstate.trail_source != source or rstate.trail_frame != clean:
            if rstate.trail_source:
                self.stream.log(trail_entity, rr.Clear(recursive=True), stamp=stamp)
            rstate.trail_source = source
            rstate.trail_frame = clean
            rstate.trail_points.clear()
            rstate.trail_segment = 0
        pt = (x, y, z + 0.03)
        if rstate.trail_points:
            lx, ly, _ = rstate.trail_points[-1]
            if math.hypot(pt[0] - lx, pt[1] - ly) < _TRAIL_MIN_STEP_M:
                return
        if len(rstate.trail_points) >= _TRAIL_SEGMENT_POINTS:
            rstate.trail_points = rstate.trail_points[-1:]
            rstate.trail_segment += 1
        rstate.trail_points.append(pt)
        if len(rstate.trail_points) < 2:
            return
        self.note_frame(clean)
        self.stream.log(
            f"{trail_entity}/{rstate.trail_segment:05d}",
            rr.LineStrips3D([rstate.trail_points], colors=[rstate.color], radii=[0.025]),
            *in_frame(clean),
            stamp=stamp,
        )

    def _robot_for_base_frame(self, child_frame: str) -> _RobotVisualState | None:
        """The known robot (from the fleet or its topics) whose base frame this is; tf alone never makes a robot, so a
        crowd's per-agent `<agent>/base_link` frames stay pedestrians."""
        parts = frame_name(child_frame).split("/")
        if parts[-1] not in ("base_link", "base_footprint"):
            return None
        owner = parts[-2] if len(parts) > 1 else ""
        if owner in self.robots:
            return self.robots[owner]
        if (not owner or re.fullmatch(r"env_\d+", owner)) and len(self.robots) == 1:
            return next(iter(self.robots.values()))
        return None

    def on_tf_static(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            child = frame_name(t.child_frame_id)
            if child:
                self.tf_children.add(child)
            rstate = self._robot_for_base_frame(child)
            if rstate is not None:
                self.ensure_static_chassis(rstate, child)
        self.tf_mirror.on_tf_static(msg)

    def on_tf_dynamic(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            if child := frame_name(t.child_frame_id):
                self.tf_children.add(child)
                self.tf_moving.add(child)
        self.tf_mirror.on_tf(msg)
        for t in msg.transforms:
            child = frame_name(t.child_frame_id)
            rstate = self._robot_for_base_frame(child)
            if rstate is not None:
                self.ensure_static_chassis(rstate, child)
                tr = t.transform.translation
                stamp = _to_time(t.header.stamp)
                fx, fy, fz = float(tr.x), float(tr.y), float(tr.z)
                fid = t.header.frame_id
                self.stream.offer(
                    ("trail_tf", rstate.name),
                    lambda rstate=rstate, fid=fid, x=fx, y=fy, z=fz, st=stamp: self.append_trail(rstate, "tf", fid, x, y, z, st),
                )

    def on_robot_fleet(self, msg: object) -> None:
        for entry in getattr(msg, "robots", ()):
            desc = getattr(entry, "descriptor", entry)
            name = str(getattr(desc, "name", "") or "")
            if not name:
                continue
            rstate = self.robot(name)
            base_frame = str(getattr(desc, "base_frame", "") or "")
            if base_frame:
                self.ensure_static_chassis(rstate, base_frame)

    def on_goal_pose(self, rstate: _RobotVisualState, msg: object) -> None:
        header = getattr(msg, "header", None)
        pose = getattr(msg, "pose", None)
        if pose is None:
            return
        frame_id = str(getattr(header, "frame_id", "") or "map")
        self.note_frame(frame_id)
        stamp = _to_time(getattr(header, "stamp", None))
        p = pose.position
        q = pose.orientation
        entity = display_path(self.env_id, rstate.descriptor, "goal_pose")
        gold = (255, 200, 0)
        self.stream.log(
            f"{entity}/arrow",
            rr.Arrows3D(
                origins=[(float(p.x), float(p.y), float(p.z) + 0.05)],
                vectors=[_yaw_to_dir(float(q.x), float(q.y), float(q.z), float(q.w))],
                colors=[gold],
                radii=[0.04],
            ),
            *in_frame(frame_id),
            stamp=stamp,
        )
        self.stream.log(
            f"{entity}/beacon",
            rr.Cylinders3D(
                fill_mode="solid",
                centers=[[float(p.x), float(p.y), float(p.z) + 0.6]],
                lengths=[1.2],
                radii=[0.07],
                colors=[gold],
                labels=[f"{rstate.name} goal"],
            ),
            *in_frame(frame_id),
            stamp=stamp,
        )

    def on_task_pose(self, rstate: _RobotVisualState, msg: object) -> None:
        header = getattr(msg, "header", None)
        pose = getattr(msg, "pose", None)
        if pose is None:
            return
        frame_id = str(getattr(header, "frame_id", "") or "map")
        self.note_frame(frame_id)
        stamp = _to_time(getattr(header, "stamp", None))
        p = pose.position
        q = pose.orientation
        self.append_trail(rstate, "task_pose", frame_id, float(p.x), float(p.y), float(p.z), stamp)
        if not rstate.static_chassis_logged or (rstate.base_frame and rstate.base_frame not in self.tf_children):
            base_entity = display_path(self.env_id, rstate.descriptor, "pose_chassis")
            quat = rr.Quaternion(xyzw=[float(q.x), float(q.y), float(q.z), float(q.w)] if (q.x, q.y, q.z, q.w) != (0.0, 0.0, 0.0, 0.0) else [0.0, 0.0, 0.0, 1.0])
            self.stream.log(
                base_entity,
                rr.Boxes3D(
                    fill_mode="solid",
                    centers=[[float(p.x), float(p.y), float(p.z) + _CHASSIS_Z]],
                    sizes=[_CHASSIS_SIZE],
                    quaternions=[quat],
                    colors=[rstate.color],
                    labels=[rstate.name],
                ),
                *in_frame(frame_id),
                stamp=stamp,
            )
            vx, vy, vz = _yaw_to_dir(float(q.x), float(q.y), float(q.z), float(q.w))
            self.stream.log(
                f"{base_entity}/heading",
                rr.Arrows3D(
                    origins=[[float(p.x), float(p.y), float(p.z) + _CHASSIS_SIZE[2] + 0.02]],
                    vectors=[[vx * 0.45, vy * 0.45, vz * 0.45]],
                    colors=[rstate.color],
                    radii=[0.025],
                ),
                *in_frame(frame_id),
                stamp=stamp,
            )

    def on_odom_augment(self, rstate: _RobotVisualState, msg: object) -> None:
        header = getattr(msg, "header", None)
        frame_id = str(getattr(header, "frame_id", "") or "odom")
        child_frame = str(getattr(msg, "child_frame_id", "") or "")
        stamp = _to_time(getattr(header, "stamp", None))
        self.note_frame(frame_id)
        if child_frame and frame_name(child_frame) in self.tf_children:
            self.ensure_static_chassis(rstate, child_frame)
        pose_cov = getattr(msg, "pose", None)
        pose = getattr(pose_cov, "pose", None)
        if pose is not None:
            p = pose.position
            self.append_trail(rstate, "odom", frame_id, float(p.x), float(p.y), float(p.z), stamp)
        if rstate.name not in self.robots_with_cmd_vel:
            twist_cov = getattr(msg, "twist", None)
            twist = getattr(twist_cov, "twist", None)
            lin = getattr(twist, "linear", None)
            if lin is not None:
                speed = math.hypot(float(lin.x), float(lin.y))
                self.log_speed(rstate, speed, stamp)

    def log_speed(self, rstate: _RobotVisualState, speed_mps: float, stamp: Time | None) -> None:
        series_path = f"{env_root(self.env_id)}/telemetry/speed_mps/{rstate.name}"
        if rstate.name not in self.speed_series_logged:
            self.speed_series_logged.add(rstate.name)
            self.stream.fixed(series_path, rr.SeriesLines(names=[f"{rstate.name} |v| (m/s)"], colors=[rstate.color]))
        self.stream.log(series_path, rr.Scalars([speed_mps]), stamp=stamp)

    def on_cmd_vel(self, rstate: _RobotVisualState, msg: object) -> None:
        header = getattr(msg, "header", None)
        twist = getattr(msg, "twist", msg)
        lin = getattr(twist, "linear", None)
        if lin is None:
            return
        speed = math.hypot(float(lin.x), float(lin.y))
        self.log_speed(rstate, speed, _to_time(getattr(header, "stamp", None)))

    def on_power(self, rstate: _RobotVisualState, msg: object) -> None:
        header = getattr(msg, "header", None)
        watts = float(getattr(msg, "total_power_w", 0.0))
        series_path = f"{env_root(self.env_id)}/telemetry/power_w/{rstate.name}"
        if rstate.name not in self.power_series_logged:
            self.power_series_logged.add(rstate.name)
            self.stream.fixed(series_path, rr.SeriesLines(names=[f"{rstate.name} power (W)"], colors=[rstate.color]))
        self.stream.log(series_path, rr.Scalars([watts]), stamp=_to_time(getattr(header, "stamp", None)))

    def on_collisions(self, rstate: _RobotVisualState, msg: object) -> None:
        header = getattr(msg, "header", None)
        stamp = _to_time(getattr(header, "stamp", None))
        frame_id = str(getattr(header, "frame_id", "") or "map")
        events = list(getattr(msg, "events", ()))
        series_path = f"{env_root(self.env_id)}/telemetry/collisions/{rstate.name}"
        if rstate.name not in self.collision_series_logged:
            self.collision_series_logged.add(rstate.name)
            self.stream.fixed(series_path, rr.SeriesLines(names=[f"{rstate.name} collisions"], colors=[(245, 55, 55)]))
        if events:
            self.note_frame(frame_id)
            rstate.collision_frame = frame_id
            self.stream.log(series_path, rr.Scalars([float(len(events))]), stamp=stamp)
            centers: list[list[float]] = []
            labels: list[str] = []
            for ev in events:
                pos = ev.obstacle_position
                px, py, pz = float(pos.x), float(pos.y), float(pos.z)
                centers.append([px, py, pz + 0.25])
                kind = str(getattr(ev, "kind", "contact"))
                obs = str(getattr(ev, "obstacle_id", ""))
                labels.append(f"COLLISION ({kind}: {obs})" if obs else f"COLLISION ({kind})")
                if not rstate.collision_points or math.hypot(px - rstate.collision_points[-1][0], py - rstate.collision_points[-1][1]) >= 0.05:
                    rstate.collision_points.append((px, py, pz + 0.16))
            base_entity = display_path(self.env_id, rstate.descriptor, "collisions")
            self.stream.log(
                f"{base_entity}/active",
                rr.Ellipsoids3D(
                    fill_mode="solid",
                    centers=centers,
                    half_sizes=[[0.22, 0.22, 0.22]] * len(centers),
                    colors=[(255, 40, 40)],
                    labels=labels,
                ),
                *in_frame(frame_id),
                stamp=stamp,
            )
            self.stream.log(
                f"{base_entity}/history",
                rr.Points3D(rstate.collision_points, radii=0.12, colors=[(220, 40, 40)]),
                *in_frame(frame_id),
                stamp=stamp,
            )
            rstate.had_active_collision = True
        else:
            if rstate.had_active_collision:
                rstate.had_active_collision = False
                base_entity = display_path(self.env_id, rstate.descriptor, "collisions")
                self.stream.log(f"{base_entity}/active", rr.Clear(recursive=False), stamp=stamp)
            self.stream.offer(
                ("collision_scalar", rstate.name),
                lambda st=stamp: self.stream.log(series_path, rr.Scalars([0.0]), stamp=st),
            )

    def on_agent_meta(self, msg: object) -> None:
        ids = list(getattr(msg, "agent_id", ()))
        names = list(getattr(msg, "name", ()))
        types = list(getattr(msg, "agent_type", ()))
        sources = list(getattr(msg, "source_name", ()))
        for idx, aid in enumerate(ids):
            # the engine leaves a walker of a flow unnamed, the env names it by its id
            name = (str(names[idx]) if idx < len(names) else "") or (f"flow_{aid}" if idx < len(sources) and sources[idx] else "")
            atype = str(types[idx]) if idx < len(types) else ""
            self.agent_meta[int(aid)] = (name, atype)

    def on_agent_frame(self, entity: str, msg: object) -> None:
        header = getattr(msg, "header", None)
        frame_id = str(getattr(header, "frame_id", "") or "map")
        self.note_frame(frame_id)
        stamp = _to_time(getattr(header, "stamp", None))
        if hasattr(msg, "agents"):
            humans = [a for a in getattr(msg, "agents", ()) if int(getattr(a, "kind", 0)) == 0]
            if not humans:
                self.stream.log(entity, rr.Clear(recursive=True), stamp=stamp)
                return
            centers = [[float(a.pose.x), float(a.pose.y), RADIUS] for a in humans]
            origins = [[float(a.pose.x), float(a.pose.y), HEIGHT * 0.6] for a in humans]
            vectors = [[float(a.velocity.x) * 0.6, float(a.velocity.y) * 0.6, 0.0] for a in humans]
            colors = [WALKING if int(getattr(a, "animation_state", 1)) != 0 or math.hypot(float(a.velocity.x), float(a.velocity.y)) > 0.05 else IDLE for a in humans]
            labels = [f"{a.name or f'ped_{a.agent_id}'} ({a.agent_type})" if getattr(a, "agent_type", "") else (str(a.name) or f"ped_{a.agent_id}") for a in humans]
        else:
            ids = [int(v) for v in getattr(msg, "agent_id", ())]
            xs = [float(v) for v in getattr(msg, "x", ())]
            ys = [float(v) for v in getattr(msg, "y", ())]
            vxs = [float(v) for v in getattr(msg, "vx", ())]
            vys = [float(v) for v in getattr(msg, "vy", ())]
            kinds = [int(v) for v in getattr(msg, "kind", ())]
            anims = [int(v) for v in getattr(msg, "animation_state", ())]
            idxs = [i for i in range(len(ids)) if (kinds[i] if i < len(kinds) else 0) == 0]
            if not idxs:
                self.stream.log(entity, rr.Clear(recursive=True), stamp=stamp)
                return
            centers = [[xs[i], ys[i], RADIUS] for i in idxs]
            origins = [[xs[i], ys[i], HEIGHT * 0.6] for i in idxs]
            vectors = [[vxs[i] * 0.6, vys[i] * 0.6, 0.0] for i in idxs]
            colors = [WALKING if (anims[i] if i < len(anims) else (1 if math.hypot(vxs[i], vys[i]) > 0.05 else 0)) != 0 else IDLE for i in idxs]
            labels = []
            for i in idxs:
                aid = ids[i]
                mname, mtype = self.agent_meta.get(aid, ("", ""))
                base = mname.rsplit("/", 1)[-1] if mname else f"ped_{aid}"
                labels.append(f"{base} ({mtype})" if mtype else base)

        frame = in_frame(frame_id)
        self.stream.log(
            f"{entity}/bodies",
            rr.Capsules3D(
                lengths=[HEIGHT - 2 * RADIUS] * len(centers),
                radii=[RADIUS] * len(centers),
                translations=centers,
                colors=colors,
                labels=labels,
                fill_mode="solid",
            ),
            *frame,
            stamp=stamp,
        )
        self.stream.log(
            f"{entity}/headings",
            rr.Arrows3D(origins=origins, vectors=vectors, colors=[WALKING]),
            *frame,
            stamp=stamp,
        )

    def _world_layout(self, world_name: str) -> _WorldLayout:
        cached = self.world_cache.get(world_name)
        if cached is None:
            cached = _load_world_layout(world_name, self.mcap_path)
            self.world_cache[world_name] = cached
        return cached

    def _semantics_frame(self) -> str:
        env_map = f"env_{self.env_id}/map"
        if env_map in self.tf_children:
            return env_map
        return "map"

    def on_semantics(self, msg: object) -> None:
        stamp = _to_time(getattr(msg, "stamp", None))
        world_name = str(getattr(msg, "world", "") or "")
        layout = self._world_layout(world_name)
        sem_frame = self._semantics_frame()
        if not self.has_map_grid and not self.walls_logged and layout.walls:
            self.walls_logged = True
            self.note_frame(sem_frame)
            walls = world_lines(layout.walls, [(75, 80, 90)] * len(layout.walls))
            self.stream.fixed(f"{env_root(self.env_id)}/world_walls", walls, *in_frame(sem_frame))
            self.world.add(sem_frame, walls)

        door_centers: list[list[float]] = []
        door_sizes: list[list[float]] = []
        door_quats: list[rr.Quaternion] = []
        door_colors: list[tuple[int, int, int]] = []
        door_labels: list[str] = []

        elev_centers: list[list[float]] = []
        elev_sizes: list[list[float]] = []
        elev_colors: list[tuple[int, int, int]] = []
        elev_labels: list[str] = []

        for ent in getattr(msg, "entities", ()):
            kind = str(getattr(ent, "kind", ""))
            if kind not in ("door", "elevator"):
                continue
            raw_name = str(getattr(ent, "entity", ""))
            short = re.sub(r"^env_\d+/", "", raw_name)
            discrete = {str(k): str(v) for k, v in zip(getattr(ent, "discrete_names", ()), getattr(ent, "discrete_values", ()), strict=False)}
            continuous = {str(k): float(v) for k, v in zip(getattr(ent, "continuous_names", ()), getattr(ent, "continuous_values", ()), strict=False)}
            predicates = {str(k): bool(v) for k, v in zip(getattr(ent, "predicate_names", ()), getattr(ent, "predicate_values", ()), strict=False)}

            if kind == "door":
                state_str = str(discrete.get("state", "open" if predicates.get("open") else "closed"))
                progress = continuous.get("progress", 1.0 if predicates.get("open") else 0.0)
                is_open = predicates.get("open", False) or state_str == "open" or progress >= 0.95
                in_transit = predicates.get("in_transit", False) or state_str in ("opening", "closing")
                color = (50, 210, 90) if is_open else ((255, 200, 50) if in_transit else (235, 130, 30))

                span = layout.doors.get(short) or layout.doors.get(short.rsplit("/", 1)[0])
                if span is None and {"x0", "y0", "x1", "y1"} <= continuous.keys():
                    span = ((continuous["x0"], continuous["y0"]), (continuous["x1"], continuous["y1"]))
                elif span is None and {"x", "y"} <= continuous.keys():
                    half_w = 0.5 * continuous.get("width", 1.2)
                    yaw = continuous.get("yaw", 0.0)
                    dx, dy = half_w * math.cos(yaw), half_w * math.sin(yaw)
                    span = ((continuous["x"] - dx, continuous["y"] - dy), (continuous["x"] + dx, continuous["y"] + dy))

                if span is not None:
                    (x0, y0), (x1, y1) = span
                    length = max(math.hypot(x1 - x0, y1 - y0), 0.3)
                    yaw = math.atan2(y1 - y0, x1 - x0)
                    leaf_len = max(length * (1.0 - 0.75 * max(0.0, min(1.0, progress))), 0.18)
                    shift = 0.5 * (length - leaf_len)
                    cx = 0.5 * (x0 + x1) - shift * math.cos(yaw)
                    cy = 0.5 * (y0 + y1) - shift * math.sin(yaw)
                    door_centers.append([cx, cy, 1.05])
                    door_sizes.append([leaf_len, 0.12, 2.1])
                    door_quats.append(rr.Quaternion(xyzw=[0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)]))
                    door_colors.append(color)
                    door_labels.append(f"{short.rsplit('/', 1)[0]} ({state_str})")
            elif kind == "elevator":
                in_transit = predicates.get("in_transit", False)
                occ = int(round(continuous.get("occupants", float(len(getattr(ent, "members", ()))))))
                color = (245, 170, 40) if in_transit else (40, 200, 180)
                box = layout.elevators.get(short) or layout.elevators.get(short.rsplit("/", 1)[0])
                if box is None and {"x", "y"} <= continuous.keys():
                    box = (continuous["x"], continuous["y"], continuous.get("width", 2.0), continuous.get("depth", 2.0))
                if box is not None:
                    cx, cy, w, d = box
                    elev_centers.append([cx, cy, 1.15])
                    elev_sizes.append([w, d, 2.3])
                    elev_colors.append(color)
                    state_tag = "moving" if in_transit else "idle"
                    elev_labels.append(f"{short.rsplit('/', 1)[0]} ({state_tag}, occ={occ})")

        if door_centers:
            self.note_frame(sem_frame)
            self.stream.log(
                f"{env_root(self.env_id)}/semantics/doors",
                rr.Boxes3D(
                    fill_mode="solid",
                    centers=door_centers,
                    sizes=door_sizes,
                    quaternions=door_quats,
                    colors=door_colors,
                    labels=door_labels,
                ),
                *in_frame(sem_frame),
                stamp=stamp,
            )
        if elev_centers:
            self.note_frame(sem_frame)
            self.stream.log(
                f"{env_root(self.env_id)}/semantics/elevators",
                rr.Boxes3D(
                    fill_mode="majorwireframe",
                    centers=elev_centers,
                    sizes=elev_sizes,
                    colors=elev_colors,
                    labels=elev_labels,
                ),
                *in_frame(sem_frame),
                stamp=stamp,
            )

    def bind_channel(self, channel: Channel, schema: Schema | None, *, has_agent_states: bool) -> bool:
        """Subscribe handlers on `self.node` for `channel`; return whether messages on `channel` should be read."""
        if schema is None or schema.name in _SKIP_SCHEMAS:
            return False
        topic = _norm_topic(channel.topic)
        robot_name, sub = _split_topic(topic)
        if sub in ("humans/tf", "humans/tf_static"):
            return False

        sname = schema.name
        if sname == "tf2_msgs/msg/TFMessage":
            if sub.endswith("tf_static") or topic.endswith("/tf_static"):
                self.node.create_subscription(TFMessage, topic, self.on_tf_static, 100)
            else:
                self.node.create_subscription(TFMessage, topic, _TFSubscriber(self), 100)
            return True

        if sname in ("arena_runtime_msgs/msg/RobotFleet", "task_generator_msgs/msg/RobotFleet"):
            self.node.create_subscription(object, topic, self.on_robot_fleet, 1)
            return True

        if sname == "arena_runtime_msgs/msg/SemanticSnapshot":
            self.node.create_subscription(object, topic, self.stream.subscriber(topic, self.on_semantics), 1)
            return True

        # the crowd is recorded twice, agent_states being flat arrays that decode ~100 times as fast as arena_peds
        if sname == "arena_people_msgs/msg/Pedestrians":
            if has_agent_states:
                return False
            entity = display_path(self.env_id, None, "pedestrians")

            def _on_peds(msg: Pedestrians, ent: str = entity) -> None:
                self.note_frame(str(msg.header.frame_id))
                log_pedestrians(self.stream, ent, msg)

            self.node.create_subscription(Pedestrians, topic, self.stream.subscriber(topic, _on_peds), 5)
            return True

        if sname == "arena_humansim_msgs/msg/AgentMeta":
            self.node.create_subscription(object, topic, self.stream.subscriber(topic, self.on_agent_meta), 1)
            return True

        if sname in _AGENT_STATES_SCHEMAS:
            entity = display_path(self.env_id, None, "pedestrians")
            self.node.create_subscription(
                object,
                topic,
                self.stream.subscriber(topic, lambda msg, ent=entity: self.on_agent_frame(ent, msg)),
                5,
            )
            return True

        if sname == "nav_msgs/msg/OccupancyGrid":
            is_costmap = "costmap" in sub or sub in ("door_mask", "flow_grid")
            if not is_costmap:
                self.has_map_grid = True
            style = StyleSpec(extra={"rviz": {"Color Scheme": "costmap"}}) if is_costmap else StyleSpec()
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            dname = sub or "map"
            self._invoke_renderer(DisplayKind.MAP, dname, topic, sname, style, rdesc)
            self.node.create_subscription(object, topic, self.stream.subscriber((topic, "frame"), self.note_msg_frame), 5)
            return True

        if sname == "geometry_msgs/msg/PoseStamped":
            rstate = self.robot(robot_name)
            if sub == "goal_pose" or topic.endswith("/goal_pose"):
                self.node.create_subscription(object, topic, lambda msg, rs=rstate: self.on_goal_pose(rs, msg), 10)
                return True
            if sub == "task_pose" or topic.endswith("/task_pose"):
                self.node.create_subscription(
                    object,
                    topic,
                    self.stream.subscriber(topic, lambda msg, rs=rstate: self.on_task_pose(rs, msg)),
                    10,
                )
                return True
            rdesc = rstate.descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.POSE, sub or "pose", topic, sname, StyleSpec(), rdesc)
            self.node.create_subscription(object, topic, self.stream.subscriber((topic, "frame"), self.note_msg_frame), 5)
            return True

        if sname == "nav_msgs/msg/Path":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            color = (60, 160, 255) if "local" in sub else (0, 210, 90)
            style = StyleSpec(color=color, line_width=0.05)
            self._invoke_renderer(DisplayKind.PATH, sub or "plan", topic, sname, style, rdesc)
            self.node.create_subscription(object, topic, self.stream.subscriber((topic, "frame"), self.note_msg_frame), 5)
            return True

        if sname == "nav_msgs/msg/Odometry":
            if "_controller/" in sub:
                return False
            rstate = self.robot(robot_name)
            rdesc = rstate.descriptor if robot_name else None
            style = StyleSpec(color=rstate.color)
            self._invoke_renderer(DisplayKind.ODOM, sub or "odom", topic, sname, style, rdesc)
            self.series.add("speed")
            self.node.create_subscription(
                object,
                topic,
                self.stream.subscriber((topic, "augment"), lambda msg, rs=rstate: self.on_odom_augment(rs, msg)),
                10,
            )
            return True

        if sname == "sensor_msgs/msg/LaserScan":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.LASER_SCAN, sub or "scan", topic, sname, StyleSpec(), rdesc)
            self.node.create_subscription(object, topic, self.stream.subscriber((topic, "frame"), self.note_msg_frame), 5)
            return True

        if sname == "sensor_msgs/msg/PointCloud2":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.POINTS_3D, sub or "points", topic, sname, StyleSpec(), rdesc)
            self.node.create_subscription(object, topic, self.stream.subscriber((topic, "frame"), self.note_msg_frame), 5)
            return True

        if sname == "sensor_msgs/msg/Image":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.IMAGE, sub or "image", topic, sname, StyleSpec(), rdesc)
            return True

        if sname == "sensor_msgs/msg/Imu":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.IMU, sub or "imu", topic, sname, StyleSpec(), rdesc)
            return True

        if sname == "geometry_msgs/msg/PolygonStamped":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.POLYGON, sub or "polygon", topic, sname, StyleSpec(), rdesc)
            self.node.create_subscription(object, topic, self.stream.subscriber((topic, "frame"), self.note_msg_frame), 5)
            return True

        if sname == "visualization_msgs/msg/MarkerArray":
            rdesc = self.robot(robot_name).descriptor if robot_name else None
            self._invoke_renderer(DisplayKind.MARKER_ARRAY, sub or "markers", topic, sname, StyleSpec(), rdesc)
            return True

        if sname in ("geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped"):
            rstate = self.robot(robot_name)
            self.robots_with_cmd_vel.add(rstate.name)
            self.series.add("speed")
            self.node.create_subscription(
                object,
                topic,
                self.stream.subscriber(topic, lambda msg, rs=rstate: self.on_cmd_vel(rs, msg)),
                10,
            )
            return True

        if sname == "arena_robots_msgs/msg/Power":
            rstate = self.robot(robot_name)
            self.series.add("power")
            self.node.create_subscription(
                object,
                topic,
                self.stream.subscriber(topic, lambda msg, rs=rstate: self.on_power(rs, msg)),
                10,
            )
            return True

        if sname == "arena_robots_msgs/msg/CollisionEvents":
            rstate = self.robot(robot_name)
            self.series.add("collisions")
            self.node.create_subscription(object, topic, lambda msg, rs=rstate: self.on_collisions(rs, msg), 10)
            return True

        return False

    def _invoke_renderer(
        self,
        kind: DisplayKind,
        name: str,
        topic: str,
        topic_type: str,
        style: StyleSpec,
        robot: RobotDescriptor | None,
    ) -> None:
        renderer = REGISTRY.get(kind)
        if renderer is None:
            return
        display = AdapterDisplay(
            name=name,
            topic=topic,
            topic_type=topic_type,
            kind=kind.value,
            style_json=style.to_json(),
        )
        renderer(display, robot, self.ctx)
        label = name if robot is None else f"{robot.name}/{name}"
        self.dispatched.append((kind, display_path(self.env_id, robot, name), label))

    def telemetry_series(self) -> list[tuple[str, str]]:
        """The plots of the bound channels, known before any message is read so the blueprint can go first."""
        root = env_root(self.env_id)
        plots = (("speed", "speed_mps", "Speed (m/s)"), ("power", "power_w", "Power (W)"), ("collisions", "collisions", "Collisions"))
        return [(f"{root}/telemetry/{path}", name) for key, path, name in plots if key in self.series]

    def finalize_frames(self) -> None:
        for frame in sorted(self.used_frames):
            self.tf_mirror.ensure_root(frame)
        self.tf_mirror.flush_roots()


def _build_rrd(mcap_path: Path, out_rrd_path: Path, max_rate_hz: float, progress: Callable[[float], None] | None = None) -> None:
    clock = _SimClock()
    node = ReplayNode(clock)
    decoders = _DecoderCache()

    with mcap_path.open("rb") as fh:
        reader = make_reader(fh)
        summary = reader.get_summary()
        channels_by_id: dict[int, Channel] = dict(summary.channels) if summary is not None else {}
        schemas_by_id: dict[int, Schema] = dict(summary.schemas) if summary is not None else {}
        counts: dict[int, int] = dict(summary.statistics.channel_message_counts) if (summary is not None and summary.statistics is not None) else {}
        t_first, t_last = (summary.statistics.message_start_time, summary.statistics.message_end_time) if (summary is not None and summary.statistics is not None) else (0, 0)

        env_id = _detect_env_id([ch.topic for ch in channels_by_id.values()])
        rec = rr.RecordingStream(f"arena_replay_{mcap_path.stem}", make_default=False)
        rec.save(str(out_rrd_path))
        try:
            stream = Stream(rec, max_rate_hz, sim_now=lambda: clock.sim_s, clock=lambda: clock.rate_s)
            session = _ReplaySession(mcap_path, rec, stream, node, env_id)

            has_agent_states = any(schemas_by_id.get(ch.schema_id) is not None and cast(Schema, schemas_by_id[ch.schema_id]).name in _AGENT_STATES_SCHEMAS and counts.get(cid, 1) > 0 for cid, ch in channels_by_id.items())

            wanted_topics: set[str] | None = None
            bound_channels: set[int] = set()
            if channels_by_id:
                wanted_topics = set()
                for cid, ch in channels_by_id.items():
                    if counts and counts.get(cid, 0) == 0:
                        continue
                    sc = schemas_by_id.get(ch.schema_id)
                    if session.bind_channel(ch, sc, has_agent_states=has_agent_states):
                        wanted_topics.add(ch.topic)
                        bound_channels.add(cid)

            if wanted_topics is not None:
                rr.send_blueprint(blueprint(session.dispatched, series=session.telemetry_series()), recording=rec)

            last_flush_s = -float("inf")
            if wanted_topics is not None and not wanted_topics:
                iterator = iter(())
            else:
                iterator = reader.iter_messages(topics=wanted_topics, log_time_order=True)

            reported = time.monotonic()
            for schema, channel, message in iterator:
                if progress is not None and t_last > t_first and time.monotonic() - reported >= _PROGRESS_PERIOD_S:
                    reported = time.monotonic()
                    progress(min(max((message.log_time - t_first) / (t_last - t_first), 0.0), 1.0))
                if wanted_topics is None and channel.id not in bound_channels:
                    bound_channels.add(channel.id)
                    session.bind_channel(channel, schema, has_agent_states=has_agent_states)
                clock.advance(message.log_time)
                if stream.period > 0.0 and clock.rate_s - last_flush_s >= stream.period:
                    stream.flush()
                    last_flush_s = clock.rate_s
                node.fire_timers()
                node.dispatch(channel.topic, decoders.for_schema(schema), message.data)

            if stream.period > 0.0:
                clock.rate_s += stream.period
            stream.flush()
            node.fire_timers()
            session.finalize_frames()
            # Again at the end when it learnt something: the channels bound on the way, the world's box for the 3D view's eye.
            world = session.world.resolve(session.tf_mirror.to_root)
            if wanted_topics is None or world is not None:
                rr.send_blueprint(blueprint(session.dispatched, series=session.telemetry_series(), world=world), recording=rec)
        finally:
            rec.flush()
            rec.disconnect()
