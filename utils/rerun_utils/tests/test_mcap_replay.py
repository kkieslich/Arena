from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("rclpy")
pytest.importorskip("mcap")

from arena_humansim_msgs.msg import AgentFrame, AgentMeta
from arena_people_msgs.msg import Pedestrian, Pedestrians
from arena_robots_msgs.msg import CollisionEvent, CollisionEvents, Power
from arena_runtime_msgs.msg import RobotDescriptor, RobotFleet, RobotState, SemanticEntityState, SemanticSnapshot
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from mcap.writer import Writer
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from rclpy.serialization import deserialize_message, serialize_message
from rerun.chunk import RrdReader
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

from rerun_utils.mcap_replay import SCHEMA_VERSION, ensure_episode_rrd, resolve_episode_mcap
from rerun_utils.scene import Bounds
from rerun_utils.scripts import mcap_to_rrd
from rerun_utils.stream import TIMELINE

NS = 1_000_000_000


def _stamp(t_s: float) -> Time:
    sec = int(t_s)
    nanosec = int(round((t_s - sec) * NS))
    return Time(sec=sec, nanosec=nanosec)


def _tf_stamped(parent: str, child: str, x: float, y: float, yaw: float, t_s: float) -> TransformStamped:
    t = TransformStamped()
    t.header.frame_id = parent
    t.header.stamp = _stamp(t_s)
    t.child_frame_id = child
    t.transform.translation.x = x
    t.transform.translation.y = y
    t.transform.rotation.z = math.sin(0.5 * yaw)
    t.transform.rotation.w = math.cos(0.5 * yaw)
    return t


def _write_synthetic_episode(ep_dir: Path, *, use_agent_states: bool = False, use_arena_peds: bool = True, with_map: bool = True) -> Path:
    ep_dir.mkdir(parents=True, exist_ok=True)
    mcap_path = ep_dir / f"{ep_dir.name}.mcap"
    with mcap_path.open("wb") as fh:
        writer = Writer(fh)
        writer.start()
        channels: dict[tuple[str, str], int] = {}

        def emit(topic: str, schema_name: str, msg: object, t_s: float) -> None:
            key = (topic, schema_name)
            if key not in channels:
                sid = writer.register_schema(name=schema_name, encoding="ros2msg", data=b"")
                channels[key] = writer.register_channel(topic=topic, message_encoding="cdr", schema_id=sid)
            t_ns = int(round(t_s * NS))
            writer.add_message(
                channel_id=channels[key],
                log_time=t_ns,
                publish_time=t_ns,
                data=serialize_message(msg),
            )

        emit(
            "/tf_static",
            "tf2_msgs/msg/TFMessage",
            TFMessage(
                transforms=[
                    _tf_stamped("world", "map", 0.0, 0.0, 0.0, 1.0),
                    _tf_stamped("jackal/base_link", "jackal/laser", 0.12, 0.0, 0.0, 1.0),
                ]
            ),
            1.0,
        )

        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.header.stamp = _stamp(1.0)
        grid.info.width = 8
        grid.info.height = 8
        grid.info.resolution = 0.5
        grid.info.origin.orientation.w = 1.0
        grid.data = [100 if (r in (0, 7) or c in (0, 7)) else 0 for r in range(8) for c in range(8)]
        if with_map:
            emit("/map", "nav_msgs/msg/OccupancyGrid", grid, 1.0)

        fleet = RobotFleet(
            robots=[
                RobotState(
                    descriptor=RobotDescriptor(
                        name="jackal",
                        model="jackal",
                        ns="/jackal",
                        frame="jackal",
                        base_frame="jackal/base_link",
                    )
                )
            ]
        )
        emit("/state/robots", "arena_runtime_msgs/msg/RobotFleet", fleet, 1.0)

        if use_agent_states:
            meta = AgentMeta(agent_id=[7], name=[""], agent_type=["elderly"], source_name=["gate"])
            emit("/agent_meta", "arena_humansim_msgs/msg/AgentMeta", meta, 1.0)

        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = _stamp(1.0)
        goal.pose.position.x = 3.2
        goal.pose.position.y = 2.8
        goal.pose.orientation.w = 1.0
        emit("/jackal/goal_pose", "geometry_msgs/msg/PoseStamped", goal, 1.0)

        for step in range(10):
            t_s = 1.0 + step * 0.2
            rx = 0.5 + step * 0.25
            ry = 0.5 + 0.15 * math.sin(step * 0.4)
            yaw = 0.1 * step

            emit(
                "/tf",
                "tf2_msgs/msg/TFMessage",
                TFMessage(
                    transforms=[
                        _tf_stamped("map", "jackal/odom", 0.0, 0.0, 0.0, t_s),
                        _tf_stamped("jackal/odom", "jackal/base_link", rx, ry, yaw, t_s),
                    ]
                ),
                t_s,
            )

            plan = NavPath()
            plan.header.frame_id = "map"
            plan.header.stamp = _stamp(t_s)
            p0, p1 = PoseStamped(), PoseStamped()
            p0.pose.position.x, p0.pose.position.y, p0.pose.orientation.w = rx, ry, 1.0
            p1.pose.position.x, p1.pose.position.y, p1.pose.orientation.w = 3.2, 2.8, 1.0
            plan.poses = [p0, p1]
            emit("/jackal/plan", "nav_msgs/msg/Path", plan, t_s)

            scan = LaserScan()
            scan.header.frame_id = "jackal/laser"
            scan.header.stamp = _stamp(t_s)
            scan.angle_min = -0.5
            scan.angle_max = 0.5
            scan.angle_increment = 0.25
            scan.range_min = 0.1
            scan.range_max = 10.0
            scan.ranges = [1.2, 1.4, 1.5, 1.3, 1.1]
            emit("/jackal/scan", "sensor_msgs/msg/LaserScan", scan, t_s)

            cmd = Twist()
            cmd.linear.x = 0.6 + 0.05 * step
            cmd.linear.y = 0.1
            emit("/jackal/cmd_vel", "geometry_msgs/msg/Twist", cmd, t_s)

            pwr = Power()
            pwr.header.stamp = _stamp(t_s)
            pwr.total_power_w = 42.0 + step * 1.5
            emit("/jackal/power_publisher/power", "arena_robots_msgs/msg/Power", pwr, t_s)

            sem = SemanticSnapshot()
            sem.stamp = _stamp(t_s)
            sem.env_id = 0
            sem.world = "synthetic_world"
            door = SemanticEntityState(
                entity="env_0/main_door/0",
                kind="door",
                discrete_names=["state"],
                discrete_values=["open" if step >= 5 else "closed"],
                continuous_names=["progress", "x0", "y0", "x1", "y1"],
                continuous_values=[1.0 if step >= 5 else 0.0, 2.0, 1.0, 2.0, 2.2],
                predicate_names=["open"],
                predicate_values=[step >= 5],
            )
            elev = SemanticEntityState(
                entity="env_0/lift_a/0",
                kind="elevator",
                continuous_names=["occupants", "x", "y", "width", "depth"],
                continuous_values=[1.0, 3.0, 3.0, 1.8, 1.8],
                predicate_names=["in_transit"],
                predicate_values=[step < 3],
            )
            sem.entities = [door, elev]
            emit("/state/semantics", "arena_runtime_msgs/msg/SemanticSnapshot", sem, t_s)

            coll = CollisionEvents()
            coll.header.frame_id = "map"
            coll.header.stamp = _stamp(t_s)
            if step == 4:
                ev = CollisionEvent(kind="pedestrian", obstacle_id="ped_7", distance=0.01)
                ev.obstacle_position.x = rx + 0.2
                ev.obstacle_position.y = ry
                coll.events = [ev]
            emit("/jackal/collision_events", "arena_robots_msgs/msg/CollisionEvents", coll, t_s)

            if use_agent_states:
                af = AgentFrame()
                af.header.frame_id = "map"
                af.header.stamp = _stamp(t_s)
                af.agent_id = [7]
                af.x = [1.5 + 0.1 * step]
                af.y = [2.0]
                af.theta = [0.0]
                af.vx = [0.5]
                af.vy = [0.0]
                af.kind = [0]
                af.animation_state = [1]
                emit("/agent_states", "arena_humansim_msgs/msg/AgentFrame", af, t_s)
            if use_arena_peds:
                ped = Pedestrian()
                ped.id = 7
                ped.name = "alice"
                ped.agent_type = "adult"
                ped.animation_state = Pedestrian.WALKING
                ped.pose.position.x = 1.5 + 0.1 * step
                ped.pose.position.y = 2.0
                ped.pose.orientation.w = 1.0
                ped.twist.linear.x = 0.5
                peds = Pedestrians(pedestrians=[ped])
                peds.header.frame_id = "map"
                peds.header.stamp = _stamp(t_s)
                emit("/arena_peds", "arena_people_msgs/msg/Pedestrians", peds, t_s)

        writer.finish()
    return mcap_path


def _read_entity_summary(rrd_path: Path) -> tuple[dict[str, int], dict[str, int]]:
    static_rows: dict[str, int] = {}
    temporal_rows: dict[str, int] = {}
    for chunk in RrdReader(rrd_path).stream():
        if chunk.is_static:
            static_rows[chunk.entity_path] = static_rows.get(chunk.entity_path, 0) + max(chunk.num_rows, 1)
        elif TIMELINE in chunk.timeline_names:
            temporal_rows[chunk.entity_path] = temporal_rows.get(chunk.entity_path, 0) + chunk.num_rows
    return static_rows, temporal_rows


def test_resolve_episode_mcap_accepts_directory_and_direct_file(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_000"
    mcap_path = _write_synthetic_episode(ep_dir)
    assert resolve_episode_mcap(ep_dir) == mcap_path
    assert resolve_episode_mcap(mcap_path) == mcap_path

    txt = tmp_path / "notes.txt"
    txt.write_text("x")
    with pytest.raises(ValueError, match="expected .mcap"):
        resolve_episode_mcap(txt)
    with pytest.raises(FileNotFoundError):
        resolve_episode_mcap(tmp_path / "missing_episode")


def test_synthetic_mcap_renders_all_layers_across_sim_time(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_001"
    _write_synthetic_episode(ep_dir, use_agent_states=False)

    rrd_path = ensure_episode_rrd(ep_dir, max_rate_hz=20.0)
    assert rrd_path == ep_dir / "episode_001.rrd"
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0
    meta_path = ep_dir / "episode_001.rrd.meta.json"
    assert meta_path.is_file()

    static_rows, temporal_rows = _read_entity_summary(rrd_path)

    # Static map, TF roots, static TF, and robot chassis
    assert "/env_0/map" in static_rows
    assert "/env_0/tf_roots/world" in static_rows
    assert "/env_0/tf/map" in static_rows
    assert "/env_0/robots/jackal/chassis" in static_rows
    assert "/env_0/robots/jackal/chassis/heading" in static_rows

    # Multi-timestamp temporal streams on sim_time confirming simulated clock did not drop frames
    assert temporal_rows.get("/env_0/tf/jackal/base_link", 0) >= 8
    assert temporal_rows.get("/env_0/robots/jackal/scan", 0) >= 8
    assert temporal_rows.get("/env_0/robots/jackal/plan", 0) >= 8
    assert temporal_rows.get("/env_0/robots/jackal/trail/00000", 0) >= 8
    assert temporal_rows.get("/env_0/pedestrians/bodies", 0) >= 8
    assert temporal_rows.get("/env_0/pedestrians/headings", 0) >= 8
    assert temporal_rows.get("/env_0/robots/jackal/goal_pose/arrow", 0) >= 1
    assert temporal_rows.get("/env_0/robots/jackal/goal_pose/beacon", 0) >= 1
    assert temporal_rows.get("/env_0/semantics/doors", 0) >= 8
    assert temporal_rows.get("/env_0/semantics/elevators", 0) >= 8
    assert temporal_rows.get("/env_0/robots/jackal/collisions/active", 0) >= 1
    assert temporal_rows.get("/env_0/telemetry/speed_mps/jackal", 0) >= 8
    assert temporal_rows.get("/env_0/telemetry/power_w/jackal", 0) >= 8


def test_the_world_the_run_archived_gives_the_replay_its_walls_and_framing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rerun_utils.mcap_replay as replay

    # a suite's own world: only in <run>/worlds, not installed
    world_dir = tmp_path / "run" / "worlds" / "synthetic_world"
    world_dir.mkdir(parents=True)
    outline = {"path": [[0.0, -5.0], [100.0, -5.0], [100.0, 5.0], [0.0, 5.0]], "closed": True}
    (world_dir / "world.yaml").write_text(yaml.safe_dump({"format": "arena-world/2", "levels": [{"id": "0", "walls": [outline]}]}))
    ep_dir = tmp_path / "run" / "episodes" / "episode_000"
    _write_synthetic_episode(ep_dir, with_map=False)

    framed: list[Bounds | None] = []
    real_blueprint = replay.blueprint
    monkeypatch.setattr(replay, "blueprint", lambda *a, **k: (framed.append(k.get("world")), real_blueprint(*a, **k))[1])
    drawn: list[list[list[float]]] = []
    real_lines = replay.world_lines
    monkeypatch.setattr(replay, "world_lines", lambda strips, colors: (drawn.extend(strips), real_lines(strips, colors))[1])
    static_rows, _ = _read_entity_summary(ensure_episode_rrd(ep_dir))
    assert "/env_0/world_walls" in static_rows
    # all four sides, the one that closes the outline too
    assert len(drawn) == 4 and [0.0, 5.0, 0.0] in [p for strip in drawn for p in strip] and any({tuple(a), tuple(b)} == {(0.0, 5.0, 0.0), (0.0, -5.0, 0.0)} for a, b in drawn)
    assert framed[-1] is not None
    lo, hi = framed[-1]
    assert list(lo) == [0.0, -5.0, 0.0] and list(hi) == [100.0, 5.0, 0.0]


def test_agent_states_fallback_renders_pedestrians_when_arena_peds_excluded(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_002"
    _write_synthetic_episode(ep_dir, use_agent_states=True, use_arena_peds=False)
    rrd_path = ensure_episode_rrd(ep_dir, max_rate_hz=20.0)
    _, temporal_rows = _read_entity_summary(rrd_path)
    assert temporal_rows.get("/env_0/pedestrians/bodies", 0) >= 8
    assert temporal_rows.get("/env_0/pedestrians/headings", 0) >= 8


def test_a_crowd_recorded_twice_is_drawn_from_agent_states_only(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_010"
    _write_synthetic_episode(ep_dir, use_agent_states=True, use_arena_peds=True)
    labels: set[str] = set()
    for chunk in RrdReader(ensure_episode_rrd(ep_dir)).stream():
        batch = chunk.to_record_batch()
        if chunk.entity_path == "/env_0/pedestrians/bodies" and "Capsules3D:labels" in batch.schema.names:
            labels |= {label for row in batch.column("Capsules3D:labels").to_pylist() for label in row or ()}
    # alice is who arena_peds calls her; the engine left a flow's walker unnamed
    assert "flow_7 (elderly)" in labels and not any("alice" in label for label in labels)


def test_cache_hit_speed_and_invalidation_on_mtime_change(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_003"
    mcap_path = _write_synthetic_episode(ep_dir)
    rrd_path = ensure_episode_rrd(ep_dir, max_rate_hz=20.0)
    first_rrd_mtime = rrd_path.stat().st_mtime_ns

    # Warm up filesystem metadata cache, then assert < 5 ms cache hit.
    ensure_episode_rrd(ep_dir, max_rate_hz=20.0)
    t0 = time.perf_counter()
    cached = ensure_episode_rrd(ep_dir, max_rate_hz=20.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert cached == rrd_path
    assert elapsed_ms < 5.0
    assert rrd_path.stat().st_mtime_ns == first_rrd_mtime

    # Touching the .mcap mtime invalidates the cache and rebuilds atomically.
    st = mcap_path.stat()
    os.utime(mcap_path, ns=(st.st_atime_ns, st.st_mtime_ns + 2 * NS))
    rebuilt = ensure_episode_rrd(ep_dir, max_rate_hz=20.0)
    assert rebuilt == rrd_path
    assert rrd_path.stat().st_mtime_ns != first_rrd_mtime

    # So does a conversion by an older version of the code.
    meta_path = rrd_path.with_name(f"{rrd_path.name}.meta.json")
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()), "schema_version": SCHEMA_VERSION - 1}))
    rebuilt_mtime = rrd_path.stat().st_mtime_ns
    assert ensure_episode_rrd(ep_dir, max_rate_hz=20.0).stat().st_mtime_ns != rebuilt_mtime


def test_cli_mcap_to_rrd_prints_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ep_dir = tmp_path / "episode_004"
    _write_synthetic_episode(ep_dir)
    custom_out = tmp_path / "out" / "custom.rrd"
    rc = mcap_to_rrd.main([str(ep_dir), "--out", str(custom_out), "--max-rate-hz", "15"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == str(custom_out)
    assert custom_out.is_file() and custom_out.stat().st_size > 0


def test_reverse_topological_tf_does_not_emit_transient_tf_roots(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_005"
    ep_dir.mkdir()
    mcap_path = ep_dir / "episode_005.mcap"
    with mcap_path.open("wb") as fh:
        writer = Writer(fh)
        writer.start()
        sid = writer.register_schema(name="tf2_msgs/msg/TFMessage", encoding="ros2msg", data=b"")
        cid = writer.register_channel(topic="/tf_static", message_encoding="cdr", schema_id=sid)

        # Leaf transform arrives BEFORE its parent's transform (reverse-topological order).
        first = TFMessage(transforms=[_tf_stamped("env_0/jackal/mid_mount", "env_0/jackal/front_laser", 0.12, 0.0, 0.0, 1.0)])
        second = TFMessage(transforms=[_tf_stamped("env_0/jackal/chassis_link", "env_0/jackal/mid_mount", 0.0, 0.0, 0.0, 1.0)])
        writer.add_message(channel_id=cid, log_time=1 * NS, publish_time=1 * NS, data=serialize_message(first))
        writer.add_message(channel_id=cid, log_time=2 * NS, publish_time=2 * NS, data=serialize_message(second))
        writer.finish()

    rrd_path = ensure_episode_rrd(ep_dir)
    all_entities = {chunk.entity_path for chunk in RrdReader(rrd_path).stream()}
    assert "/env_0/tf/env_0/jackal/front_laser" in all_entities
    assert "/env_0/tf/env_0/jackal/mid_mount" in all_entities
    assert "/env_0/tf_roots/env_0/jackal/chassis_link" in all_entities
    assert "/env_0/tf_roots/env_0/jackal/mid_mount" not in all_entities


def _write_crowd_episode(ep_dir: Path, *, steps: int, step_m: float = 0.1) -> Path:
    """A robot driving straight on /tf next to a crowd whose agents publish their own `<agent>/base_link` frames."""
    ep_dir.mkdir(parents=True, exist_ok=True)
    mcap_path = ep_dir / f"{ep_dir.name}.mcap"
    with mcap_path.open("wb") as fh:
        writer = Writer(fh)
        writer.start()
        tf_sid = writer.register_schema(name="tf2_msgs/msg/TFMessage", encoding="ros2msg", data=b"")
        tf_cid = writer.register_channel(topic="tf", message_encoding="cdr", schema_id=tf_sid)
        fleet_sid = writer.register_schema(name="arena_runtime_msgs/msg/RobotFleet", encoding="ros2msg", data=b"")
        fleet_cid = writer.register_channel(topic="/arena/env_0/state/robots", message_encoding="cdr", schema_id=fleet_sid)
        fleet = RobotFleet(robots=[RobotState(descriptor=RobotDescriptor(name="jackal", model="jackal", ns="/env_0/jackal", frame="env_0/jackal", base_frame="env_0/jackal/base_link"))])
        writer.add_message(channel_id=fleet_cid, log_time=1 * NS, publish_time=1 * NS, data=serialize_message(fleet))
        for step in range(steps):
            t_s = 1.0 + step * 0.1
            transforms = [
                _tf_stamped("map", "env_0/jackal/odom", 0.0, 0.0, 0.0, t_s),
                _tf_stamped("env_0/jackal/odom", "env_0/jackal/base_link", step * step_m, 0.0, 0.0, t_s),
                *(_tf_stamped("map", f"env_0/flow_{k}/base_link", k + 0.01 * step, 1.0, 0.0, t_s) for k in range(20)),
                *(_tf_stamped("map", f"{100 + k}/base_link", float(k), 2.0 + 0.01 * step, 0.0, t_s) for k in range(20)),
            ]
            t_ns = int(round(t_s * NS))
            writer.add_message(channel_id=tf_cid, log_time=t_ns, publish_time=t_ns, data=serialize_message(TFMessage(transforms=transforms)))
        writer.finish()
    return mcap_path


def test_crowd_tf_frames_are_neither_robots_nor_mirrored(tmp_path: Path) -> None:
    ep_dir = tmp_path / "episode_006"
    _write_crowd_episode(ep_dir, steps=40)
    entities = {chunk.entity_path for chunk in RrdReader(ensure_episode_rrd(ep_dir)).stream()}
    robots = {path.split("/")[3] for path in entities if path.startswith("/env_0/robots/")}
    assert robots == {"jackal"}
    assert "/env_0/tf/env_0/jackal/base_link" in entities
    assert "/env_0/tf/env_0/jackal/odom" in entities
    assert not any("flow_" in path or "/tf/1" in path for path in entities)


def test_trail_size_grows_linearly_with_its_length(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rerun_utils.mcap_replay as replay

    logged: list[int] = []
    real_strips = replay.rr.LineStrips3D

    def counting_strips(strips: list[list[tuple[float, float, float]]], **kwargs: object) -> object:
        logged.append(sum(len(strip) for strip in strips))
        return real_strips(strips, **kwargs)

    monkeypatch.setattr(replay.rr, "LineStrips3D", counting_strips)

    def trail_points(steps: int) -> int:
        logged.clear()
        ep_dir = tmp_path / f"episode_{steps:04d}"
        _write_crowd_episode(ep_dir, steps=steps)
        ensure_episode_rrd(ep_dir, max_rate_hz=0.0)
        return sum(logged)

    short, long = trail_points(300), trail_points(1200)
    # every new point re-logs only the open segment of at most 100 points: 4x the trail is ~4x the points, not 16x
    assert 3.5 <= long / short <= 4.5
    assert long < 1200 * 101


def test_progress_reports_increasing_fractions_and_the_blueprint_goes_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rerun_utils.mcap_replay as replay

    ep_dir = tmp_path / "episode_007"
    _write_crowd_episode(ep_dir, steps=200)
    order: list[str] = []
    real_send, real_log = replay.rr.send_blueprint, replay.Stream.log
    monkeypatch.setattr(replay.rr, "send_blueprint", lambda *a, **k: (order.append("blueprint"), real_send(*a, **k))[1])
    monkeypatch.setattr(replay.Stream, "log", lambda self, *a, **k: (order.append("log"), real_log(self, *a, **k))[1])
    monkeypatch.setattr(replay, "_PROGRESS_PERIOD_S", 0.0)
    fractions: list[float] = []
    ensure_episode_rrd(ep_dir, progress=fractions.append)
    assert order[0] == "blueprint" and order.count("blueprint") == 1
    assert fractions and fractions == sorted(fractions)
    assert 0.0 <= fractions[0] and fractions[-1] <= 1.0 and fractions[-1] > 0.9


def test_recorded_tf_is_handled_once_per_message(tmp_path: Path) -> None:
    import rerun as rr

    from rerun_utils.mcap_replay import ReplayNode, _ReplaySession, _SimClock
    from rerun_utils.stream import Stream

    clock = _SimClock()
    node = ReplayNode(clock)
    rec = rr.RecordingStream("test_tf_once", make_default=False)
    session = _ReplaySession(tmp_path / "x.mcap", rec, Stream(rec, 20.0, sim_now=lambda: clock.sim_s, clock=lambda: clock.rate_s), node, 0)
    assert not node._subs
    from mcap.records import Channel, Schema

    schema = Schema(id=1, name="tf2_msgs/msg/TFMessage", encoding="ros2msg", data=b"")
    assert session.bind_channel(Channel(id=1, schema_id=1, topic="tf", message_encoding="cdr", metadata={}), schema, has_agent_states=False)
    assert session.bind_channel(Channel(id=2, schema_id=1, topic="tf_static", message_encoding="cdr", metadata={}), schema, has_agent_states=False)
    assert {topic: len(cbs) for topic, cbs in node._subs.items()} == {"/tf": 1, "/tf_static": 1}


def test_concurrent_builds_do_not_share_a_temp_file(tmp_path: Path) -> None:
    import concurrent.futures

    ep_dir = tmp_path / "episode_008"
    _write_crowd_episode(ep_dir, steps=100)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _: ensure_episode_rrd(ep_dir, force=True), range(2)))
    assert paths[0] == paths[1] and paths[0].stat().st_size > 0
    assert not list(ep_dir.glob(".*.tmp*"))


def test_cli_progress_lines_precede_the_rrd_path(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import rerun_utils.mcap_replay as replay

    monkeypatch.setattr(replay, "_PROGRESS_PERIOD_S", 0.0)
    ep_dir = tmp_path / "episode_009"
    _write_crowd_episode(ep_dir, steps=50)
    assert mcap_to_rrd.main([str(ep_dir), "--progress"]) == 0
    lines = capsys.readouterr().out.split()
    *progress, path = [line for line in " ".join(lines).replace("progress ", "progress=").split()]
    assert path == str(ep_dir / "episode_009.rrd")
    assert progress and all(item.startswith("progress=") for item in progress)


def test_a_crowds_tf_is_decoded_only_when_something_is_drawn_in_it(tmp_path: Path) -> None:
    import rerun as rr

    import rerun_utils.mcap_replay as replay
    from rerun_utils.stream import Stream

    clock = replay._SimClock()
    rec = rr.RecordingStream("test_crowd_tf", make_default=False)
    rec.save(str(tmp_path / "x.rrd"))
    session = replay._ReplaySession(tmp_path / "x.mcap", rec, Stream(rec, 0.0, sim_now=lambda: 1.0), replay.ReplayNode(clock), 0)
    tf = replay._TFSubscriber(session)
    decoded: list[float] = []

    def offer(t_s: float, x: float) -> None:
        def decode(raw: bytes) -> TFMessage:
            decoded.append(t_s)
            return deserialize_message(raw, TFMessage)

        clock.advance(int(t_s * NS))
        tf.offer_raw(decode, serialize_message(TFMessage(transforms=[_tf_stamped("map", f"env_0/flow_{k}/base_link", x, float(k), 0.0, t_s) for k in range(40)])))

    for t_s in (1.0, 1.1, 1.5, 2.0, 2.1):
        offer(t_s, t_s)
    assert decoded == [1.0, 2.0]  # one a second, so every frame of the crowd is known
    session.note_frame("map")  # what the crowd's frames hang in is no frame of theirs
    offer(2.2, 2.2)
    assert decoded == [1.0, 2.0]
    session.note_frame("env_0/flow_7/base_link")
    assert list(session.tf_mirror.to_root("env_0/flow_7/base_link")[1]) == [2.0, 7.0, 0.0]
    offer(2.3, 2.3)
    assert decoded == [1.0, 2.0, 2.3]
    assert list(session.tf_mirror.to_root("env_0/flow_7/base_link")[1]) == [2.3, 7.0, 0.0]
