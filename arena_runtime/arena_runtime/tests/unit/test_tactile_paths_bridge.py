"""Unit tests for tactile-guide lane bridging (Level.tactile_paths -> EnvironmentManager -> ArenaHumanSimulator -> SetTactilePaths)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("rclpy")

from arena_runtime.env.environment_manager import EnvironmentManager
from arena_runtime.env.realizer import Realizer
from arena_runtime.humans import Segment
from arena_runtime.humans.arena_humansim import arena_humansim as ahs_mod
from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
from arena_runtime.humans.utils import ObstacleLayer
from arena_runtime.shared import Position, Wall


@dataclass(frozen=True)
class _FakeTactilePath:
    name: str
    width: float
    path: list[Position]

    def segments(self) -> list[tuple[Position, Position]]:
        return list(zip(self.path, self.path[1:], strict=False))


class _FakeSetTactilePaths:
    class Request:
        def __init__(self) -> None:
            self.names: list[str] = []
            self.starts: list[Any] = []
            self.ends: list[Any] = []

    class Response:
        def __init__(self, success: bool = True, message: str = "ok") -> None:
            self.success = success
            self.message = message


class _RecordingClient:
    def __init__(self) -> None:
        self.requests: list[Any] = []

    async def call_timeout(self, request: Any, *_args: Any, **_kwargs: Any) -> Any:
        self.requests.append(request)
        return _FakeSetTactilePaths.Response(success=True, message="ok")


class _Logger:
    def get_child(self, _name: str) -> _Logger:
        return self

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_kw: None


def _make_humansim_adapter(realizer: Realizer) -> tuple[ArenaHumanSimulator, _RecordingClient, _RecordingClient]:
    sim = ArenaHumanSimulator.__new__(ArenaHumanSimulator)
    sim._realizer = realizer
    sim._NodeInterface__node = SimpleNamespace(get_logger=lambda: _Logger())  # type: ignore[attr-defined]
    sim._wall_pieces = {}
    sim._known_tactile_paths = ()
    walls_client = _RecordingClient()
    tactile_client = _RecordingClient()
    sim._add_walls_client = walls_client  # type: ignore[assignment]
    sim._set_tactile_paths_client = tactile_client  # type: ignore[assignment]
    return sim, walls_client, tactile_client


def test_tactile_paths_coordinate_transform_matches_walls_and_clears_on_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Realized tactile segments undergo the exact same (level_origin + env_offset -> _to_engine) transform as walls,
    and send empty arrays when cleared on world reset or replaced by an empty level."""
    srv_cls = ahs_mod.SetTactilePaths if ahs_mod.SetTactilePaths is not None else _FakeSetTactilePaths
    monkeypatch.setattr(ahs_mod, "SetTactilePaths", srv_cls)

    realizer = Realizer(
        Realizer._Configuration(x=5.225, y=5.300, prefix="env_0"),
        level_origins={"L0": (0.0, 0.0), "L1": (40.0, 12.0)},
    )
    sim, walls_client, tactile_client = _make_humansim_adapter(realizer)

    # Compare a wall on L1 from (2.0, 3.0) -> (8.0, 3.0) against a tactile guide path along the same coordinates!
    realized_wall = realizer.realize(Wall(start=Position(2.0, 3.0, 0.0), end=Position(8.0, 3.0, 0.0)), "L1")
    tp_l0 = _FakeTactilePath(
        name="spine",
        width=0.4,
        path=[Position(1.0, 1.5, 0.0), Position(5.0, 1.5, 0.0), Position(5.0, 6.5, 0.0)],
    )
    tp_l1 = _FakeTactilePath(
        name="upper_corridor",
        width=0.4,
        path=[Position(2.0, 3.0, 0.0), Position(8.0, 3.0, 0.0)],
    )

    segs: list[tuple[str, Segment]] = []
    for fid, tps in (("L0", [tp_l0]), ("L1", [tp_l1])):
        for tp in tps:
            raw = tp.segments()
            base = str(realizer.prefix(tp.name, fid))
            names = [base] if len(raw) == 1 else [f"{base}/{i}" for i in range(len(raw))]
            for sname, (p0, p1) in zip(names, raw, strict=True):
                r0 = realizer.realize(Position(p0.x, p0.y, 0.0), fid)
                r1 = realizer.realize(Position(p1.x, p1.y, 0.0), fid)
                segs.append((sname, ((r0.x, r0.y), (r1.x, r1.y))))

    async def _run() -> None:
        assert await sim._add_walls({"w_l1": realized_wall}) is True
        assert await sim.spawn_tactile_paths(segs) is True
        # Clearing on level change / reset sends empty arrays
        assert await sim.spawn_tactile_paths(()) is True

    asyncio.run(_run())

    assert len(walls_client.requests) == 1
    w_req = walls_client.requests[0]
    assert len(tactile_client.requests) == 2

    req = tactile_client.requests[0]
    assert list(req.names) == ["env_0/spine/L0/0", "env_0/spine/L0/1", "env_0/upper_corridor/L1"]
    # L0 engine coordinates: env_offset (+5.225, +5.300) is cancelled out by _to_engine!
    assert (req.starts[0].x, req.starts[0].y) == pytest.approx((1.0, 1.5))
    assert (req.ends[0].x, req.ends[0].y) == pytest.approx((5.0, 1.5))
    assert (req.starts[1].x, req.starts[1].y) == pytest.approx((5.0, 1.5))
    assert (req.ends[1].x, req.ends[1].y) == pytest.approx((5.0, 6.5))
    # L1 engine coordinates match L1 wall coordinates byte-for-byte ((2+40, 3+12) -> (8+40, 3+12))!
    assert (req.starts[2].x, req.starts[2].y) == pytest.approx((w_req.starts[0].x, w_req.starts[0].y))
    assert (req.ends[2].x, req.ends[2].y) == pytest.approx((w_req.ends[0].x, w_req.ends[0].y))
    assert (req.starts[2].x, req.starts[2].y) == pytest.approx((42.0, 15.0))
    assert (req.ends[2].x, req.ends[2].y) == pytest.approx((48.0, 15.0))

    # Empty reset request clears engine tactile lanes
    clear_req = tactile_client.requests[1]
    assert list(clear_req.names) == []
    assert list(clear_req.starts) == []
    assert list(clear_req.ends) == []


def test_tactile_paths_guarded_when_msg_missing_or_service_unadvertised(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gracefully returns True without error when SetTactilePaths is absent or not advertised on older mocks."""
    realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix=""))
    sim, _, tactile_client = _make_humansim_adapter(realizer)

    # 1. SetTactilePaths is None
    monkeypatch.setattr(ahs_mod, "SetTactilePaths", None)
    assert asyncio.run(sim.spawn_tactile_paths([("s0", ((0.0, 0.0), (2.0, 0.0)))])) is True
    assert tactile_client.requests == []

    # 2. Service present in Python msgs, but remote ROS service is not advertised on a mock node
    srv_cls = _FakeSetTactilePaths
    monkeypatch.setattr(ahs_mod, "SetTactilePaths", srv_cls)

    async def _no_service(*_a: Any, **_kw: Any) -> bool:
        return False

    sim._NodeInterface__node = SimpleNamespace(wait_for_service_async=_no_service, get_logger=lambda: _Logger())  # type: ignore[attr-defined]
    unadvertised_client = SimpleNamespace(
        client=SimpleNamespace(service_is_ready=lambda: False),
        call_timeout=tactile_client.call_timeout,
    )
    sim._set_tactile_paths_client = unadvertised_client  # type: ignore[assignment]
    assert asyncio.run(sim.spawn_tactile_paths([("s0", ((0.0, 0.0), (2.0, 0.0)))])) is True
    assert tactile_client.requests == []


def test_environment_manager_bridges_level_tactile_paths_and_purges_on_world_reset() -> None:
    """EnvironmentManager._spawn_world_obstacles reads getattr(level, 'tactile_paths', ()) and forwards realized segments,
    and remove_obstacles(purge=ObstacleLayer.WORLD) clears them."""
    from arena_simulation_setup.tree.World import Level

    realizer = Realizer(Realizer._Configuration(x=5.225, y=5.300, prefix="env_0"), level_origins={"0": (0.0, 0.0)})
    recorded: list[tuple[tuple[str, Segment], ...]] = []

    class _StubHumanSim:
        _known_obstacles: dict[str, Any] = {}
        _known_tactile_paths: tuple[tuple[str, Segment], ...] = ()

        def spawn_stairs(self, _stairs: Any) -> None:
            pass

        def held_seats(self) -> dict[str, Any]:
            return {}

        async def spawn_obstacles(self, _statics: Any, layer: Any = None) -> None:
            del layer

        async def spawn_elevators(self, _elevators: Any) -> bool:
            return True

        async def spawn_tactile_paths(self, segments: Any) -> bool:
            self._known_tactile_paths = tuple(segments)
            recorded.append(self._known_tactile_paths)
            return True

        async def remove_obstacles(self, purge: ObstacleLayer = ObstacleLayer.INUSE) -> None:
            if purge >= ObstacleLayer.WORLD and self._known_tactile_paths:
                self._known_tactile_paths = ()
                recorded.append(())

    class _StubSim:
        async def remove_lights(self) -> None:
            pass

        async def spawn_elevators(self, _elevators: Any) -> bool:
            return True

        def set_ambient(self, _ambient: Any) -> None:
            pass

    em = EnvironmentManager.__new__(EnvironmentManager)
    em._NodeInterface__node = SimpleNamespace(
        conf=SimpleNamespace(Arena=SimpleNamespace(WORLD_LIGHTING=SimpleNamespace(value="authored")), General=SimpleNamespace(SKIP_OBSTACLES=SimpleNamespace(value=True))),
        get_logger=lambda: _Logger(),
        get_parameters_by_prefix=lambda _p: {},
        get_namespace=lambda: "/env_0",
        _clear_semantic_entities=lambda: None,
        _register_semantic_entity=lambda *_a: None,
        sim_time=SimpleNamespace(to_msg=lambda: None),
    )
    em._simulator = _StubSim()  # type: ignore[assignment]
    em._human_simulator = _StubHumanSim()  # type: ignore[assignment]
    em._realizer = realizer
    em._carried_lights = {}
    em._episode_lights = {}
    em._episode_light_owners = None
    em._robot_lights = {}
    em._world_light_names = set()
    em._attached_semantic_entities = set()
    em._held = None
    em._stage_ambient = None
    em._own_ambient = None
    em._stage_ambient_warned = None
    em._ramps = ()
    em._nav_levels = ()
    em._world_objects = {}
    em._world_object_polygons = {}
    em._withdrawn = set()
    em._taken_over = set()
    em._collision_grid = None
    em._static_polygons = {}
    em._affordances = {}
    em._static_polygons_listeners = []
    em._affordance_markers_pub = SimpleNamespace(publish=lambda *_a: None)
    em._stage_ambient_pub = SimpleNamespace(publish=lambda *_a: None)

    base_lvl = Level(id="0")

    class _LevelProxy:
        def __init__(self, inner: Any, tactile_paths: list[_FakeTactilePath]) -> None:
            self._inner = inner
            self.tactile_paths = tactile_paths

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    fake_world = SimpleNamespace(
        levels={
            "0": _LevelProxy(
                base_lvl,
                [_FakeTactilePath(name="guide_main", width=0.35, path=[Position(1.0, 2.0, 0.0), Position(4.0, 2.0, 0.0)])],
            )
        },
        schedules=(),
        signals=(),
    )

    asyncio.run(em._spawn_world_obstacles(fake_world))  # type: ignore[arg-type]
    assert len(recorded) == 1
    assert len(recorded[0]) == 1
    seg_name, ((x0, y0), (x1, y1)) = recorded[0][0]
    assert seg_name == "env_0/guide_main/0"
    assert (x0, y0) == pytest.approx((1.0 + 5.225, 2.0 + 5.300))
    assert (x1, y1) == pytest.approx((4.0 + 5.225, 2.0 + 5.300))

    asyncio.run(em.reset(purge=ObstacleLayer.WORLD))
    assert len(recorded) == 2
    assert recorded[1] == ()


def test_real_set_tactile_paths_ros_service_round_trip() -> None:
    """End-to-end ROS 2 service round-trip using the real compiled arena_humansim_msgs.srv.SetTactilePaths."""
    import threading

    import rclpy
    from arena_humansim_msgs.srv import SetTactilePaths
    from arena_rclpy_mixins.Async import AsyncNode
    from arena_rclpy_mixins.shared import FrameNamespace

    assert ahs_mod.SetTactilePaths is SetTactilePaths

    if not rclpy.ok():
        rclpy.init()

    loop = asyncio.new_event_loop()
    received: list[tuple[list[str], list[tuple[float, float]], list[tuple[float, float]]]] = []

    async def _scenario() -> None:
        node = AsyncNode("test_tactile_srv_node", namespace="/test_tactile_env")
        exec_ = rclpy.executors.MultiThreadedExecutor(num_threads=2)
        exec_.add_node(node)
        stop = threading.Event()

        def _spin() -> None:
            while not stop.is_set():
                exec_.spin_once(timeout_sec=0.02)

        spin_thread = threading.Thread(target=_spin, daemon=True)
        spin_thread.start()
        try:

            def _srv_cb(req: SetTactilePaths.Request, resp: SetTactilePaths.Response) -> SetTactilePaths.Response:
                received.append(
                    (
                        list(req.names),
                        [(float(p.x), float(p.y)) for p in req.starts],
                        [(float(p.x), float(p.y)) for p in req.ends],
                    )
                )
                resp.success = True
                resp.message = f"loaded {len(req.names)} tactile segments"
                return resp

            srv_name = f"/test_tactile_env/{ArenaHumanSimulator.SERVICE_SET_TACTILE_PATHS}"
            node.create_service(SetTactilePaths, srv_name, _srv_cb)

            realizer = Realizer(Realizer._Configuration(x=5.225, y=5.300, prefix="env_0"))
            sim = ArenaHumanSimulator.__new__(ArenaHumanSimulator)
            sim._NodeInterface__node = node  # type: ignore[attr-defined]
            sim._namespace = FrameNamespace("/test_tactile_env")
            sim._realizer = realizer
            sim._known_tactile_paths = ()
            sim._set_tactile_paths_client = node.create_client_wrapper(SetTactilePaths, srv_name, timeout=5.0)

            r0 = realizer.realize(Position(2.5, 4.0, 0.0))
            r1 = realizer.realize(Position(9.5, 4.0, 0.0))
            assert await sim.spawn_tactile_paths([("env_0/conc_spine", ((r0.x, r0.y), (r1.x, r1.y)))]) is True
            assert await sim.spawn_tactile_paths(()) is True
        finally:
            stop.set()
            spin_thread.join(timeout=2.0)
            exec_.remove_node(node)
            node.destroy_node()

    try:
        loop.run_until_complete(_scenario())
    finally:
        loop.close()

    assert len(received) == 2
    names0, starts0, ends0 = received[0]
    assert names0 == ["env_0/conc_spine"]
    assert starts0[0] == pytest.approx((2.5, 4.0))
    assert ends0[0] == pytest.approx((9.5, 4.0))
    assert received[1] == ([], [], [])
