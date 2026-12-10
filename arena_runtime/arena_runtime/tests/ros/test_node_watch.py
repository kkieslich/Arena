"""Hung node detection: the miss tally, and real node processes frozen, killed and left running."""

from __future__ import annotations

import asyncio
import itertools
import os
import signal
import subprocess
import sys
import threading
import time
import types
import typing

import pytest


NS = "/node_watch_probe"
TIMEOUT = 1.0
_ns_seq = itertools.count()
_CHILD = """
import rclpy, sys
rclpy.init()
node = rclpy.create_node(sys.argv[1], namespace=sys.argv[2])
rclpy.spin(node)
"""


_LIFECYCLE_CHILD = """
import rclpy, sys
from rclpy.lifecycle import LifecycleNode
rclpy.init()
node = LifecycleNode(sys.argv[1], namespace=sys.argv[2])
if sys.argv[3] == "activate":
    node.trigger_configure()
    node.trigger_activate()
rclpy.spin(node)
"""


_SILENT_CHILD = """
import rclpy, sys, time
rclpy.init()
nodes = [rclpy.create_node(name, namespace=sys.argv[1]) for name in sys.argv[2:]]
time.sleep(3600)
"""


def _tally(limit: int = 3) -> typing.Any:
    from arena_runtime.env.node_watch import MissTally

    return MissTally(limit)


def test_a_node_past_the_limit_is_returned_once_its_misses_add_up() -> None:
    tally = _tally()
    assert tally.record({"a", "b", "c"}) is None
    assert [tally.record({"b", "c"}) for _ in range(3)] == [None, None, "a"]


def test_an_answer_clears_the_misses() -> None:
    tally = _tally()
    tally.record({"a", "b", "c"})
    assert [tally.record({"b", "c"}), tally.record({"b", "c"}), tally.record({"a", "b", "c"}), tally.record({"b", "c"})] == [None, None, None, None]


def test_a_round_most_nodes_missed_counts_for_nobody() -> None:
    tally = _tally(1)
    tally.record({"a", "b", "c"})
    assert tally.record({"c"}) is None
    assert tally.record(set()) is None


def test_a_node_that_never_answered_is_not_tracked() -> None:
    tally = _tally(1)
    tally.record({"a", "b"})
    assert tally.record({"a", "b"}) is None


def test_nodes_gone_between_episodes_are_forgotten() -> None:
    tally = _tally(1)
    tally.record({"a", "b", "c"})
    tally.forget_absent({"b", "c"})
    assert tally.record({"b", "c"}) is None


def test_a_round_that_judges_only_some_nodes_leaves_the_others_count() -> None:
    tally = _tally()
    tally.record({"a", "b", "c", "d"})
    assert tally.record({"a", "b", "c"}) is None  # d: 1
    assert tally.miss({"a"}) is None  # a: 1, d keeps 1
    assert tally.record({"b", "c"}) is None  # a: 2, d: 2
    assert tally.record({"b", "c"}) in {"a", "d"}


def test_a_late_side_beat_does_not_clear_a_frozen_nodes_misses() -> None:
    """A loaded machine that delays two beats of the side thread made one round count every node as answered, so a frozen
    process was never named (test_a_frozen_process_is_named[side_executor] under suite load)."""
    from arena_runtime.env.node_watch import NodePinger

    beat = [0.0]
    side = types.SimpleNamespace(beat_age=lambda: beat[0], node_names=lambda: {f"{NS}/side/tracker"})
    pinger = NodePinger.__new__(NodePinger)
    pinger._root, pinger._side, pinger._tally, pinger._clients, pinger._pinged_on, pinger._removed = NS, side, _tally(), {}, {}, set()
    targets = {f"{NS}/healthy_{i}": f"{NS}/healthy_{i}/get_parameters" for i in "abc"} | {f"{NS}/victim": f"{NS}/victim/get_parameters"}
    pinger._targets = lambda: targets
    pinger._client = lambda service, timeout: types.SimpleNamespace(client=None)
    frozen = [False]

    async def alive(service: str, timeout: float) -> bool:
        return not (frozen[0] and service.startswith(f"{NS}/victim"))

    pinger._alive = alive

    async def scenario() -> list[str | None]:
        await _ping(pinger)
        frozen[0] = True
        out = [await _ping(pinger)]
        beat[0] = 2 * TIMEOUT  # the side thread missed its beats for a whole timeout this round
        out.append(await _ping(pinger))
        beat[0] = 0.0
        out += [await _ping(pinger) for _ in range(2)]
        return out

    assert asyncio.run(scenario()) == [None, None, None, f"{NS}/victim"]


def test_a_lifecycle_node_first_seen_by_its_parameter_service_is_not_tracked_once_its_state_shows() -> None:
    """A lifecycle node's get_parameters can show up before its get_state: its answer there must not keep it tracked."""
    from arena_runtime.env.node_watch import NodePinger

    pinger = NodePinger.__new__(NodePinger)
    pinger._root, pinger._side, pinger._tally, pinger._clients, pinger._pinged_on, pinger._removed = NS, None, _tally(), {}, {}, set()
    idle = f"{NS}/idle"
    targets = {f"{NS}/healthy_{i}": f"{NS}/healthy_{i}/get_parameters" for i in "abc"} | {idle: f"{idle}/get_parameters"}
    pinger._targets = lambda: dict(targets)
    pinger._client = lambda service, timeout: types.SimpleNamespace(client=None)
    pinger._destroy = lambda client: None

    async def alive(service: str, timeout: float) -> bool:
        return not service.endswith("/get_state")  # the idle node is not active

    pinger._alive = alive

    async def scenario() -> list[str | None]:
        out = [await _ping(pinger)]
        assert idle in pinger._tally._misses  # answered on get_parameters
        targets[idle] = f"{idle}/get_state"
        out += [await _ping(pinger) for _ in range(4)]
        return out

    assert asyncio.run(scenario()) == [None] * 5
    assert idle not in pinger._tally._misses


def test_the_nodes_of_a_removed_robot_are_forgotten_while_their_graph_entries_linger() -> None:
    tally = _tally(1)
    tally.record({"/env/fr3_0/move_group", "/env/fr3_0/task_server", "/env/tiago/task_server", "/env/map_server"})
    tally.forget_under("/env/fr3_0")
    tally.forget_absent({"/env/fr3_0/move_group", "/env/fr3_0/task_server", "/env/tiago/task_server", "/env/map_server"})
    assert tally.record({"/env/tiago/task_server", "/env/map_server"}) is None
    assert tally.record({"/env/map_server"}) == "/env/tiago/task_server"


def _spawn(*names: str) -> dict[str, subprocess.Popen]:
    return {name: subprocess.Popen([sys.executable, "-c", _CHILD, name, NS]) for name in names}


def _spawn_lifecycle(name: str, start: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", _LIFECYCLE_CHILD, name, NS, start])


async def _ping(pinger: typing.Any, *, new_episode: bool = False) -> str | None:
    return await pinger.round(TIMEOUT, new_episode=new_episode)


async def _judged(pinger: typing.Any, name: str, rounds: int = 3) -> list[str | None]:
    """What the next `rounds` rounds that judge `name` return. A round most nodes missed counts for nobody: a loaded runner
    that holds the host past the ping timeout costs a round, not a miss, so a fixed number of rounds would not name a hung
    node on time. A round judged `name` when it named a node or moved `name`'s miss count."""
    results: list[str | None] = []
    for _ in range(30):  # liveness bound: 30 rounds in a row that most nodes missed
        before = pinger._tally._misses.get(name)
        assert before is not None, f"{name} is not tracked"
        result = await _ping(pinger)
        if result is not None or pinger._tally._misses.get(name) != before:
            results.append(result)
            if len(results) == rounds:
                return results
    raise AssertionError(f"only {results} of {rounds} rounds judged {name}")


async def _until_all_answer(pinger: typing.Any, count: int) -> None:
    for _ in range(150):
        await _ping(pinger)
        await asyncio.sleep(0.2)
        if len(pinger._tally._misses) == count and not any(pinger._tally._misses.values()):  # all tracked, none owes a miss
            return
    raise AssertionError(f"only {sorted(pinger._tally._misses)} answered")


def _with_pinger(scenario: typing.Callable[[typing.Any, dict[str, subprocess.Popen]], typing.Coroutine[typing.Any, typing.Any, None]], *, side: bool = False) -> None:
    """Run `scenario` with a pinger on a host node spun by its own executor thread, with or without a side executor."""
    from arena_rclpy_mixins.Async import AsyncNode
    from rclpy.executors import SingleThreadedExecutor

    from arena_runtime.env.node_watch import NodePinger
    from arena_runtime.env.side_executor import SideExecutor

    async def run() -> None:
        global NS
        prev_ns = NS
        NS = f"/node_watch_probe_{os.getpid()}_{next(_ns_seq)}"
        node = AsyncNode("node_watch_host", namespace=NS)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        side_executor = SideExecutor(NS, "node_watch_host_side") if side else None
        children = _spawn("healthy_a", "healthy_b", "healthy_c", "victim")
        try:
            await scenario(NodePinger(node, NS, 3, side=side_executor), children)
        finally:
            for child in children.values():
                child.kill()
                child.wait()
            if side_executor is not None:
                side_executor.shutdown()
            executor.shutdown()
            node.destroy_node()
            NS = prev_ns

    asyncio.run(run())


def _block(node: typing.Any, seconds: float) -> threading.Event:
    """Hold the executor spinning `node` in one callback for `seconds`, the way a queue running behind holds it; set once it holds."""
    holding = threading.Event()

    def hold() -> None:
        node.destroy_timer(timer)
        holding.set()
        time.sleep(seconds)

    timer = node.create_timer(0.01, hold)
    return holding


async def _held(holding: threading.Event) -> None:
    for _ in range(200):
        if holding.is_set():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the executor never took the holding callback")


@pytest.mark.parametrize("side", [False, True], ids=["host_executor", "side_executor"])
def test_a_frozen_process_is_named(rclpy_context: object, side: bool) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        os.kill(children["victim"].pid, signal.SIGSTOP)
        assert await _judged(pinger, f"{NS}/victim") == [None, None, f"{NS}/victim"]

    _with_pinger(scenario, side=side)


def test_a_lagging_host_executor_fails_every_ping_without_a_side_executor(rclpy_context: object) -> None:
    """Why the side executor: the replies wait in the host executor's queue, so its lag times out the whole round."""

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        await _held(_block(pinger._node, 3 * TIMEOUT))
        assert await _ping(pinger) is None
        assert pinger._tally._misses == dict.fromkeys(pinger._tally._misses, 0)  # a round most nodes missed counts for nobody
        answered = await asyncio.gather(*(pinger._alive(service, TIMEOUT) for service in pinger._targets().values()))
        assert not any(answered)

    _with_pinger(scenario)


def test_a_lagging_host_executor_costs_no_ping_with_a_side_executor(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        await _held(_block(pinger._node, 3 * TIMEOUT))
        answered = await asyncio.gather(*(pinger._alive(service, TIMEOUT) for service in pinger._targets().values()))
        assert all(answered)

    _with_pinger(scenario, side=True)


def test_nodes_of_the_host_executor_are_not_pinged(rclpy_context: object) -> None:
    import rclpy

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        tracker = rclpy.create_node("collision_tracker", namespace=f"{NS}/jackal_0")
        pinger._node.executor.add_node(tracker)
        try:
            await _in_graph(pinger, f"{NS}/jackal_0/collision_tracker/get_parameters")
            assert f"{NS}/jackal_0/collision_tracker" not in pinger._targets()
            await _until_all_answer(pinger, 4)
            os.kill(children["victim"].pid, signal.SIGSTOP)
            assert await _judged(pinger, f"{NS}/victim") == [None, None, f"{NS}/victim"]
        finally:
            pinger._node.executor.remove_node(tracker)
            tracker.destroy_node()

    _with_pinger(scenario)


def test_a_removed_robots_frozen_node_is_neither_pinged_nor_named(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        robot = subprocess.Popen([sys.executable, "-c", _CHILD, "move_group", f"{NS}/fr3_0"])
        try:
            await _until_all_answer(pinger, 5)
            os.kill(robot.pid, signal.SIGSTOP)
            pinger.forget_under(f"{NS}/fr3_0")
            for _ in range(3):
                started = time.monotonic()
                assert await _ping(pinger) is None
                assert time.monotonic() - started < TIMEOUT
        finally:
            robot.kill()
            robot.wait()

    _with_pinger(scenario)


async def _in_graph(pinger: typing.Any, service: str) -> None:
    for _ in range(150):
        if service in {name for name, _ in pinger._node.get_service_names_and_types()}:
            return
        await asyncio.sleep(0.2)
    raise AssertionError(f"{service} never showed up in the graph")


def test_side_executor_nodes_answer_while_its_thread_beats_and_are_named_once_it_is_wedged(rclpy_context: object) -> None:
    """The collision trackers live on the side executor: not pinged over DDS, alive while the side thread beats."""
    import rclpy

    from arena_runtime.env.side_executor import BEAT_S

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        tracker = rclpy.create_node("collision_tracker", namespace=f"{NS}/jackal_0")
        pinger._side.add_node(tracker)
        name = f"{NS}/jackal_0/collision_tracker"
        try:
            await _in_graph(pinger, f"{name}/get_parameters")
            assert name not in pinger._targets()
            await _until_all_answer(pinger, 5)
            assert name in pinger._tally._misses
            assert all(service.startswith(f"{NS}/healthy_") or service.startswith(f"{NS}/victim") for service in pinger._clients)
            assert [await _ping(pinger) for _ in range(2)] == [None, None]
            await _held(_block(tracker, 3 * TIMEOUT + 4 * BEAT_S))
            await asyncio.sleep(TIMEOUT + BEAT_S)
            assert [await _ping(pinger) for _ in range(3)] == [None, None, name]
        finally:
            pinger._side.remove_node(tracker)
            tracker.destroy_node()

    _with_pinger(scenario, side=True)


def test_a_node_that_dies_mid_episode_is_named(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        children["victim"].kill()
        children["victim"].wait()
        assert await _judged(pinger, f"{NS}/victim") == [None, None, f"{NS}/victim"]

    _with_pinger(scenario)


def test_healthy_nodes_never_fault(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        await _until_all_answer(pinger, 4)
        assert [await _ping(pinger) for _ in range(6)] == [None] * 6

    _with_pinger(scenario)


@pytest.mark.parametrize("loaded", [False, True], ids=["idle", "loaded_host"])
def test_a_deactivated_lifecycle_node_is_named(rclpy_context: object, loaded: bool) -> None:
    """loaded_host: the host executor is held past the ping timeout right after the deactivation, as a loaded runner holds
    it, so the next rounds count for nobody and the node is named on its third judged round, not its third round."""
    from lifecycle_msgs.msg import Transition
    from lifecycle_msgs.srv import ChangeState

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        children["planner"] = _spawn_lifecycle("planner", "activate")
        # its get_parameters can show up first: an answer there would track it as a plain node, and once its get_state shows
        # up it is pinged there instead and forgotten, never tracked again once it is inactive
        await _in_graph(pinger, f"{NS}/planner/get_state")
        await _until_all_answer(pinger, 5)
        client = pinger._node.create_client_wrapper(ChangeState, f"{NS}/planner/change_state", timeout=5.0)
        request = ChangeState.Request()
        request.transition.id = Transition.TRANSITION_DEACTIVATE
        assert (await client.call_timeout(request)).success
        if loaded:
            await _held(_block(pinger._node, 2 * TIMEOUT))
            assert await _ping(pinger) is None
            assert pinger._tally._misses == dict.fromkeys(pinger._tally._misses, 0)  # the round counted for nobody
        assert await _judged(pinger, f"{NS}/planner") == [None, None, f"{NS}/planner"]

    _with_pinger(scenario)


def test_a_lifecycle_node_that_never_went_active_is_not_tracked(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        children["idle"] = _spawn_lifecycle("idle", "stay")
        await _until_all_answer(pinger, 4)
        assert [await _ping(pinger) for _ in range(4)] == [None] * 4
        assert f"{NS}/idle" not in pinger._tally._misses

    _with_pinger(scenario)


def test_moveit_helper_nodes_cost_a_round_no_timeout(rclpy_context: object) -> None:
    from arena_runtime.env.node_watch import NodePinger

    root = f"/node_watch_moveit_{os.getpid()}_{next(_ns_seq)}"
    silent = {f"{root}/moveit/get_parameters", f"{root}/moveit_2800241937/get_parameters"}

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        arm = NodePinger(pinger._node, root, 3)
        children["arm_driver"] = subprocess.Popen([sys.executable, "-c", _CHILD, "arm_driver", root])
        children["move_group"] = subprocess.Popen([sys.executable, "-c", _SILENT_CHILD, root, "moveit", "moveit_2800241937"])
        await _until_all_answer(arm, 1)
        for _ in range(150):
            if silent <= {name for name, _ in pinger._node.get_service_names_and_types()}:
                break
            await asyncio.sleep(0.2)
        else:
            raise AssertionError("the moveit nodes never showed up in the graph")
        timeout = 20.0
        start = time.monotonic()
        assert await arm.round(timeout, new_episode=False) is None
        assert time.monotonic() - start < timeout / 2

    _with_pinger(scenario)


def _episode_stub(pinger: typing.Any, *, auto_reset: bool, period: float = TIMEOUT) -> typing.Any:
    from types import SimpleNamespace

    from arena_runtime.env.episode_node import EpisodeNode, EpisodeRuntime

    conf = SimpleNamespace(Robot=SimpleNamespace(NODE_PING_PERIOD=SimpleNamespace(value=period), NODE_PING_MISSES=SimpleNamespace(value=3)))
    logged: list[str] = []
    logger = SimpleNamespace(warn=logged.append, error=logged.append)
    stub = object.__new__(type("Stub", (EpisodeNode,), {"conf": conf, "rosparam": {bool: SimpleNamespace(get_unsafe=lambda name: auto_reset)}, "get_logger": lambda self: logger}))
    stub.logged = logged
    stub._shutting_down = False
    stub._node_watch_task = None
    stub._node_pinger = pinger
    stub._node_ping_due = 0.0
    stub._node_ping_episode = None
    stub._episodes = EpisodeRuntime()
    stub._task = SimpleNamespace()
    stub._abort_reason = None
    stub._force_reset = False
    stub._robots_manager = None
    return stub


async def _watch_until(stub: typing.Any, done: typing.Callable[[], bool], what: str) -> None:
    for _ in range(300):
        stub._watch_nodes()
        await asyncio.sleep(0.1)
        if done():
            return
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.parametrize("side", [False, True], ids=["host_executor", "side_executor"])
def test_the_watchdog_faults_a_running_episode_on_a_frozen_node(rclpy_context: object, side: bool) -> None:
    import arena_runtime_msgs.action

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        stub = _episode_stub(pinger, auto_reset=False)
        outcome = asyncio.get_running_loop().create_future()
        stub._episodes.pending_outcomes[stub._episodes.current.episode_id] = outcome
        await _watch_until(stub, lambda: len(pinger._tally._misses) == 4, "every node to answer")
        os.kill(children["victim"].pid, signal.SIGSTOP)
        await _watch_until(stub, outcome.done, "the episode to end")
        reason = f"node {NS}/victim stopped answering or left its active state"
        assert outcome.result() == (arena_runtime_msgs.action.RunEpisode.Result.FATAL, reason)
        assert stub._abort_reason == reason

    _with_pinger(scenario, side=side)


def test_the_watchdog_only_logs_a_frozen_node_in_standalone_mode(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        stub = _episode_stub(pinger, auto_reset=True)
        outcome = asyncio.get_running_loop().create_future()
        stub._episodes.pending_outcomes[stub._episodes.current.episode_id] = outcome
        await _watch_until(stub, lambda: len(pinger._tally._misses) == 4, "every node to answer")
        os.kill(children["victim"].pid, signal.SIGSTOP)
        await _watch_until(stub, lambda: bool(stub.logged), "the hung node to be logged")
        assert stub.logged == [f"node {NS}/victim stopped answering or left its active state"]
        assert not outcome.done()

    _with_pinger(scenario)


def test_the_watchdog_pings_nobody_between_episodes(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        stub = _episode_stub(pinger, auto_reset=False)
        stub._watch_nodes()
        assert stub._node_watch_task is None

    _with_pinger(scenario)


def test_the_watchdog_starts_no_round_while_one_is_in_flight(rclpy_context: object) -> None:
    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        stub = _episode_stub(pinger, auto_reset=False, period=0.0)
        stub._episodes.pending_outcomes[stub._episodes.current.episode_id] = asyncio.get_running_loop().create_future()
        stub._watch_nodes()
        first = stub._node_watch_task
        stub._watch_nodes()
        assert stub._node_watch_task is first
        await first

    _with_pinger(scenario)


def test_the_watchdog_pings_at_most_once_a_period(rclpy_context: object) -> None:
    from arena_runtime.env.node_watch import NodePinger

    async def scenario(pinger: typing.Any, children: dict[str, subprocess.Popen]) -> None:
        stub = _episode_stub(NodePinger(pinger._node, f"/node_watch_empty_{os.getpid()}_{next(_ns_seq)}", 3), auto_reset=False, period=30.0)
        stub._episodes.pending_outcomes[stub._episodes.current.episode_id] = asyncio.get_running_loop().create_future()
        stub._watch_nodes()
        first = stub._node_watch_task
        await first
        stub._watch_nodes()
        assert stub._node_watch_task is first

    _with_pinger(scenario)


def test_prepare_makes_the_clients_so_the_first_round_makes_none() -> None:
    """The env prepares the clients at the end of each reset: the episode's first round then creates no rclpy client."""
    from arena_runtime.env.node_watch import NodePinger

    pinger = NodePinger.__new__(NodePinger)
    pinger._root, pinger._side, pinger._tally, pinger._clients, pinger._pinged_on, pinger._removed = NS, None, _tally(), {}, {}, set()
    targets = {f"{NS}/node_{i}": f"{NS}/node_{i}/get_parameters" for i in range(5)}
    pinger._targets = lambda: dict(targets)
    made: list[str] = []
    pinger._client = lambda service, timeout: made.append(service) or types.SimpleNamespace(client=None)
    pinger._destroy = lambda client: None

    async def alive(service: str, timeout: float) -> bool:
        return True

    pinger._alive = alive
    assert pinger.prepare(TIMEOUT) == 5
    made.clear()
    assert asyncio.run(_ping(pinger)) is None
    assert made == []
