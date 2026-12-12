"""Which route a robot's own planner takes between two points for each map of a flow file, without a simulation.

`cflow_route_check` starts the planner-only Nav2 stack a DRL robot drives on (`cflow.launch.py`, the robot's footprint,
inflation and flow weights), gives it the world's occupancy map and asks for the plan in both directions: without flow
(`no_flow`) and with every map of the flow file. An edit can only show a routing benefit when two maps give different
routes and the robot fits through all of them, so run it on every candidate before any episode."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.task import Future

NO_FLOW = "no_flow"
NAMESPACE = "/cflow_route_check"
MAP_NODE = "/cflow_route_check_map"
FRAME, BASE_FRAME = "route_check/", "base"
DIRECTIONS = ("there", "back")


def route_length(route: np.ndarray) -> float:
    """Length of an (n, 2) route [m]."""
    return float(np.hypot(*np.diff(route, axis=0).T).sum())


def apart(a: np.ndarray, b: np.ndarray, step: int = 4) -> float:
    """How far two routes part: their discrete Hausdorff distance [m], over every `step`-th point and both ends."""
    a, b = (np.vstack([r[::step], r[-1:]]) for r in (a, b))
    d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def clearance(route: np.ndarray, occupied: np.ndarray, resolution: float, origin: tuple[float, float], ends: float = 1.0) -> float:
    """The least distance from the route to an occupied cell [m], leaving out `ends` m at either end, where the caller put
    the points. `occupied` has row 0 at the map's lower edge."""
    from scipy import ndimage

    dist = np.asarray(ndimage.distance_transform_edt(~occupied), dtype=float) * resolution
    along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(route, axis=0).T))]
    inner = route[(along >= ends) & (along <= along[-1] - ends)]
    if not len(inner):
        inner = route
    col = np.clip(((inner[:, 0] - origin[0]) / resolution).astype(int), 0, occupied.shape[1] - 1)
    row = np.clip(((inner[:, 1] - origin[1]) / resolution).astype(int), 0, occupied.shape[0] - 1)
    return float(dist[row, col].min())


def verdict(routes: Mapping[str, Sequence[np.ndarray]], clearances: Mapping[str, float], old: str, new: str, *, min_apart: float, fits: float) -> list[str]:
    """Why `old` against `new` cannot show a routing benefit, empty when it can."""
    reasons = [f"{old} and {new} give the same route {name} ({d:.1f} m apart, needs {min_apart:g})" for name, a, b in zip(DIRECTIONS, routes[old], routes[new], strict=True) if (d := apart(a, b)) < min_apart]
    reasons += [f"{key}: {clearances[key]:.2f} m beside the route, the robot needs {fits:.2f}" for key in routes if clearances[key] < fits]
    return reasons


def read_map(map_yaml: Path) -> tuple[np.ndarray, float, tuple[float, float]]:
    """(occupied cells, row 0 at the lower edge; resolution; origin) of a map file."""
    import yaml
    from PIL import Image

    doc = yaml.safe_load(map_yaml.read_text(encoding="utf-8"))
    with Image.open(map_yaml.parent / doc["image"]) as image:
        occupied = np.asarray(image.convert("L"))[::-1] < 128
    return occupied, float(doc["resolution"]), (float(doc["origin"][0]), float(doc["origin"][1]))


@contextlib.contextmanager
def _planner(robot_name: str, log: Path) -> Iterator[float]:
    """The robot's planner-only cflow stack under `NAMESPACE`; yields the robot's circumscribed radius [m]."""
    from arena_robots.bringup.mobile.drl import DrlBringup
    from arena_robots.Robot import RobotIdentifier

    bringup = DrlBringup(RobotIdentifier(robot_name).resolve_sync(), NAMESPACE)
    planner_args = bringup.planner_launch_arguments()
    footprint, radius = bringup.caps.mobile.footprint, bringup.caps.mobile.radius
    if isinstance(footprint, Sequence) and not isinstance(footprint, str):
        radius = max(float(np.hypot(x, y)) for x, y in footprint)
    if radius is None:
        raise ValueError(f"{robot_name} has neither a footprint nor a radius")
    args = {
        "robot": robot_name,
        "namespace": NAMESPACE,
        "frame": FRAME,
        "base_frame": BASE_FRAME,
        "use_sim_time": "false",
        "arena_env_node": MAP_NODE,
        "use_goal_to_plan_bridge": "false",
        **planner_args,
    }
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(["ros2", "launch", "arena_cflow_planner", "cflow_route_check.launch.py", *(f"{k}:={v}" for k, v in args.items())], stdout=out, stderr=out, start_new_session=True)
        try:
            yield float(radius)
        finally:
            for sig, wait in ((signal.SIGINT, 8.0), (signal.SIGKILL, 5.0)):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(wait)
                    break


class _Client:
    """Feeds the planner its map and asks it for plans."""

    def __init__(self, node: Node, occupied: np.ndarray, resolution: float, origin: tuple[float, float], timeout: float) -> None:
        from geometry_msgs.msg import TransformStamped
        from nav2_msgs.action import ComputePathToPose
        from nav_msgs.msg import OccupancyGrid
        from rcl_interfaces.srv import SetParameters
        from rclpy.action import ActionClient
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from tf2_ros import StaticTransformBroadcaster

        self._node, self._timeout = node, timeout
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self._pub = node.create_publisher(OccupancyGrid, f"{MAP_NODE}/map", latched)
        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.info.resolution = resolution
        grid.info.height, grid.info.width = occupied.shape
        grid.info.origin.position.x, grid.info.origin.position.y = origin
        grid.info.origin.orientation.w = 1.0
        grid.data = np.where(occupied, 100, 0).astype(np.int8).ravel().tolist()
        self._pub.publish(grid)
        self._tf = StaticTransformBroadcaster(node)
        still = TransformStamped()
        still.header.frame_id, still.child_frame_id = "map", FRAME + BASE_FRAME
        still.transform.rotation.w = 1.0
        self._tf.sendTransform(still)
        self._action = ActionClient(node, ComputePathToPose, f"{NAMESPACE}/compute_path_to_pose")
        self._shape = occupied.shape
        self._costmap = False
        self._sub = node.create_subscription(OccupancyGrid, f"{NAMESPACE}/global_costmap/costmap", self._on_costmap, latched)
        self._params = node.create_client(SetParameters, f"{NAMESPACE}/planner_server/set_parameters")

    def _wait(self, future: Future, what: str) -> Any:  # noqa: ANN401 - the answer of whichever service was asked
        import rclpy

        rclpy.spin_until_future_complete(self._node, future, timeout_sec=self._timeout)
        result = future.result() if future.done() else None
        if result is None:
            raise TimeoutError(f"{what}: no answer within {self._timeout:g} s")
        return result

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        self._costmap = (msg.info.height, msg.info.width) == self._shape and max(msg.data) > 0

    def ready(self) -> None:
        """Wait until the planner answers and its costmap holds the map: without it, it plans through the walls."""
        import rclpy

        deadline = time.monotonic() + self._timeout
        up = self._action.wait_for_server(self._timeout) and self._params.wait_for_service(self._timeout)
        while up and not self._costmap and time.monotonic() < deadline:
            rclpy.spin_once(self._node, timeout_sec=0.2)
        if not (up and self._costmap):
            raise TimeoutError(f"the planner did not come up within {self._timeout:g} s, see its log")

    def set(self, **values: str | bool) -> None:
        """Set parameters of the planner plugin."""
        from rcl_interfaces.srv import SetParameters
        from rclpy.parameter import Parameter

        request = SetParameters.Request()
        request.parameters = [Parameter(f"GridBased.{k}", value=v).to_parameter_msg() for k, v in values.items()]
        for result in self._wait(self._params.call_async(request), "set_parameters").results:
            if not result.successful:
                raise ValueError(result.reason)

    def plan(self, start: tuple[float, float], goal: tuple[float, float]) -> np.ndarray:
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import ComputePathToPose

        def pose(xy: tuple[float, float]) -> PoseStamped:
            out = PoseStamped()
            out.header.frame_id = "map"
            out.pose.position.x, out.pose.position.y = map(float, xy)
            out.pose.orientation.w = 1.0
            return out

        request = ComputePathToPose.Goal(planner_id="GridBased", use_start=True, start=pose(start), goal=pose(goal))
        deadline = time.monotonic() + self._timeout
        while True:
            handle = self._wait(self._action.send_goal_async(request), "compute_path_to_pose")
            if handle.accepted:
                path = self._wait(handle.get_result_async(), "compute_path_to_pose").result.path
                if len(path.poses) >= 2:
                    return np.array([(p.pose.position.x, p.pose.position.y) for p in path.poses])
            # refused while the stack is still activating
            if time.monotonic() > deadline:
                raise TimeoutError(f"no plan from {start} to {goal}")
            time.sleep(0.5)


def check(map_yaml: Path, flow_map: Path, keys: Sequence[str], start: tuple[float, float], goal: tuple[float, float], *, robot: str, log: Path, timeout: float = 30.0) -> tuple[dict[str, list[np.ndarray]], dict[str, float], float]:
    """(routes there and back per map, least clearance per map, the robot's circumscribed radius)."""
    import rclpy

    occupied, resolution, origin = read_map(map_yaml)
    rclpy.init()
    node = rclpy.create_node("cflow_route_check")
    try:
        with _planner(robot, log) as radius:
            client = _Client(node, occupied, resolution, origin, timeout)
            client.ready()
            routes: dict[str, list[np.ndarray]] = {}
            # no route may lean on the one before it
            client.set(enable_branch_hysteresis=False)
            for key in (NO_FLOW, *keys):
                if key != NO_FLOW:
                    client.set(flow_map_path=str(flow_map), flow_key=key)
                routes[key] = [client.plan(start, goal), client.plan(goal, start)]
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return routes, {key: min(clearance(r, occupied, resolution, origin) for r in pair) for key, pair in routes.items()}, radius


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cflow_route_check", description="Which route a robot's own planner takes between two points for each map of a flow file, without a simulation.")
    ap.add_argument("world", type=Path, help="world directory (its map/<level>.yaml is the robot's map)")
    ap.add_argument("--level", default="0", help="level whose map is used (default 0)")
    ap.add_argument("--flow-map", type=Path, default=None, help="flow map file (default <world>/flow_bundle.npz)")
    ap.add_argument("--keys", nargs=2, default=("p_old", "p_hat"), metavar=("OLD", "NEW"), help="the two maps compared (default p_old p_hat)")
    ap.add_argument("--start", type=float, nargs=2, required=True, metavar=("X", "Y"))
    ap.add_argument("--goal", type=float, nargs=2, required=True, metavar=("X", "Y"))
    ap.add_argument("--robot", default="jackal")
    ap.add_argument("--min-apart", type=float, default=4.0, help="least distance between the two routes [m] (default 4)")
    ap.add_argument("--margin", type=float, default=0.1, help="free space the robot needs beyond its circumscribed radius [m] (default 0.1)")
    ap.add_argument("--log", type=Path, default=Path("/tmp/cflow_route_check.log"), help="log of the planner stack")
    ap.add_argument("--json", type=Path, default=None, help="also write the routes and the verdict here")
    a = ap.parse_args(argv)
    flow_map = (a.flow_map or a.world / "flow_bundle.npz").resolve()
    routes, clear, radius = check(a.world / "map" / f"{a.level}.yaml", flow_map, a.keys, tuple(a.start), tuple(a.goal), robot=a.robot, log=a.log)
    old, new = a.keys
    reasons = verdict(routes, clear, old, new, min_apart=a.min_apart, fits=radius + a.margin)
    print(a.world.name)
    for key, pair in routes.items():
        print(f"  {key:8s} {route_length(pair[0]):5.1f} m there, {route_length(pair[1]):5.1f} m back, at least {clear[key]:.2f} m beside the route; {max(apart(*p) for p in zip(pair, routes[NO_FLOW], strict=True)):4.1f} m apart from {NO_FLOW}")
    print("  " + ("usable: " + f"{old} and {new} part by {min(apart(*p) for p in zip(routes[old], routes[new], strict=True)):.1f} m" if not reasons else "not usable: " + "; ".join(reasons)))
    if a.json:
        a.json.write_text(json.dumps({"world": a.world.name, "usable": not reasons, "reasons": reasons, "clearance": clear, "radius": radius, "routes": {k: [r.round(3).tolist() for r in pair] for k, pair in routes.items()}}), encoding="utf-8")
    return 0 if not reasons else 1


if __name__ == "__main__":
    sys.exit(main())
