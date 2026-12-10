"""Parity tests against the Stage 2 f2_cflow reference and live Nav2 PlannerServer ComputePathToPose verification."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import rclpy
import scipy.sparse as sp
import yaml
from action_msgs.msg import GoalStatus
from arena_cflow_planner import (
    BINS,
    CAP_PER_M,
    HEADINGS,
    STANDING,
    FlowBundle,
    bin_centres,
    decode_flow_grid_message,
    dirichlet_track_update,
    encode_flow_grid_message,
    load_flow_bundle,
    people_bins,
    write_flow_json,
)
from geometry_msgs.msg import PoseStamped, TransformStamped
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import Parameter as RosParameter
from rcl_interfaces.msg import ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

STEPS = ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1))


def _ref_cflow_dijkstra(
    trav: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    bundle: FlowBundle,
    par: float,
    opp: float,
    stand: float,
    start_rc: tuple[int, int],
    goal_rc: tuple[int, int],
    cap: float | None = CAP_PER_M,
) -> tuple[np.ndarray, float]:
    """Exact Python f2_cflow reference: 8-connected directed PixelGraph + scipy.sparse.csgraph.dijkstra."""
    from scipy.sparse.csgraph import dijkstra

    h, w = trav.shape
    rc = np.argwhere(trav)
    ids = -np.ones((h, w), dtype=np.int64)
    ids[trav] = np.arange(len(rc))
    rr, cc = rc[:, 0], rc[:, 1]

    xs = ox + (np.arange(w) + 0.5) * res
    ys = oy + (np.arange(h) + 0.5) * res
    fi = np.floor((ys - bundle.origin_y) / bundle.resolution).astype(np.int64)
    fj = np.floor((xs - bundle.origin_x) / bundle.resolution).astype(np.int64)
    fi_g, fj_g = np.meshgrid(fi, fj, indexing="ij")
    ok = (fi_g >= 0) & (fi_g < bundle.ny) & (fj_g >= 0) & (fj_g < bundle.nx)
    if bundle.room_cells is not None:
        sel = ok.copy()
        sel[ok] = bundle.room_cells[fi_g[ok], fj_g[ok]]
    else:
        sel = ok
    pix_pb = np.zeros((h, w, BINS), dtype=np.float64)
    pix_pb[sel] = bundle.pb[fi_g[sel], fj_g[sel]]
    node_pb = pix_pb[rr, cc]

    src_l, dst_l, len_l, th_l = [], [], [], []
    for di, dj in STEPS:
        r2, c2 = rr + di, cc + dj
        valid = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
        valid[valid] = trav[r2[valid], c2[valid]]
        src_l.append(ids[rr[valid], cc[valid]])
        dst_l.append(ids[r2[valid], c2[valid]])
        len_l.append(np.full(int(valid.sum()), math.hypot(di, dj) * res))
        th_l.append(np.full(int(valid.sum()), math.atan2(di, dj)))

    src = np.concatenate(src_l)
    dst = np.concatenate(dst_l)
    length = np.concatenate(len_l)
    theta = np.concatenate(th_l)

    ctr = bin_centres()
    cosd = np.cos(ctr[None, :] - theta[:, None])
    w_co = 0.5 * (1.0 + cosd)
    w_opp = 0.5 * (1.0 - cosd)

    pb_u = node_pb[src]
    pb_v = node_pb[dst]
    co_u = (pb_u[:, :HEADINGS] * w_co).sum(axis=1)
    opp_u = (pb_u[:, :HEADINGS] * w_opp).sum(axis=1)
    st_u = pb_u[:, STANDING]
    co_v = (pb_v[:, :HEADINGS] * w_co).sum(axis=1)
    opp_v = (pb_v[:, :HEADINGS] * w_opp).sum(axis=1)
    st_v = pb_v[:, STANDING]

    sur_u = par * co_u + opp * opp_u + stand * st_u
    sur_v = par * co_v + opp * opp_v + stand * st_v
    if cap is not None:
        sur_u = np.minimum(sur_u, cap)
        sur_v = np.minimum(sur_v, cap)
    weights = length + length * 0.5 * (sur_u + sur_v)

    mat = sp.csr_matrix((weights, (src, dst)), shape=(len(rc), len(rc)))
    s_id = int(ids[start_rc])
    t_id = int(ids[goal_rc])
    dists, preds = dijkstra(mat, directed=True, indices=[s_id], return_predecessors=True)

    cur = t_id
    chain = [cur]
    while cur != s_id:
        cur = int(preds[0, cur])
        assert cur >= 0, "Goal unreachable in reference graph"
        chain.append(cur)
    nodes = np.asarray(chain[::-1], dtype=np.int64)
    cells_rc = rc[nodes]
    xy = np.column_stack([ox + (cells_rc[:, 1] + 0.5) * res, oy + (cells_rc[:, 0] + 0.5) * res])
    return xy, float(dists[0, t_id])


def _east_bin() -> int:
    return int(np.argmin(np.abs(bin_centres() - math.pi / 8.0)))


def test_flow_io_people_bins_dirichlet_and_formats(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw = rng.gamma(0.4, 3.0, size=(10, 16, BINS))
    raw[2, 3] = 0.0
    room = np.ones((10, 16), dtype=bool)
    room[0, :] = False

    meta = {
        "grid": {"x0": -1.5, "y0": 2.0, "cell": 0.5, "ny": 10, "nx": 16},
        "T_base": 4500.0,
        "duration": 300.0,
    }
    npz_path = tmp_path / "synthetic_world.npz"
    json_sidecar = tmp_path / "synthetic_world.json"
    np.savez_compressed(npz_path, p_hat=raw.astype(np.float32), room_cells=room)
    json_sidecar.write_text(json.dumps(meta), encoding="utf-8")

    bundle = load_flow_bundle(npz_path, "anchored")
    assert bundle.ny == 10 and bundle.nx == 16
    assert bundle.origin_x == -1.5 and bundle.origin_y == 2.0 and bundle.resolution == 0.5
    assert bundle.room_cells is not None
    expected_pb = people_bins(raw.astype(np.float32), 4500.0, 300.0)
    np.testing.assert_allclose(bundle.pb, expected_pb, rtol=1e-6, atol=1e-7)

    msg = encode_flow_grid_message(bundle)
    decoded = decode_flow_grid_message(msg)
    np.testing.assert_allclose(decoded.pb, bundle.pb, rtol=1e-6, atol=1e-6)
    assert decoded.room_cells is not None
    np.testing.assert_array_equal(decoded.room_cells, room)

    inline_json = write_flow_json(bundle, tmp_path / "inline_flow.json")
    from_json = load_flow_bundle(inline_json)
    np.testing.assert_allclose(from_json.pb, bundle.pb, rtol=1e-12, atol=1e-12)

    tracks = np.zeros_like(raw)
    tracks[5, 8, _east_bin()] = 250.0
    updated = dirichlet_track_update(raw / raw.sum(), tracks, concentration=1000.0)
    assert math.isclose(float(updated.sum()), 1.0, rel_tol=1e-12)
    assert updated[5, 8, _east_bin()] > (raw / raw.sum())[5, 8, _east_bin()]


@contextlib.contextmanager
def _planner_server(log: Path, *ros_args: str) -> Iterator[subprocess.Popen[bytes]]:
    """A nav2 planner_server in a session of its own, its output in `log`.

    `ros2 run` runs the server as its child, swallows SIGINT and waits for the child, which only gets the signal from a
    terminal's process group. A SIGINT sent to the wrapper alone never reached the server: the wrapper was killed after the
    wait and the server lived on as an orphan, its action server answering the goals meant for the next server. The whole
    session gets the signal instead, and is killed only if it outlives the liveness bound.
    """
    with log.open("wb") as out:
        proc = subprocess.Popen(["ros2", "run", "nav2_planner", "planner_server", "--ros-args", *ros_args], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield proc
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=30.0)  # liveness bound: a clean nav2 shutdown takes well under a second
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def _tail(log: Path, lines: int = 40) -> str:
    """The end of a server log, for an assertion message."""
    return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _polyline_cflow_cost(xy: np.ndarray, bundle: FlowBundle, par: float, opp: float, stand: float) -> float:
    ctr = bin_centres()
    total = 0.0
    for u, v in zip(xy[:-1], xy[1:]):
        dx, dy = float(v[0] - u[0]), float(v[1] - u[1])
        length = math.hypot(dx, dy)
        th = math.atan2(dy, dx)
        cosd = np.cos(ctr - th)
        w_co, w_opp = 0.5 * (1.0 + cosd), 0.5 * (1.0 - cosd)

        def sur(pt: np.ndarray) -> float:
            fi = int(math.floor((float(pt[1]) - bundle.origin_y) / bundle.resolution))
            fj = int(math.floor((float(pt[0]) - bundle.origin_x) / bundle.resolution))
            if not (0 <= fi < bundle.ny and 0 <= fj < bundle.nx):
                return 0.0
            if bundle.room_cells is not None and not bundle.room_cells[fi, fj]:
                return 0.0
            pb = bundle.pb[fi, fj]
            val = par * float((pb[:HEADINGS] * w_co).sum()) + opp * float((pb[:HEADINGS] * w_opp).sum()) + stand * float(pb[STANDING])
            return min(val, CAP_PER_M)

        total += length + length * 0.5 * (sur(u) + sur(v))
    return total


def _discrete_hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
    return float(math.sqrt(max(float(d2.min(axis=1).max()), float(d2.min(axis=0).max()))))


def test_nav2_planner_server_compute_path_to_pose_and_f2_parity(tmp_path: Path) -> None:
    """Launch real nav2_planner::PlannerServer with DirectionalFlowPlanner, verify ComputePathToPose,
    exact parity against f2_cflow.py reference on a 9-channel .npz grid, and live online reload."""
    h, w = 50, 80
    res = 0.1
    ox, oy = 0.0, 0.0
    trav = np.zeros((h, w), dtype=bool)
    trav[35:45, 5:75] = True  # Straight north corridor (y: 3.5..4.5 m).
    trav[10:20, 5:75] = True  # South corridor (y: 1.0..2.0 m).
    trav[10:20, 38:42] = False  # Block middle of south corridor.
    trav[0:10, 30:50] = True  # South dip around block (~2 m longer).
    trav[10:45, 5:15] = True  # West connector.
    trav[10:45, 65:75] = True  # East connector.

    # Build a 0.5 m (10 x 16 x 9) flow grid covering the 5.0 m x 8.0 m map.
    f_res = 0.5
    f_ny, f_nx = 10, 16
    pb_east_north = np.zeros((f_ny, f_nx, BINS), dtype=np.float64)
    # Rows 7..8 in 0.5 m grid correspond to y = 3.5..4.5 m (north corridor), cols 4..11 -> x = 2.0..6.0 m.
    pb_east_north[7:9, 4:12, _east_bin()] = 0.25
    room_cells = np.ones((f_ny, f_nx), dtype=bool)

    npz_path = tmp_path / "corridor_flow.npz"
    meta_path = tmp_path / "corridor_flow.json"
    np.savez_compressed(npz_path, p_hat=pb_east_north.astype(np.float32), room_cells=room_cells)
    meta_path.write_text(
        json.dumps(
            {
                "grid": {"x0": ox, "y0": oy, "cell": f_res, "ny": f_ny, "nx": f_nx},
                "already_people_bins": True,
            }
        ),
        encoding="utf-8",
    )

    bundle = FlowBundle(pb=pb_east_north, origin_x=ox, origin_y=oy, resolution=f_res, room_cells=room_cells)
    start_rc = (27, 10)  # (y=2.75, x=1.05)
    goal_rc = (27, 70)  # (y=2.75, x=7.05)

    ref_east_xy, ref_east_cost = _ref_cflow_dijkstra(trav, res, ox, oy, bundle, 0.5, 5.0, 5.0, start_rc, goal_rc)
    ref_west_xy, ref_west_cost = _ref_cflow_dijkstra(trav, res, ox, oy, bundle, 0.5, 5.0, 5.0, goal_rc, start_rc)
    assert (ref_east_xy[:, 1] > 2.75).sum() > (ref_east_xy[:, 1] < 2.75).sum(), "Ref eastbound must use north"
    assert (ref_west_xy[:, 1] < 2.75).sum() > (ref_west_xy[:, 1] > 2.75).sum(), "Ref westbound must use south"

    params_yaml = tmp_path / "planner_server_params.yaml"
    params_doc = {
        "planner_server": {
            "ros__parameters": {
                "expected_planner_frequency": 10.0,
                "use_sim_time": False,
                "planner_plugins": ["GridBased"],
                "GridBased": {
                    "plugin": "arena_cflow_planner::DirectionalFlowPlanner",
                    "flow_map_path": str(npz_path),
                    "flow_key": "p_hat",
                    "flow_topic": "/test_cflow_grid",
                    "flow_topic_transient_local": True,
                    "alpha_parallel": 0.5,
                    "alpha_opposing": 5.0,
                    "alpha_standing": 5.0,
                    "isotropic_mode": False,
                    "surcharge_cap_per_m": CAP_PER_M,
                    "costmap_weight": 0.0,
                    "lethal_cost_threshold": 253,
                    "allow_unknown": False,
                    "tolerance": 0.2,
                    "orient_to_path": True,
                },
            }
        },
        "global_costmap": {
            "global_costmap": {
                "ros__parameters": {
                    "update_frequency": 5.0,
                    "publish_frequency": 2.0,
                    "global_frame": "map",
                    "robot_base_frame": "base_link",
                    "use_sim_time": False,
                    "robot_radius": 0.05,
                    "resolution": res,
                    "track_unknown_space": True,
                    "rolling_window": False,
                    "plugins": ["static_layer"],
                    "static_layer": {
                        "plugin": "nav2_costmap_2d::StaticLayer",
                        "map_subscribe_transient_local": True,
                        "map_topic": "/test_cflow_map",
                    },
                }
            }
        },
    }
    params_yaml.write_text(yaml.safe_dump(params_doc), encoding="utf-8")

    if not rclpy.ok():
        rclpy.init()
    node = Node("test_cflow_harness")
    server_log = tmp_path / "planner_server.log"
    stack = contextlib.ExitStack()
    try:
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        map_pub = node.create_publisher(OccupancyGrid, "/test_cflow_map", latched_qos)
        flow_pub = node.create_publisher(Float32MultiArray, "/test_cflow_grid", latched_qos)
        tf_broadcaster = StaticTransformBroadcaster(node)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = node.get_clock().now().to_msg()
        tf_msg.header.frame_id = "map"
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = ox + (start_rc[1] + 0.5) * res
        tf_msg.transform.translation.y = oy + (start_rc[0] + 0.5) * res
        tf_msg.transform.rotation.w = 1.0
        tf_broadcaster.sendTransform(tf_msg)

        occ_msg = OccupancyGrid()
        occ_msg.header.stamp = node.get_clock().now().to_msg()
        occ_msg.header.frame_id = "map"
        occ_msg.info.resolution = res
        occ_msg.info.width = w
        occ_msg.info.height = h
        occ_msg.info.origin.position.x = ox
        occ_msg.info.origin.position.y = oy
        occ_msg.info.origin.orientation.w = 1.0
        occ_grid = np.where(trav, 0, 100).astype(np.int8)
        occ_msg.data = occ_grid.ravel().tolist()
        map_pub.publish(occ_msg)

        stack.enter_context(_planner_server(server_log, "--params-file", str(params_yaml)))

        change_cli = node.create_client(ChangeState, "/planner_server/change_state")
        assert change_cli.wait_for_service(timeout_sec=15.0), "planner_server change_state service did not appear"

        for transition_id in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
            req = ChangeState.Request()
            req.transition.id = transition_id
            fut = change_cli.call_async(req)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=15.0)
            resp = fut.result()
            assert resp is not None and resp.success, f"Lifecycle transition {transition_id} failed:\n{_tail(server_log)}"

        action_cli = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")
        assert action_cli.wait_for_server(timeout_sec=10.0), "/compute_path_to_pose action server unavailable"

        def request_plan(s_rc: tuple[int, int], g_rc: tuple[int, int]) -> np.ndarray:
            goal_msg = ComputePathToPose.Goal()
            goal_msg.planner_id = "GridBased"
            goal_msg.use_start = True

            s_pose = PoseStamped()
            s_pose.header.frame_id = "map"
            s_pose.pose.position.x = ox + (s_rc[1] + 0.5) * res
            s_pose.pose.position.y = oy + (s_rc[0] + 0.5) * res
            s_pose.pose.orientation.w = 1.0

            g_pose = PoseStamped()
            g_pose.header.frame_id = "map"
            g_pose.pose.position.x = ox + (g_rc[1] + 0.5) * res
            g_pose.pose.position.y = oy + (g_rc[0] + 0.5) * res
            g_pose.pose.orientation.w = 1.0

            goal_msg.start = s_pose
            goal_msg.goal = g_pose

            send_fut = action_cli.send_goal_async(goal_msg)
            rclpy.spin_until_future_complete(node, send_fut, timeout_sec=10.0)
            goal_handle = send_fut.result()
            assert goal_handle is not None and goal_handle.accepted

            res_fut = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(node, res_fut, timeout_sec=10.0)
            wrapped = res_fut.result()
            assert wrapped is not None and wrapped.status == GoalStatus.STATUS_SUCCEEDED
            poses = wrapped.result.path.poses
            assert len(poses) >= 2
            return np.array([[p.pose.position.x, p.pose.position.y] for p in poses], dtype=np.float64)

        # Wait briefly for StaticLayer to ingest latched OccupancyGrid.
        deadline = time.monotonic() + 5.0
        east_xy = np.empty((0, 2))
        while time.monotonic() < deadline:
            try:
                east_xy = request_plan(start_rc, goal_rc)
                break
            except AssertionError:
                rclpy.spin_once(node, timeout_sec=0.1)
        assert len(east_xy) >= 2

        west_xy = request_plan(goal_rc, start_rc)

        # 1. Directional asymmetry: eastbound stays north (y > 2.75), westbound detours south (y < 2.75).
        assert (east_xy[:, 1] > 2.75).sum() > (east_xy[:, 1] < 2.75).sum()
        assert (west_xy[:, 1] < 2.75).sum() > (west_xy[:, 1] > 2.75).sum()

        # 2. Exact optimal c_flow route-cost parity with Python f2_cflow reference + same-corridor geometry!
        nav2_east_cost = _polyline_cflow_cost(east_xy, bundle, 0.5, 5.0, 5.0)
        nav2_west_cost = _polyline_cflow_cost(west_xy, bundle, 0.5, 5.0, 5.0)
        assert math.isclose(nav2_east_cost, ref_east_cost, rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(nav2_west_cost, ref_west_cost, rel_tol=1e-5, abs_tol=1e-5)
        # Uninflated 1.0 m corridor ties stay strictly inside the 1.0 m corridor width (vs 3.5 m north-south separation).
        assert _discrete_hausdorff(east_xy, ref_east_xy) <= 1.0
        assert _discrete_hausdorff(west_xy, ref_west_xy) <= 1.0
        assert _discrete_hausdorff(east_xy, west_xy) >= 2.5

        # 3. Dynamic ROS parameter toggle: isotropic_mode=True sends eastbound via south corridor too!
        param_cli = node.create_client(SetParameters, "/planner_server/set_parameters")
        assert param_cli.wait_for_service(timeout_sec=5.0)
        set_req = SetParameters.Request()
        set_req.parameters = [
            RosParameter(
                name="GridBased.isotropic_mode",
                value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=True),
            )
        ]
        pfut = param_cli.call_async(set_req)
        rclpy.spin_until_future_complete(node, pfut, timeout_sec=5.0)
        pres = pfut.result()
        assert pres is not None and pres.results[0].successful

        iso_east_xy = request_plan(start_rc, goal_rc)
        assert (iso_east_xy[:, 1] < 2.75).sum() > (iso_east_xy[:, 1] > 2.75).sum()

        # Restore anisotropic mode and publish a live k-track standing queue in north corridor on /test_cflow_grid!
        set_req.parameters = [
            RosParameter(
                name="GridBased.isotropic_mode",
                value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=False),
            )
        ]
        pfut2 = param_cli.call_async(set_req)
        rclpy.spin_until_future_complete(node, pfut2, timeout_sec=5.0)
        assert pfut2.result().results[0].successful

        pb_queue_north = np.zeros((f_ny, f_nx, BINS), dtype=np.float64)
        pb_queue_north[7:9, 6:10, STANDING] = 0.85
        queue_bundle = FlowBundle(pb=pb_queue_north, origin_x=ox, origin_y=oy, resolution=f_res, room_cells=room_cells)
        flow_pub.publish(encode_flow_grid_message(queue_bundle))
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)

        queue_east_xy = request_plan(start_rc, goal_rc)
        assert (queue_east_xy[:, 1] < 2.75).sum() > (queue_east_xy[:, 1] > 2.75).sum()

    finally:
        stack.close()
        node.destroy_node()


def test_cflow_global_costmap_excludes_dynamic_obstacle_layer_while_local_retains_it() -> None:
    """Deliverable 2: cflow & cflow_isotropic configure global_costmap as static+mask+inflation only,
    while local_costmap retains live obstacle_layer + voxel_layer."""
    import copy

    from arena_rclpy_mixins.yaml_replace import YAMLReplacer

    arena_root = Path(__file__).resolve().parents[3]
    defaults_dir = arena_root / "arena_robots/arena_robots/config/nav2/defaults"
    full_nav2 = yaml.safe_load((arena_root / "arena_robots/arena_robots/config/nav2/nav2.yaml").read_text())
    nav2_template = {"global_costmap": full_nav2["global_costmap"], "local_costmap": full_nav2["local_costmap"]}
    default_planner: dict = {}
    for yf in sorted(defaults_dir.glob("*.yaml")):
        default_planner.update(yaml.safe_load(yf.read_text()) or {})

    base_vars = {
        "namespace": "/arena/env_0/jackal",
        "env_namespace": "/arena/env_0",
        "frame": "env_0/jackal_",
        "base_frame": "base_link",
        "odom_frame": "odom",
        "map_topic": "/arena/env_0/map",
        "footprint": "[[-0.25, -0.21], [0.25, -0.21], [0.25, 0.21], [-0.25, 0.21]]",
        "inflation_radius": 0.45,
        "observation_sources_string": "scan",
        "observation_sources_string_global": "scan",
        "observation_sources_string_planar": "scan",
        "observation_sources_dict": {},
        "observation_sources_dict_global": {},
        "observation_sources_dict_planar": {},
    }

    # Default non-cflow planners retain obstacle_layer in global_costmap.
    default_rendered = YAMLReplacer({**base_vars, **default_planner}).replace(copy.deepcopy(nav2_template))
    assert "obstacle_layer" in default_rendered["global_costmap"]["global_costmap"]["ros__parameters"]["plugins"]

    from arena_bringup.substitutions import YAMLMergeSubstitution

    for planner_name in ("cflow", "cflow_isotropic"):
        p_cfg = dict(yaml.safe_load((arena_root / f"arena_bringup/configs/nav2/planners/{planner_name}/planner_config.yaml").read_text()))
        costmap_overrides = p_cfg.pop("costmap_overrides", {})
        merged_template = YAMLMergeSubstitution._recursive_merge(copy.deepcopy(nav2_template), costmap_overrides)
        rendered = YAMLReplacer({**base_vars, **default_planner, **p_cfg}).replace(merged_template)
        global_plugins = rendered["global_costmap"]["global_costmap"]["ros__parameters"]["plugins"]
        local_plugins = rendered["local_costmap"]["local_costmap"]["ros__parameters"]["plugins"]
        assert global_plugins == ["static_layer", "mask_overlay_layer", "inflation_layer"]
        assert "obstacle_layer" not in global_plugins
        assert "voxel_layer" not in global_plugins
        assert local_plugins == ["obstacle_layer", "voxel_layer", "inflation_layer"]


def test_multi_env_confirm_world_tf_and_namespaced_flow_grid_env0_and_env1(tmp_path: Path) -> None:
    """Deliverable 1: Live Nav2 PlannerServer + static TF `map -> env_N/map` + namespaced `/arena/env_N/flow_grid`
    aligns local authored FlowBundle (0.025, 0.025) accurately in BOTH env_0 (+5.225, +5.300) and env_1 (+65.0, +5.300)."""
    import uuid

    import geometry_msgs.msg
    import tf2_ros
    from arena_cflow_planner import normalize_flow_topic
    from lifecycle_msgs.msg import Transition
    from lifecycle_msgs.srv import ChangeState
    from nav2_msgs.action import ComputePathToPose
    from nav_msgs.msg import OccupancyGrid
    from rclpy.action import ActionClient
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Float32MultiArray

    assert normalize_flow_topic("flow_grid", "/arena/env_0") == "/arena/env_0/flow_grid"
    assert normalize_flow_topic("/flow_grid", "/arena/env_1/") == "/arena/env_1/flow_grid"
    assert normalize_flow_topic("flow_grid", "") == "flow_grid"

    ny, nx = 50, 80
    res = 0.1
    free = np.zeros((ny, nx), dtype=bool)
    free[35:45, 5:75] = True
    free[10:20, 5:75] = True
    free[10:45, 5:15] = True
    free[10:45, 65:75] = True
    f_res = 0.5
    f_ny = int(round((ny * res) / f_res))
    f_nx = int(round((nx * res) / f_res))

    # Authored FlowBundle in local world coordinates (0.025, 0.025) with heavy westbound counterflow in North corridor.
    authored_flow_ox = 0.025
    authored_flow_oy = 0.025
    pb = np.zeros((f_ny, f_nx, BINS), dtype=np.float64)
    pb[7:9, 2:14, 0] = 0.75
    pb[7:9, 2:14, 7] = 0.75
    bundle = FlowBundle(
        pb=pb,
        origin_x=authored_flow_ox,
        origin_y=authored_flow_oy,
        resolution=f_res,
        authored_map_origin=(authored_flow_ox, authored_flow_oy),
    )

    if not rclpy.ok():
        rclpy.init()

    uid = uuid.uuid4().hex[:6]
    node = rclpy.create_node(f"cflow_multienv_harness_{uid}")
    static_tf = tf2_ros.StaticTransformBroadcaster(node)
    latched_qos = QoSProfile(
        depth=1,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        reliability=ReliabilityPolicy.RELIABLE,
    )

    envs = [
        ("env_0", 5.225, 5.300),
        ("env_1", 65.0, 5.300),
    ]
    transforms = []
    for env_name, ref_x, ref_y in envs:
        t = geometry_msgs.msg.TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id = "map"
        t.child_frame_id = f"{env_name}/map"
        t.transform.translation.x = ref_x
        t.transform.translation.y = ref_y
        t.transform.rotation.w = 1.0
        transforms.append(t)
    static_tf.sendTransform(transforms)

    stack = contextlib.ExitStack()
    try:
        for env_name, ref_x, ref_y in envs:
            map_topic = f"/arena/{env_name}/map_{uid}"
            flow_topic = normalize_flow_topic(f"flow_grid_{uid}", f"/arena/{env_name}")
            server_name = f"planner_server_{env_name}_{uid}"
            # each server's action of its own: a client must never reach the other env's server
            action_name = f"/{server_name}/compute_path_to_pose"
            server_log = tmp_path / f"{server_name}.log"

            map_pub = node.create_publisher(OccupancyGrid, map_topic, latched_qos)
            flow_pub = node.create_publisher(Float32MultiArray, flow_topic, latched_qos)

            occ = OccupancyGrid()
            occ.header.frame_id = "map"
            occ.info.resolution = res
            occ.info.width = nx
            occ.info.height = ny
            occ.info.origin.position.x = authored_flow_ox + ref_x
            occ.info.origin.position.y = authored_flow_oy + ref_y
            occ.info.origin.orientation.w = 1.0
            grid_vals = np.where(free, 0, 100).astype(np.int8)
            occ.data = grid_vals.ravel().tolist()
            map_pub.publish(occ)
            flow_pub.publish(encode_flow_grid_message(bundle))

            params_yaml = tmp_path / f"{server_name}.yaml"
            params_yaml.write_text(
                yaml.safe_dump(
                    {
                        server_name: {
                            "ros__parameters": {
                                "expected_planner_frequency": 5.0,
                                "planner_plugins": ["GridBased"],
                                "GridBased": {
                                    "plugin": "arena_cflow_planner::DirectionalFlowPlanner",
                                    "flow_topic": flow_topic,
                                    "env_map_frame": f"{env_name}/map",
                                    "alpha_parallel": 2.0,
                                    "alpha_opposing": 5.0,
                                    "alpha_standing": 5.0,
                                    "costmap_weight": 0.016,
                                },
                            }
                        },
                        "global_costmap": {
                            "global_costmap": {
                                "ros__parameters": {
                                    "global_frame": "map",
                                    "robot_base_frame": "map",
                                    "footprint": "[[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]",
                                    "resolution": res,
                                    "track_unknown_space": True,
                                    "always_send_full_costmap": True,
                                    "plugins": ["static_layer", "inflation_layer"],
                                    "static_layer": {
                                        "plugin": "nav2_costmap_2d::StaticLayer",
                                        "map_subscribe_transient_local": True,
                                        "map_topic": map_topic,
                                    },
                                    "inflation_layer": {
                                        "plugin": "nav2_costmap_2d::InflationLayer",
                                        "inflation_radius": 0.25,
                                        "cost_scaling_factor": 5.0,
                                    },
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            stack.enter_context(_planner_server(server_log, "-r", f"__node:={server_name}", "-r", f"compute_path_to_pose:={action_name}", "--params-file", str(params_yaml)))

            change_cli = node.create_client(ChangeState, f"/{server_name}/change_state")
            assert change_cli.wait_for_service(timeout_sec=15.0), f"{env_name}: no change_state service\n{_tail(server_log)}"
            for trans_id in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
                req = ChangeState.Request()
                req.transition.id = trans_id
                fut = change_cli.call_async(req)
                rclpy.spin_until_future_complete(node, fut, timeout_sec=15.0)
                assert fut.result() is not None and fut.result().success, f"{env_name}: transition {trans_id} got {fut.result()}\n{_tail(server_log)}"

            # Wait briefly for costmap + flow_grid latched delivery
            for _ in range(15):
                rclpy.spin_once(node, timeout_sec=0.05)

            act_cli = ActionClient(node, ComputePathToPose, action_name)
            assert act_cli.wait_for_server(timeout_sec=10.0)

            goal_msg = ComputePathToPose.Goal()
            goal_msg.planner_id = "GridBased"
            goal_msg.use_start = True
            goal_msg.start.header.frame_id = "map"
            goal_msg.start.pose.position.x = authored_flow_ox + ref_x + 10.5 * res
            goal_msg.start.pose.position.y = authored_flow_oy + ref_y + 27.5 * res
            goal_msg.start.pose.orientation.w = 1.0
            goal_msg.goal.header.frame_id = "map"
            goal_msg.goal.pose.position.x = authored_flow_ox + ref_x + 70.5 * res
            goal_msg.goal.pose.position.y = authored_flow_oy + ref_y + 27.5 * res
            goal_msg.goal.pose.orientation.w = 1.0

            send_fut = act_cli.send_goal_async(goal_msg)
            rclpy.spin_until_future_complete(node, send_fut, timeout_sec=10.0)
            gh = send_fut.result()
            assert gh is not None and gh.accepted
            res_fut = gh.get_result_async()
            rclpy.spin_until_future_complete(node, res_fut, timeout_sec=10.0)
            poses = res_fut.result().result.path.poses
            assert len(poses) > 10, f"{env_name}: status {res_fut.result().status}, {len(poses)} poses\n{_tail(server_log)}"

            local_y = np.array([p.pose.position.y - (authored_flow_oy + ref_y) for p in poses])
            # Eastbound leg meets opposing westbound crowd in North corridor (y > 2.75) -> detours via South (y < 2.75)!
            assert (local_y < 2.75).sum() > (local_y > 2.75).sum(), f"{env_name} failed coordinate alignment: expected South detour, got y range [{local_y.min():.2f}, {local_y.max():.2f}]"

            stack.close()  # this env's server is gone before the next one starts
    finally:
        stack.close()
        node.destroy_node()


def test_encode_flow_grid_zero_copy_array_roundtrip_and_speed() -> None:
    """[Perf #3]: encode_flow_grid_message uses zero-copy array('f', tobytes()) instead of Python float boxing,
    encoding a 400x400x9 (1.44M float32) grid in < 50 ms with exact decode parity."""
    import array
    import time

    from arena_cflow_planner.flow_io import FlowBundle, decode_flow_grid_message, encode_flow_grid_message

    rng = np.random.default_rng(7)
    pb = rng.random((400, 400, 9), dtype=np.float32)
    bundle = FlowBundle(
        pb=pb,
        origin_x=-10.0,
        origin_y=-12.5,
        resolution=0.1,
    )

    # Warm-up
    msg0 = encode_flow_grid_message(bundle)
    assert isinstance(msg0.data, array.array)

    t0 = time.perf_counter()
    msg = encode_flow_grid_message(bundle)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0, f"encode_flow_grid_message took {dt_ms:.2f} ms (expected < 50 ms)"

    decoded = decode_flow_grid_message(msg)
    assert (decoded.origin_x, decoded.origin_y) == pytest.approx((-10.0, -12.5))
    assert decoded.resolution == pytest.approx(0.1)
    assert (decoded.ny, decoded.nx) == (400, 400)
    assert np.array_equal(decoded.pb, pb)
