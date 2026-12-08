"""Parity tests against the Stage 2 f2_cflow reference and live Nav2 PlannerServer ComputePathToPose verification."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import rclpy
import scipy.sparse as sp
import yaml
from action_msgs.msg import GoalStatus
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

    rclpy.init()
    node = Node("test_cflow_harness")
    proc: subprocess.Popen[bytes] | None = None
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

        proc = subprocess.Popen(
            [
                "ros2",
                "run",
                "nav2_planner",
                "planner_server",
                "--ros-args",
                "--params-file",
                str(params_yaml),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        change_cli = node.create_client(ChangeState, "/planner_server/change_state")
        assert change_cli.wait_for_service(timeout_sec=15.0), "planner_server change_state service did not appear"

        for transition_id in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
            req = ChangeState.Request()
            req.transition.id = transition_id
            fut = change_cli.call_async(req)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=15.0)
            resp = fut.result()
            assert resp is not None and resp.success, f"Lifecycle transition {transition_id} failed"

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
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
