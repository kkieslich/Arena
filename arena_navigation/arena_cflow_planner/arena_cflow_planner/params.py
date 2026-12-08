"""ROS parameter declarations for the cflow_grid_publisher node."""

from __future__ import annotations

from arena_rclpy_mixins.params import Param

FLOW_MAP_PATH = Param[str](
    "flow_map_path",
    "",
    "Filesystem path to the .npz, .npy, or .json 9-channel crowd-flow map.",
)
FLOW_KEY = Param[str](
    "flow_key",
    "p_hat",
    "Flow prior key inside an .npz bundle (p_hat, p_old, anchored, outdated, cliff, queuing, oracle).",
)
FLOW_TOPIC = Param[str](
    "flow_topic",
    "flow_grid",
    "Latched Float32MultiArray topic consumed by DirectionalFlowPlanner.",
)
ENV_NAMESPACE = Param[str](
    "env_namespace",
    "",
    "Optional environment namespace prefix (e.g. /arena/env_0) for multi-env flow_grid publishing.",
)
T_BASE = Param[float](
    "t_base",
    -1.0,
    "Override total base pedestrian-seconds T_base (<= 0 reads from sidecar JSON).",
)
DURATION = Param[float](
    "duration",
    -1.0,
    "Override recording duration D in seconds (<= 0 reads from sidecar JSON).",
)
