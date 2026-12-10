"""Latched ROS 2 publisher node for serving and live-reloading 9-channel crowd-flow grids."""

from __future__ import annotations

import sys
from collections.abc import Sequence

import rclpy
from arena_rclpy_mixins.params import declare
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray

from arena_cflow_planner import params as cflow_params
from arena_cflow_planner.flow_io import encode_flow_grid_message, load_flow_bundle, normalize_flow_topic


class FlowGridPublisherNode(Node):
    """Publishes a 9-channel FlowBundle with transient-local QoS and reloads on parameter updates."""

    def __init__(self) -> None:
        super().__init__("cflow_grid_publisher")
        self._path = declare(self, cflow_params.FLOW_MAP_PATH)
        self._key = declare(self, cflow_params.FLOW_KEY)
        self._topic = declare(self, cflow_params.FLOW_TOPIC)
        self._env_ns = declare(self, cflow_params.ENV_NAMESPACE)
        self._t_base = declare(self, cflow_params.T_BASE)
        self._duration = declare(self, cflow_params.DURATION)

        qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        resolved_topic = normalize_flow_topic(self._topic.value, self._env_ns.value)
        self._pub = self.create_publisher(Float32MultiArray, resolved_topic, qos)
        self._resolved_topic = resolved_topic
        self.add_on_set_parameters_callback(self._on_params)

        if self._path.value:
            self.publish_from_file(self._path.value, self._key.value)

    def publish_from_file(self, path: str, key: str) -> None:
        tb = self._t_base.value if self._t_base.value > 0.0 else None
        dur = self._duration.value if self._duration.value > 0.0 else None
        bundle = load_flow_bundle(path, key, t_base=tb, duration=dur)
        msg = encode_flow_grid_message(bundle)
        self._pub.publish(msg)
        self.get_logger().info(f"Published flow grid {path!r} [{key}] on {self._resolved_topic!r} ({bundle.nx}x{bundle.ny} @ {bundle.resolution:.3f} m)")

    def _on_params(self, updates: Sequence[rclpy.Parameter]) -> SetParametersResult:
        next_path = self._path.value
        next_key = self._key.value
        changed = False
        for p in updates:
            if p.name == "flow_map_path":
                next_path = str(p.value)
                changed = True
            elif p.name == "flow_key":
                next_key = str(p.value)
                changed = True
        if changed and next_path:
            try:
                self.publish_from_file(next_path, next_key)
            except Exception as exc:  # noqa: BLE001
                return SetParametersResult(successful=False, reason=str(exc))
        return SetParametersResult(successful=True)


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node = FlowGridPublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
