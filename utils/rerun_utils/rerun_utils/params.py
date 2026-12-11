"""Node parameters of the rerun bridge."""

from __future__ import annotations

from arena_rclpy_mixins.params import Param, Range

WEB_PORT = Param[int]('web_port', 9090, 'Port of the rerun web viewer.', constraint=Range(lo=1, hi=65535))
GRPC_PORT = Param[int]('grpc_port', 9876, 'Port of the rerun gRPC server.', constraint=Range(lo=1, hi=65535))
MEMORY_LIMIT = Param[str](
    'memory_limit',
    '32MiB',
    'Most memory the gRPC server buffers for viewers that connect later, in rerun size syntax (32MiB, 2GB, 25%). The bridge grows by this much while the buffer fills, and a (re)connecting viewer downloads all of it: about ten seconds of a crowd run. A long history froze joining browsers; keep it well above the static data (walls, map images), which Rerun drops too once that alone exceeds the limit.',
)
MAX_RATE_HZ = Param[float]('max_rate_hz', 30.0, 'Most updates a second logged per topic and tf frame (0 = uncapped).', constraint=Range(lo=0.0))
FLUSH_RATE_HZ = Param[float](
    'flush_rate_hz',
    4.0,
    'Most times a second the bridge sends what it logged: how often the picture updates. Higher is smoother, but a browser that draws slowly falls behind on the number of messages.',
    constraint=Range(lo=0.5),
)
IDLE_TIMEOUT_S = Param[float](
    'idle_timeout_s',
    0.0,
    'Exit after this many seconds without a viewer on the gRPC port, counted from the start (0 = run until stopped). On-demand views set it, bridges the env launches keep 0.',
    constraint=Range(lo=0.0),
)
BRIDGE_PARAMS = (WEB_PORT, GRPC_PORT, MEMORY_LIMIT, MAX_RATE_HZ, FLUSH_RATE_HZ, IDLE_TIMEOUT_S)
