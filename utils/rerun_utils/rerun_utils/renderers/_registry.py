"""Internal REGISTRY and register decorator for rerun display kinds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from arena_rclpy_mixins.Time import TimeNode
from arena_runtime_msgs.msg import AdapterDisplay, RobotDescriptor
from arena_viz import DisplayKind

from rerun_utils.stream import Stream

if TYPE_CHECKING:
    from rerun_utils.mcap_replay import ReplayNode
    from rerun_utils.scene import SceneBounds
    from rerun_utils.tf_mirror import TFMirror

type BridgeNode = TimeNode | ReplayNode


@dataclass
class RendererCtx:
    """Bridge context handed to every renderer."""

    env_id: int
    node: BridgeNode
    stream: Stream
    env_namespace: str = ""  # where the env's topics live, e.g. /arena/env_0 (its task generator's namespace)
    tf: TFMirror | None = None  # the env's tf mirror, for displays that want more of the tree than drawings need
    world: SceneBounds | None = None  # the env's world geometry (env-level static displays), which the 3D view frames


RendererFn = Callable[[AdapterDisplay, "RobotDescriptor | None", RendererCtx], None]

REGISTRY: dict[DisplayKind, RendererFn] = {}


def register(kind: DisplayKind) -> Callable[[RendererFn], RendererFn]:
    """Decorator that registers a renderer for a DisplayKind."""

    def decorator(fn: RendererFn) -> RendererFn:
        REGISTRY[kind] = fn
        return fn

    return decorator
