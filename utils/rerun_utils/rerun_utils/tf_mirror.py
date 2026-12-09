"""Subscribe to the env's tf and tf_static, mirror them into rerun as named transform frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import rclpy.qos
import rerun as rr
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from rerun_utils.entity_paths import ENV_ORIGIN, frame_name, root_path, tf_path
from rerun_utils.stream import Stream

if TYPE_CHECKING:
    from rerun_utils.renderers._registry import BridgeNode

SAME_TRANSFORM_TOLERANCE = 1e-5


@dataclass(frozen=True)
class Tie:
    """Tie the root `frame` to the env's origin, or untie it once a transform into it arrives."""

    frame: str
    tied: bool


class TFTree:
    """The frames seen so far; the ones that are no transform's child are the roots tied to the env's origin."""

    def __init__(self) -> None:
        self._children: set[str] = set()
        self._roots: set[str] = set()

    @property
    def roots(self) -> frozenset[str]:
        return frozenset(self._roots)

    @property
    def children(self) -> frozenset[str]:
        return frozenset(self._children)

    def known(self, frame: str) -> bool:
        clean = frame_name(frame)
        return not clean or clean in self._children or clean in self._roots

    def add_orphan_root(self, frame: str) -> bool:
        clean = frame_name(frame)
        if not clean or self.known(clean):
            return False
        self._roots.add(clean)
        return True

    def ingest(self, child: str, parent: str) -> list[Tie]:
        """Record the transform of `child` into `parent`; the ties to log, whatever order transforms arrive in."""
        ties: list[Tie] = []
        if child in self._roots:
            self._roots.remove(child)
            ties.append(Tie(child, False))
        self._children.add(child)
        if parent not in self._children and parent not in self._roots:
            self._roots.add(parent)
            ties.append(Tie(parent, True))
        return ties


class TransformMemo:
    """The last transform logged into each frame, to tell a moved one from a repeat."""

    def __init__(self) -> None:
        self._last: dict[str, tuple[str, tuple[float, ...]]] = {}

    def changed(self, child: str, parent: str, values: tuple[float, ...]) -> bool:
        last = self._last.get(child)
        if last is not None and last[0] == parent and max(abs(a - b) for a, b in zip(last[1], values, strict=True)) < SAME_TRANSFORM_TOLERANCE:
            return False
        self._last[child] = (parent, values)
        return True


class TFMirror:
    """Long-lived `<tf_namespace>/tf` subscriber that logs each transform as a child -> parent frame relation.

    Rerun then chains the frames as tf does, and every renderer puts its data in its message's frame (`in_frame`).
    A frame that is no transform's child roots the tree: it is tied to the recording root (`ENV_ORIGIN`), so views
    on `/` reach it, and untied again if a transform into it arrives later.
    """

    def __init__(
        self,
        node: BridgeNode,
        stream: Stream,
        env_id: int,
        tf_namespace: str = "",
        *,
        defer_roots: bool = False,
    ) -> None:
        self._node = node
        self._stream = stream
        self._env_id = env_id
        self._defer_roots = defer_roots
        self._tree = TFTree()
        self._memo = TransformMemo()
        self._dyn_sub = node.create_subscription(
            TFMessage,
            f"{tf_namespace}/tf",
            self.on_tf,
            rclpy.qos.QoSProfile(depth=100),
        )
        self._static_sub = node.create_subscription(
            TFMessage,
            f"{tf_namespace}/tf_static",
            self.on_tf_static,
            rclpy.qos.QoSProfile(
                depth=100,
                durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )

    @property
    def tree(self) -> TFTree:
        return self._tree

    def on_tf(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            self._stream.offer(("tf", t.child_frame_id), lambda t=t: self._log(t, static=False))

    def on_tf_static(self, msg: TFMessage) -> None:
        for t in msg.transforms:
            self._log(t, static=True)

    def ensure_root(self, frame_id: str) -> None:
        """Tie an orphan frame (referenced by geometry when no transform mentions it) to `ENV_ORIGIN`."""
        clean = frame_name(frame_id)
        if self._tree.add_orphan_root(clean) and not self._defer_roots:
            self._stream.fixed(root_path(self._env_id, clean), rr.Transform3D(child_frame=clean, parent_frame=ENV_ORIGIN))

    def flush_roots(self) -> None:
        """Emit `ENV_ORIGIN` ties strictly for the final remaining roots when `defer_roots=True`."""
        children = self._tree.children
        for root in sorted(self._tree.roots):
            if root and root not in children:
                self._stream.fixed(root_path(self._env_id, root), rr.Transform3D(child_frame=root, parent_frame=ENV_ORIGIN))

    def _log(self, t: TransformStamped, static: bool) -> None:
        child, parent = frame_name(t.child_frame_id), frame_name(t.header.frame_id)
        tr = t.transform.translation
        q = t.transform.rotation
        if not self._memo.changed(child, parent, (tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)):
            return
        ties = self._tree.ingest(child, parent)
        if not self._defer_roots:
            for tie in ties:
                if tie.tied:
                    self._stream.fixed(root_path(self._env_id, tie.frame), rr.Transform3D(child_frame=tie.frame, parent_frame=ENV_ORIGIN))
                else:
                    self._stream.fixed(root_path(self._env_id, tie.frame), rr.Clear(recursive=False))
        transform = rr.Transform3D(
            translation=[tr.x, tr.y, tr.z],
            rotation=rr.Quaternion(xyzw=[q.x, q.y, q.z, q.w]),
            child_frame=child,
            parent_frame=parent,
        )
        if static:
            self._stream.fixed(tf_path(self._env_id, child), transform)
        else:
            self._stream.log(tf_path(self._env_id, child), transform, stamp=t.header.stamp)
