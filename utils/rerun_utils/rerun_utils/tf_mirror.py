"""Subscribe to the env's tf and tf_static, mirror them into rerun as named transform frames."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import rclpy.clock
import rclpy.qos
import rerun as rr
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from rerun_utils.entity_paths import ENV_ORIGIN, frame_name, root_path, tf_path
from rerun_utils.stream import Stream

if TYPE_CHECKING:
    from rerun_utils.renderers._registry import BridgeNode

SAME_TRANSFORM_TOLERANCE = 1e-5
ROOT_SETTLE_S = 0.3
#: How often a live bridge re-sends an unmoved transform: the server drops old data, and a viewer that joins later
#: cannot place a parked robot without it.
REFRESH_S = 2.0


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
    """The last transform logged into each frame, to tell a moved one from a repeat; a repeat counts as moved once
    `refresh_s` have passed since it was logged (0 = never)."""

    def __init__(self, refresh_s: float = 0.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._last: dict[str, tuple[str, tuple[float, ...]]] = {}
        self._logged_at: dict[str, float] = {}
        self._refresh_s = refresh_s
        self._clock = clock

    def changed(self, child: str, parent: str, values: tuple[float, ...]) -> bool:
        last, now = self._last.get(child), self._clock()
        due = self._refresh_s > 0 and now - self._logged_at.get(child, now) >= self._refresh_s
        if not due and last is not None and last[0] == parent and max(abs(a - b) for a, b in zip(last[1], values, strict=True)) < SAME_TRANSFORM_TOLERANCE:
            return False
        self._last[child] = (parent, values)
        self._logged_at[child] = now
        return True

    def last(self, child: str) -> tuple[str, tuple[float, ...]] | None:
        """The parent and (x, y, z, qx, qy, qz, qw) last logged into `child`."""
        return self._last.get(child)


def rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = qx * qx + qy * qy + qz * qz + qw * qw
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (qy * qy + qz * qz), s * (qx * qy - qz * qw), s * (qx * qz + qy * qw)],
            [s * (qx * qy + qz * qw), 1 - s * (qx * qx + qz * qz), s * (qy * qz - qx * qw)],
            [s * (qx * qz - qy * qw), s * (qy * qz + qx * qw), 1 - s * (qx * qx + qy * qy)],
        ]
    )


class TFMirror:
    """Long-lived `<tf_namespace>/tf` subscriber that logs transforms as child -> parent frame relations.

    Rerun then chains the frames as tf does, and every renderer puts its data in its message's frame (`in_frame`).
    A frame that is no transform's child roots the tree: it is tied to the recording root (`ENV_ORIGIN`), so views
    on `/` reach it, and untied again if a transform into it arrives later.

    Dynamic transforms are mirrored only into the frames something is drawn in and their ancestors (`need_frame`, which
    the stream calls for every frame it logs data in), or into every frame once the TF display asks for the whole tree
    (`mirror_all`). The rest, a crowd's hundreds of per-agent frames, keep just their latest transform until a drawing
    needs them, so the stream grows with what is drawn, not with the size of the tf tree.
    """

    def __init__(
        self,
        node: BridgeNode,
        stream: Stream,
        env_id: int,
        tf_namespace: str = "",
        *,
        defer_roots: bool = False,
        subscribe: bool = True,
        clock: Callable[[], float] = time.monotonic,
        root_settle_s: float = ROOT_SETTLE_S,
        refresh_s: float = 0.0,
    ) -> None:
        self._node = node
        self._stream = stream
        self._env_id = env_id
        self._defer_roots = defer_roots
        self._clock = clock
        self._root_settle_s = root_settle_s
        self._tree = TFTree()
        self._memo = TransformMemo(refresh_s, clock)
        self._root_since: dict[str, float] = {}
        self._tied_roots: set[str] = set()
        self._lock = threading.RLock()
        self._mirror_all = False
        self._needed: set[str] = set()
        self._parent: dict[str, str] = {}
        self._latest: dict[str, TransformStamped] = {}
        stream.on_frame = self.need_frame
        # subscribe=False: the caller feeds on_tf / on_tf_static itself (the offline replay binds the recorded tf channels).
        self._dyn_sub = node.create_subscription(TFMessage, f"{tf_namespace}/tf", self.on_tf, rclpy.qos.QoSProfile(depth=100)) if subscribe else None
        self._static_sub = (
            node.create_subscription(
                TFMessage,
                f"{tf_namespace}/tf_static",
                self.on_tf_static,
                rclpy.qos.QoSProfile(depth=100, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL),
            )
            if subscribe
            else None
        )
        create_timer = getattr(node, "create_timer", None)
        if not defer_roots and callable(create_timer) and root_settle_s > 0:
            self._root_timer = create_timer(
                root_settle_s,
                self._sync_roots,
                clock=rclpy.clock.Clock(clock_type=rclpy.clock.ClockType.STEADY_TIME),
            )
        else:
            self._root_timer = None

    @property
    def tree(self) -> TFTree:
        return self._tree

    @property
    def needed(self) -> frozenset[str]:
        """The frames whose dynamic transforms are mirrored (all seen ones after `mirror_all`)."""
        with self._lock:
            return frozenset(self._parent) if self._mirror_all else frozenset(self._needed)

    def to_root(self, frame_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Rotation and translation from `frame_id` into the root of its tree, through the transforms logged so far
        (identity for a root or a frame no logged transform reaches)."""
        rotation, translation = np.eye(3), np.zeros(3)
        frame, seen = frame_name(frame_id), set()
        with self._lock:
            while frame and frame not in seen and (last := self._memo.last(frame)) is not None:
                seen.add(frame)
                parent, (x, y, z, qx, qy, qz, qw) = last
                step = rotation_matrix(qx, qy, qz, qw)
                rotation, translation = step @ rotation, step @ translation + np.array([x, y, z])
                frame = parent
        return rotation, translation

    def _note_ties(self, ties: list[Tie]) -> None:
        now = self._clock()
        for tie in ties:
            if tie.tied:
                self._root_since.setdefault(tie.frame, now)
            else:
                self._root_since.pop(tie.frame, None)

    def _sync_roots(self) -> None:
        if self._defer_roots:
            return
        with self._lock:
            now = self._clock()
            current_roots = self._tree.roots - self._tree.children
            for stale in sorted(self._tied_roots - current_roots):
                self._tied_roots.remove(stale)
                self._stream.fixed(root_path(self._env_id, stale), rr.Transform3D.from_fields(clear_unset=True))
            for root in sorted(current_roots - self._tied_roots):
                since = self._root_since.setdefault(root, now)
                if now - since >= self._root_settle_s:
                    self._tied_roots.add(root)
                    self._stream.fixed(root_path(self._env_id, root), rr.Transform3D(child_frame=root, parent_frame=ENV_ORIGIN))

    def need_frame(self, frame_id: str) -> None:
        """Mirror the dynamic transforms into `frame_id` and its ancestors from now on, catching up their latest ones;
        a frame no transform has reached yet is tied to the env's origin until one does."""
        frame = frame_name(frame_id)
        if not frame or self._mirror_all:
            return
        with self._lock:
            if frame in self._needed:
                return
            pending: list[TransformStamped] = []
            top = frame
            while frame and frame not in self._needed:
                self._needed.add(frame)
                if (latest := self._latest.pop(frame, None)) is not None:
                    pending.append(latest)
                top = frame
                frame = self._parent.get(frame, "")
            self._catch_up(pending[::-1])
            self.ensure_root(top)

    def mirror_all(self) -> None:
        """Mirror every dynamic transform from now on, the whole tree (the TF display)."""
        with self._lock:
            if self._mirror_all:
                return
            self._mirror_all = True
            pending = list(self._latest.values())
            self._latest.clear()
            self._catch_up(pending)

    def _catch_up(self, transforms: list[TransformStamped]) -> None:
        """Log transforms held back until now, parents first, past the rate cap (each frame once)."""
        if not transforms:
            return
        for t in transforms:
            self._note_ties(self._tree.ingest(frame_name(t.child_frame_id), frame_name(t.header.frame_id)))
            self._log(t, static=False)
        self._sync_roots()

    def _wanted(self, transforms: list[TransformStamped]) -> list[TransformStamped]:
        """The transforms to mirror now; the others only update their frame's parent and latest transform."""
        wanted: list[TransformStamped] = []
        parents: list[str] = []
        with self._lock:
            for t in transforms:
                child, parent = frame_name(t.child_frame_id), frame_name(t.header.frame_id)
                if not child:
                    continue
                self._parent[child] = parent
                if self._mirror_all or child in self._needed:
                    wanted.append(t)
                    parents.append(parent)
                else:
                    self._latest[child] = t
            for parent in parents:
                self.need_frame(parent)
        return wanted

    def on_tf(self, msg: TFMessage) -> None:
        wanted = self._wanted(list(msg.transforms))
        with self._lock:
            for t in wanted:
                self._note_ties(self._tree.ingest(frame_name(t.child_frame_id), frame_name(t.header.frame_id)))
        for t in wanted:
            self._stream.offer(("tf", t.child_frame_id), lambda t=t: self._log(t, static=False))
        self._sync_roots()

    def on_tf_static(self, msg: TFMessage) -> None:
        with self._lock:
            for t in msg.transforms:
                child, parent = frame_name(t.child_frame_id), frame_name(t.header.frame_id)
                if child:
                    self._parent[child] = parent
                self._note_ties(self._tree.ingest(child, parent))
            for t in msg.transforms:
                self._log(t, static=True)
            # A drawing in a static child needs the dynamic transforms above it (laser -> base_link -> odom -> map).
            for t in msg.transforms:
                if frame_name(t.child_frame_id) in self._needed:
                    self.need_frame(t.header.frame_id)
        self._sync_roots()

    def ensure_root(self, frame_id: str) -> None:
        """Tie an orphan frame (referenced by geometry when no transform mentions it) to `ENV_ORIGIN`."""
        clean = frame_name(frame_id)
        with self._lock:
            if self._tree.add_orphan_root(clean) and not self._defer_roots:
                self._root_since.setdefault(clean, self._clock())
                self._sync_roots()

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
        with self._lock:
            if not self._memo.changed(child, parent, (tr.x, tr.y, tr.z, q.x, q.y, q.z, q.w)):
                return
            self._note_ties(self._tree.ingest(child, parent))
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
