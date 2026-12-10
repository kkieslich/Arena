"""DisplayKind.PEDESTRIANS renderer: the env's arena_people_msgs/Pedestrians (`<env>/arena_peds`) → standing capsules.

The display's own topic is the ROS4HRI `humans` namespace, which rviz draws as skeletons; rerun has no skeleton
plugin, so this reads the env's pedestrian roster instead: one capsule per person in the roster's frame, labelled with
the name and agent type, its walking direction as an arrow.

`CrowdLog` sends per tick only what moves: positions, colors and headings. The capsule's size is logged once, static,
the labels when the roster changes; rerun keeps each component's last value. The replay converter uses it too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import rerun as rr
from arena_people_msgs.msg import Pedestrian, Pedestrians
from arena_runtime_msgs.msg import AdapterDisplay, RobotDescriptor
from arena_viz import DisplayKind, StyleSpec
from builtin_interfaces.msg import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy

from rerun_utils.entity_paths import display_path, in_frame
from rerun_utils.renderers._registry import RendererCtx, register
from rerun_utils.stream import Stream

RADIUS, HEIGHT = 0.22, 1.7
WALKING, IDLE = (60, 130, 230), (150, 150, 160)
#: The roster costs bytes and decoding per person, so a crowd updates at walking pace, not at the stream's cap.
CROWD_RATE_HZ = 10.0
HEADING_GAIN = 0.6
#: Labels are re-sent this often even if the roster stays, so they outlive the server's dropped history.
LABEL_REFRESH_TICKS = 100


@dataclass(frozen=True)
class Crowd:
    """One tick of a crowd: ground positions (n, 3), planar velocities (n, 2), who walks, and each one's label."""

    positions: np.ndarray
    velocities: np.ndarray
    walking: Sequence[bool]
    labels: Sequence[str]

    def __len__(self) -> int:
        return len(self.positions)

    def body_centers(self) -> np.ndarray:
        return self.positions + [0.0, 0.0, RADIUS]

    def heading_origins(self) -> np.ndarray:
        return self.positions + [0.0, 0.0, HEIGHT * 0.6]

    def heading_vectors(self) -> np.ndarray:
        return np.column_stack([self.velocities * HEADING_GAIN, np.zeros(len(self))])


def person_label(name: str, agent_type: str) -> str:
    base = name.rsplit("/", 1)[-1]
    return f"{base} ({agent_type})" if agent_type else base


def crowd_of(peds: Sequence[Pedestrian]) -> Crowd:
    """The crowd of a `Pedestrians` roster."""
    return Crowd(
        positions=np.array([[p.pose.position.x, p.pose.position.y, p.pose.position.z] for p in peds], dtype=float).reshape(-1, 3),
        velocities=np.array([[p.twist.linear.x, p.twist.linear.y] for p in peds], dtype=float).reshape(-1, 2),
        walking=[p.animation_state != Pedestrian.IDLE for p in peds],
        labels=[person_label(p.name, p.agent_type) for p in peds],
    )


class CrowdLog:
    """Logs a crowd under `entity`: `bodies` (capsules) and `headings` (arrows)."""

    def __init__(self, stream: Stream, entity: str, color: tuple[int, int, int] = WALKING) -> None:
        self._stream = stream
        self._entity = entity
        self._color = color
        self._shape_logged = False
        self._labels: list[str] = []
        self._ticks = 0

    def __call__(self, crowd: Crowd, frame_id: str, stamp: Time | None) -> None:
        if not len(crowd):
            self._labels = []
            self._stream.log(self._entity, rr.Clear(recursive=True), stamp=stamp)
            return
        bodies = f"{self._entity}/bodies"
        if not self._shape_logged:
            self._shape_logged = True
            self._stream.fixed(bodies, rr.Capsules3D.from_fields(lengths=[HEIGHT - 2 * RADIUS], radii=[RADIUS], fill_mode="solid"))
        labels = list(crowd.labels)
        renew = labels != self._labels or self._ticks % LABEL_REFRESH_TICKS == 0
        self._labels = labels
        self._ticks += 1
        frame = in_frame(frame_id)
        colors = [self._color if walks else IDLE for walks in crowd.walking]
        self._stream.log(bodies, rr.Capsules3D.from_fields(translations=crowd.body_centers(), colors=colors, labels=labels if renew else None), *frame, stamp=stamp)
        self._stream.log(f"{self._entity}/headings", rr.Arrows3D(origins=crowd.heading_origins(), vectors=crowd.heading_vectors(), colors=[self._color]), *frame, stamp=stamp)


@register(DisplayKind.PEDESTRIANS)
def render_pedestrians(d: AdapterDisplay, robot: RobotDescriptor | None, ctx: RendererCtx) -> None:
    style = StyleSpec.from_json(d.style_json)
    if not style.enabled:
        return
    log = CrowdLog(ctx.stream, display_path(ctx.env_id, robot, d.name), style.color or WALKING)

    def cb(msg: Pedestrians) -> None:
        log(crowd_of(list(msg.pedestrians)), msg.header.frame_id, msg.header.stamp)

    topic = peds_topic(ctx.env_namespace)
    sub = ctx.stream.subscriber(topic, cb, max_rate_hz=CROWD_RATE_HZ)
    ctx.node.create_subscription(Pedestrians, topic, sub, QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))


def peds_topic(env_namespace: str) -> str:
    """The env's pedestrian roster: `<env namespace>/arena_peds`, published there whatever the tf mode."""
    return f"{env_namespace.rstrip('/')}/arena_peds"
