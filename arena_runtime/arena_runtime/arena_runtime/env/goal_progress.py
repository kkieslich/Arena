"""Per-robot goal progress tracking across an episode, ROS-independent."""

from __future__ import annotations

import math

import attrs

STALL_RADIUS = 1.0


@attrs.define
class GoalProgress:
    """Start distance, running-minimum distance, and path length for one robot's active goal."""

    start_dist: float = 0.0
    min_dist: float = 0.0
    path_length: float = 0.0
    _last_xy: tuple[float, float] | None = attrs.field(default=None, init=False, repr=False)
    _anchor_xy: tuple[float, float] | None = attrs.field(default=None, init=False, repr=False)
    _anchor_t: float = attrs.field(default=0.0, init=False, repr=False)

    @property
    def closed_fraction(self) -> float:
        """Fraction of start distance closed so far; 1.0 when start distance was zero."""
        if self.start_dist <= 0.0:
            return 1.0
        return (self.start_dist - self.min_dist) / self.start_dist

    def stalled_for(self, t: float) -> float:
        """Sim seconds the robot has stayed within STALL_RADIUS of one spot."""
        return t - self._anchor_t

    def sample(self, xy: tuple[float, float], goal_xy: tuple[float, float], t: float) -> None:
        dist = math.hypot(xy[0] - goal_xy[0], xy[1] - goal_xy[1])
        if self._anchor_xy is None or math.hypot(xy[0] - self._anchor_xy[0], xy[1] - self._anchor_xy[1]) > STALL_RADIUS:
            self._anchor_xy = xy
            self._anchor_t = t
        if self._last_xy is None:
            self.start_dist = dist
            self.min_dist = dist
        else:
            self.min_dist = min(self.min_dist, dist)
            self.path_length += math.hypot(xy[0] - self._last_xy[0], xy[1] - self._last_xy[1])
        self._last_xy = xy


class GoalProgressTracker:
    """Per-robot GoalProgress keyed by robot name, restarted on every phase change, reset once per episode."""

    def __init__(self) -> None:
        self._by_robot: dict[str, GoalProgress] = {}
        self._phase: dict[str, object] = {}
        self._waiting: set[str] = set()
        self._episode_path: dict[str, float] = {}
        self._episode_last_xy: dict[str, tuple[float, float]] = {}

    def reset(self) -> None:
        self._by_robot.clear()
        self._phase.clear()
        self._waiting.clear()
        self._episode_path.clear()
        self._episode_last_xy.clear()

    def sample(
        self,
        name: str,
        xy: tuple[float, float],
        goal_xy: tuple[float, float],
        t: float,
        *,
        phase: object = None,
        waiting: bool = False,
    ) -> None:
        prev_xy = self._episode_last_xy.get(name)
        if prev_xy is None:
            self._episode_path.setdefault(name, 0.0)
        else:
            self._episode_path[name] = self._episode_path.get(name, 0.0) + math.hypot(xy[0] - prev_xy[0], xy[1] - prev_xy[1])
        self._episode_last_xy[name] = xy
        if self._phase.get(name, phase) != phase:
            self._by_robot.pop(name, None)
        self._phase[name] = phase
        if waiting:
            self._waiting.add(name)
        else:
            self._waiting.discard(name)
        self._by_robot.setdefault(name, GoalProgress()).sample(xy, goal_xy, t)

    def idle(self, name: str) -> None:
        """Mark a robot without an active goto as not stalled until its next sample."""
        self._waiting.add(name)

    def longest_stall(self, t: float) -> float:
        """Longest stall among robots that have not arrived at their goto and are not idle, 0.0 if there are none."""
        return max(
            (p.stalled_for(t) for name, p in self._by_robot.items() if name not in self._waiting),
            default=0.0,
        )

    def least_progress_robot(self) -> tuple[str, GoalProgress] | None:
        """Name and GoalProgress of the tracked robot with the lowest closed fraction, or None if nothing was sampled."""
        if not self._by_robot:
            return None
        return min(self._by_robot.items(), key=lambda item: item[1].closed_fraction)

    def least_progress(self) -> GoalProgress | None:
        """Tracked robot with the lowest closed fraction, or None if nothing was sampled."""
        item = self.least_progress_robot()
        return None if item is None else item[1]

    def episode_path_length(self, name: str | None = None) -> float:
        """Cumulative episode distance for `name` across phase changes, or for the least-progress robot when omitted."""
        if name is not None:
            return self._episode_path.get(name, 0.0)
        item = self.least_progress_robot()
        if item is not None:
            return self._episode_path.get(item[0], 0.0)
        return max(self._episode_path.values(), default=0.0)
