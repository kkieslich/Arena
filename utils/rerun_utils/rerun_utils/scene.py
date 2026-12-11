"""Where the 3D view looks: the env's world (its walls, objects and map), not everything that is drawn.

Rerun's default camera frames the bounds of all data. A robot parked far outside the world (a stationary robot at
(1000, 1000) in a crowd-only contest) then makes the scene a kilometre wide: the world shrinks to a few pixels, thin
walls vanish, and every zoom step jumps tens of metres. The bridge instead collects the env-level static geometry the
renderers log, resolves it into the recording root through the mirrored tf, and points the view's eye at it.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb

from rerun_utils.entity_paths import frame_name

#: Component fields that hold 3D positions in the archetypes world geometry is logged with.
POSITION_FIELDS = ("positions", "strips", "centers", "translations", "vertex_positions", "origins")
#: The eye looks at the world's center from this direction (a unit vector): above and south of it.
EYE_DIRECTION = np.array([0.0, -0.6, 0.8])
#: The world fits the view within this angle either side of its middle; rerun's eye sees 27.5 degrees up and down.
EYE_FIT = math.radians(25.0)
MIN_SPAN_M = 1.0

type Bounds = tuple[np.ndarray, np.ndarray]
type RootTransform = Callable[[str], tuple[np.ndarray, np.ndarray] | None]


def _flat(array: pa.Array) -> pa.Array:
    while isinstance(array, pa.ListArray | pa.LargeListArray | pa.FixedSizeListArray):
        array = array.flatten()
    return array


def positions(components: Iterable[rr.AsComponents]) -> np.ndarray:
    """The 3D positions in the archetypes' position fields, as (n, 3); empty when they hold none."""
    found: list[np.ndarray] = []
    for component in components:
        if isinstance(component, rr.CoordinateFrame):
            continue
        for batch in component.as_component_batches():
            name = batch.component_descriptor().component.rsplit(":", 1)[-1]
            if name not in POSITION_FIELDS:
                continue
            values = _flat(batch.as_arrow_array()).to_numpy(zero_copy_only=False).astype(float)
            if values.size and values.size % 3 == 0:
                found.append(values.reshape(-1, 3))
    return np.concatenate(found) if found else np.empty((0, 3))


def _corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


class SceneBounds:
    """The env's world geometry, as one box per frame it was logged in; `resolve` puts them into the recording root."""

    def __init__(self) -> None:
        self._boxes: dict[str, Bounds] = {}
        self._lock = threading.Lock()

    def add(self, frame_id: str, *components: rr.AsComponents) -> None:
        pts = positions(components)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if not len(pts):
            return
        frame = frame_name(frame_id)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        with self._lock:
            if frame in self._boxes:
                old_lo, old_hi = self._boxes[frame]
                lo, hi = np.minimum(lo, old_lo), np.maximum(hi, old_hi)
            self._boxes[frame] = (lo, hi)

    def resolve(self, to_root: RootTransform) -> Bounds | None:
        """The box around all world geometry in the recording root, None before there is any."""
        with self._lock:
            boxes = dict(self._boxes)
        corners: list[np.ndarray] = []
        for frame, (lo, hi) in boxes.items():
            rotation, translation = to_root(frame) or (np.eye(3), np.zeros(3))
            corners.append(_corners(lo, hi) @ rotation.T + translation)
        if not corners:
            return None
        every = np.concatenate(corners)
        return every.min(axis=0), every.max(axis=0)


def span(bounds: Bounds) -> float:
    lo, hi = bounds
    return max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), MIN_SPAN_M)


def eye(bounds: Bounds) -> rrb.EyeControls3D:
    """An orbit eye on the world's center, looking down at it from the south, far enough to see all of it."""
    lo, hi = bounds
    center = (lo + hi) / 2.0
    corners = _corners(lo, hi) - center
    up = np.cross([1.0, 0.0, 0.0], -EYE_DIRECTION)
    # a corner is in view when its offset across the view is within EYE_FIT's share of its distance along it
    across = np.maximum(np.abs(corners[:, 0]), np.abs(corners @ up))
    distance = max(float((across / math.tan(EYE_FIT) + corners @ EYE_DIRECTION).max()), MIN_SPAN_M)
    return rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital, position=center + EYE_DIRECTION * distance, look_target=center, eye_up=[0.0, 0.0, 1.0])


def moved(old: Bounds | None, new: Bounds, tolerance: float = 0.05) -> bool:
    """Whether `new` differs from `old` by more than `tolerance` of the world's span (always when there was none)."""
    if old is None:
        return True
    limit = tolerance * span(new)
    return bool(np.abs(old[0] - new[0]).max() > limit or np.abs(old[1] - new[1]).max() > limit)
