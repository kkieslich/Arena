"""The viewer layout of an env: the 3D scene, a 2D view per camera, a plot per scalar series."""

from __future__ import annotations

from collections.abc import Sequence

import rerun.blueprint as rrb
from arena_viz import DisplayKind

from rerun_utils.scene import Bounds, eye
from rerun_utils.stream import TIMELINE

PLOT_WINDOW_S = 10.0
SIDE_KINDS = (DisplayKind.IMAGE, DisplayKind.IMU)


def time_series_view(entity: str, name: str) -> rrb.TimeSeriesView:
    window = rrb.VisibleTimeRange(
        TIMELINE,
        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-PLOT_WINDOW_S),
        end=rrb.TimeRangeBoundary.cursor_relative(),
    )
    return rrb.TimeSeriesView(origin=entity, name=name, time_ranges=window)


def side_view(kind: DisplayKind, entity: str, name: str) -> rrb.View:
    if kind == DisplayKind.IMAGE:
        return rrb.Spatial2DView(origin=entity, name=name)
    return time_series_view(entity, name)


def blueprint(
    displays: Sequence[tuple[DisplayKind, str, str]],
    series: Sequence[tuple[str, str]] = (),
    world: Bounds | None = None,
) -> rrb.Blueprint:
    """The layout for the dispatched `(kind, entity, name)` displays and optional `(entity, name)` time-series plots, the
    3D view's eye on the `world` box when it is known (rerun frames everything drawn otherwise)."""
    scene = rrb.Spatial3DView(origin="/", name="scene", eye_controls=eye(world) if world is not None else None)
    side: list[rrb.View] = [side_view(kind, entity, name) for kind, entity, name in displays if kind in SIDE_KINDS]
    side.extend(time_series_view(entity, name) for entity, name in series)
    # A camera image needs room, a plot reads in a narrow column.
    cameras = any(kind == DisplayKind.IMAGE for kind, _, _ in displays)
    root = rrb.Horizontal(scene, rrb.Vertical(*side), column_shares=[3, 2] if cameras else [4, 1]) if side else scene
    return rrb.Blueprint(root, collapse_panels=True)
