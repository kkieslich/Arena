"""The 3D view looks at the env's world, not at everything drawn: a robot parked a kilometre away must not set the scale."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rerun as rr

from rerun_utils.blueprint import blueprint
from rerun_utils.scene import SceneBounds, eye, moved, positions, span
from rerun_utils.stream import Stream


def test_positions_come_from_every_kind_of_world_geometry_and_not_from_the_frame() -> None:
    pts = positions(
        [
            rr.LineStrips3D([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], [[0.0, 5.0, 0.0], [0.0, 5.0, 2.0]]]),
            rr.Boxes3D(centers=[[3.0, 4.0, 0.5]], sizes=[[1.0, 1.0, 1.0]]),
            rr.Mesh3D(vertex_positions=[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]], triangle_indices=[[0, 1, 2]]),
            rr.CoordinateFrame("map"),
        ]
    )
    assert pts.shape == (8, 3)
    assert pts.min(axis=0).tolist() == [-1.0, -1.0, 0.0] and pts.max(axis=0).tolist() == [10.0, 5.0, 2.0]


def test_the_world_box_is_resolved_through_each_frame_into_the_root() -> None:
    world = SceneBounds()
    world.add("map", rr.LineStrips3D([[[0.0, 0.0, 0.0], [90.0, 90.0, 0.0]]]))
    world.add("/env_0/map", rr.Points3D([[0.0, 0.0, 0.0], [10.0, 10.0, 1.0]]))
    offsets = {"map": np.zeros(3), "env_0/map": np.array([5.0, 9.0, 0.0])}
    lo, hi = world.resolve(lambda frame: (np.eye(3), offsets[frame])) or (None, None)
    assert lo is not None and hi is not None
    assert lo.tolist() == [0.0, 0.0, 0.0] and hi.tolist() == [90.0, 90.0, 1.0]
    assert SceneBounds().resolve(lambda frame: None) is None


@pytest.mark.parametrize("size", [(100.0, 26.0), (160.0, 308.0), (20.0, 20.0)])  # wide, deeper than wide, square
def test_the_eye_looks_at_the_world_center_and_sees_all_of_it(size: tuple[float, float]) -> None:
    lo = np.array([5.0, 5.0, 0.0])
    bounds = (lo, lo + [*size, 0.0])
    controls = eye(bounds)
    look = np.array(controls.look_target.as_arrow_array().to_pylist()[0])
    position = np.array(controls.position.as_arrow_array().to_pylist()[0])
    assert look.tolist() == ((bounds[0] + bounds[1]) / 2.0).tolist()
    forward = (look - position) / np.linalg.norm(look - position)
    up = np.cross([1.0, 0.0, 0.0], forward)
    corners = np.array([[x, y, 0.0] for x in (bounds[0][0], bounds[1][0]) for y in (bounds[0][1], bounds[1][1])]) - position
    angles = np.degrees(np.arctan2(np.maximum(np.abs(corners[:, 0]), np.abs(corners @ up)), corners @ forward))
    # rerun's eye sees 27.5 degrees either side; the farthest-out corner nearly fills that
    assert angles.max() == pytest.approx(25.0, abs=0.1)


def test_the_view_moves_only_with_the_world() -> None:
    bounds = (np.array([5.0, 5.0, 0.0]), np.array([105.0, 31.0, 0.0]))
    assert span(bounds) == 100.0
    assert not moved(bounds, (bounds[0] + 1.0, bounds[1] + 1.0)) and moved(bounds, (bounds[0], bounds[1] + 50.0)) and moved(None, bounds)


def test_the_layout_frames_the_world_only_when_it_is_known() -> None:
    def scene_eye(bp: Any) -> object:
        return bp.root_container.contents[0].properties.get("EyeControls3D")

    assert scene_eye(blueprint([])) is None
    assert scene_eye(blueprint([], world=(np.zeros(3), np.ones(3) * 10.0))) is not None


def test_static_and_dynamic_transforms_chain_a_frame_into_the_root(tmp_path: Path) -> None:
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    from rerun_utils.renderers._registry import BridgeNode
    from rerun_utils.tf_mirror import TFMirror

    class _StubNode:
        def create_subscription(self, *args: object, **kwargs: object) -> None:
            return None

    def tf(parent: str, child: str, x: float, y: float, qz: float = 0.0, qw: float = 1.0) -> TransformStamped:
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = qz, qw
        return t

    rec = rr.RecordingStream("test_scene", recording_id="chain")
    rec.save(str(tmp_path / "chain.rrd"))
    stream = Stream(rec, max_rate_hz=0.0, sim_now=lambda: 0.0)
    mirror = TFMirror(cast("BridgeNode", cast("Any", _StubNode())), stream, env_id=0, root_settle_s=0.0)
    half = float(np.sqrt(0.5))
    mirror.on_tf_static(TFMessage(transforms=[tf("world", "map", 0.0, 0.0), tf("map", "env_0/map", 5.0, 9.0, qz=half, qw=half)]))
    rotation, translation = mirror.to_root("env_0/map")
    assert np.allclose(rotation @ [1.0, 0.0, 0.0] + translation, [5.0, 10.0, 0.0])
    assert np.allclose(mirror.to_root("world")[1], 0.0) and np.allclose(mirror.to_root("unknown")[0], np.eye(3))
