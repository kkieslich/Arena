"""DisplayKind.TF renderer: the whole TF tree. Without it TFMirror mirrors only the frames drawings are in."""

from __future__ import annotations

from arena_runtime_msgs.msg import AdapterDisplay, RobotDescriptor
from arena_viz import DisplayKind, StyleSpec

from rerun_utils.renderers._registry import RendererCtx, register


@register(DisplayKind.TF)
def render_tf(d: AdapterDisplay, robot: RobotDescriptor | None, ctx: RendererCtx) -> None:
    del robot
    if StyleSpec.from_json(d.style_json).enabled and ctx.tf is not None:
        ctx.tf.mirror_all()
