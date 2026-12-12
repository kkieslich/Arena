"""The scenario mode for an env whose crowd runs alone (`arena_runtime.env.crowd_host`), reached through the task layer's
`crowd_scenario`."""

from __future__ import annotations

import typing
from collections.abc import Sequence

from arena_runtime.env.task_api import authored_statics

from task_generator.modes import Modes
from task_generator.tasks.obstacles.scenario.impl import TM_Scenario
from task_generator.tasks.registry import OBSTACLES_MODES
from task_generator.tasks.robots.fleet.impl import CROWD_OFF_KEY

if typing.TYPE_CHECKING:
    from arena_rclpy_mixins import ArenaMixinNode
    from arena_runtime.env.task_layer import TaskContext
    from arena_runtime.shared import DynamicObstacle, Obstacle


class CrowdScenarioMode:
    """`TM_Scenario` on the host's managers, with the parked spots closed as the fleet mode closes them."""

    def __init__(self, *, node: ArenaMixinNode, ctx: TaskContext) -> None:
        self._node = node
        self._ctx = ctx
        self._mode = TM_Scenario(node=node, namespace=OBSTACLES_MODES.meta(Modes.TM_Obstacles.SCENARIO).namespace, ctx=ctx)

    async def reset(self, *, scenario: str, seed: int, parked: Sequence[str]) -> tuple[Sequence[Obstacle], Sequence[DynamicObstacle]]:
        self._node.rosparam[str].set("task.scenario.file", scenario)
        world_manager = self._ctx.world_manager
        world = authored_statics(world_manager.world_compacted())
        polygons = {spot: world.lookup_zone_polygon(spot) for spot in parked}
        if missing := sorted(spot for spot, polygon in polygons.items() if polygon is None):
            raise ValueError(f"{missing} are no spots of world {world_manager.loaded_world!r}")
        await self._ctx.environment_manager.keep_crowd_off(CROWD_OFF_KEY, [polygon for polygon in polygons.values() if polygon is not None])
        return await self._mode.reset(seed=seed)
