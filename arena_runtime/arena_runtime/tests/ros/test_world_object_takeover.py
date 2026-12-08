"""An episode object with a world object's authored name takes it over: the same model moves the world object, another model replaces it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

pytest.importorskip("rclpy")

from arena_runtime.shared import WORLD_ENTITY_PREFIX
from arena_simulation_setup.shared import Obstacle
from arena_simulation_setup.tree.assets.Object import ObjectIdentifier, ObjectView
from arena_simulation_setup.tree.World import Level
from arena_simulation_setup.utils.geometry import Pose, Position

if TYPE_CHECKING:
    from arena_runtime.env.environment_manager import EnvironmentManager

WORLD_NAME = f"{WORLD_ENTITY_PREFIX}crate"


def _run(level: Level, check: Callable[[EnvironmentManager, dict[str, float]], Awaitable[None]]) -> None:
    """Spawn a level on the dummy simulator and run `check` with the x of every obstacle the simulator holds, by name."""
    from arena_rclpy_mixins.spin import create_executor
    from arena_runtime.acoustics import AcousticsSimulatorRegistry
    from arena_runtime.env.constants import Constants
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.humans.noop import NoopHumanSimulator
    from arena_runtime.sim.dummy_simulator import DummySimulator
    from arena_runtime.testing.env_host import env_host

    alive: dict[str, float] = {}

    class Simulator(DummySimulator):
        async def obstacle_spawn(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
            assert not alive.keys() & {obstacle.name for obstacle in obstacles}
            alive.update({obstacle.name: obstacle.pose.position.x for obstacle in obstacles})
            return await super().obstacle_spawn(obstacles)

        async def obstacle_move(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
            alive.update({obstacle.name: obstacle.pose.position.x for obstacle in obstacles if obstacle.name in alive})
            return await super().obstacle_move(obstacles)

        async def obstacle_delete(self, obstacles: Sequence[Obstacle]) -> Sequence[bool]:
            for obstacle in obstacles:
                alive.pop(obstacle.name, None)
            return await super().obstacle_delete(obstacles)

    async def main() -> None:
        executor = create_executor()
        node = env_host()
        executor.add_node(node)
        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        try:
            realizer = Realizer(Realizer._Configuration(x=0.0, y=0.0, prefix="env_0"), level_origins={"0": (0.0, 0.0)})
            sim = Simulator(node=node, namespace=node._namespace, realizer=realizer)
            acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=node, namespace=node._namespace)
            human = NoopHumanSimulator(node=node, namespace=node._namespace, simulator=sim, realizer=realizer, acoustics=acoustics)
            env = EnvironmentManager(node=node, simulator=sim, human_simulator=human, realizer=realizer)
            await env.spawn_world_obstacles(level)
            await check(env, alive)
        finally:
            node._heartbeat_stop.set()
            executor.shutdown()
            await spin
            node.destroy_node()

    asyncio.run(main())


def _box(tmp_path: Path, model: str, name: str, x: float) -> Obstacle:
    bundle = tmp_path / model
    bundle.mkdir(exist_ok=True)
    (bundle / "annotation.yaml").write_text(yaml.safe_dump({"bounding_box": [[-0.2, 0.2], [-0.2, 0.2], [0.0, 0.4]]}))
    return Obstacle(name=name, model=ObjectIdentifier.inline(ObjectView(bundle), name=model), pose=Pose(position=Position(x, 2.0, 0.0)))


def test_same_model_moves_the_world_object_and_puts_it_back(tmp_path: Path) -> None:
    scenario = _box(tmp_path, "crate", "crate", 3.0)

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        assert alive == {WORLD_NAME: 1.0}
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {WORLD_NAME: 3.0}
        assert env.node._resolve_semantic_entity("crate") == str(env._realizer.prefix(WORLD_NAME))
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {WORLD_NAME: 3.0}
        await env.respawn(lambda: env.spawn_obstacles([]))
        assert alive == {WORLD_NAME: 1.0}

    _run(Level(objects=[_box(tmp_path, "crate", WORLD_NAME, 1.0)]), check)


def test_other_model_replaces_the_world_object_while_it_holds_the_name(tmp_path: Path) -> None:
    scenario = _box(tmp_path, "barrel", "crate", 3.0)

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {"crate": 3.0}
        assert env.node._resolve_semantic_entity("crate") == str(env._realizer.prefix("crate"))
        await env.respawn(lambda: env.spawn_obstacles([scenario]))
        assert alive == {"crate": 3.0}
        await env.respawn(lambda: env.spawn_obstacles([]))
        assert alive == {WORLD_NAME: 1.0}
        assert env.node._resolve_semantic_entity("crate") == str(env._realizer.prefix(WORLD_NAME))

    _run(Level(objects=[_box(tmp_path, "crate", WORLD_NAME, 1.0)]), check)


def test_world_purge_forgets_the_taken_names(tmp_path: Path) -> None:
    from arena_runtime.humans.utils import ObstacleLayer

    world = _box(tmp_path, "crate", WORLD_NAME, 1.0)

    async def check(env: EnvironmentManager, alive: dict[str, float]) -> None:
        await env.respawn(lambda: env.spawn_obstacles([_box(tmp_path, "barrel", "crate", 3.0)]))
        await env.reset(purge=ObstacleLayer.WORLD)
        assert alive == {}
        await env.spawn_world_obstacles(Level(objects=[world]))
        assert alive == {WORLD_NAME: 1.0}

    _run(Level(objects=[world]), check)


def test_relocated_world_object_leaves_no_ghost_across_all_four_sim_layers(tmp_path: Path) -> None:
    """Blind Spot #1 (0d90ce6e): When world.yaml defines `bench_1` at (10.0, 5.0) and scenario.yaml
    relocates `bench_1` (same name & model) to (14.0, 8.0), ALL FOUR simulation layers:
      1. ArenaHumanSimulator (AddObstacles / RemoveObstacles / AddWorldObjects / RemoveWorldObjects),
      2. Nav2 static `/map` (WorldManagerROS served PNG + WorldManager.map.occupancy),
      3. flatsim 2D lidar/physics outlines (AddOutlines / DeleteEntities keyed by sim_path), and
      4. CollisionGrid / CollisionTracker static obstacle stamps
    must hold `bench_1` ONLY at (14.0, 8.0) and free space at (10.0, 5.0)."""
    import io

    import numpy as np
    import PIL.Image
    import shapely
    from arena_humansim_msgs.srv import AddObstacles, AddWorldObjects, RemoveObstacles, RemoveWorldObjects
    from arena_rclpy_mixins.spin import create_executor
    from arena_rclpy_mixins.Time import Time
    from arena_runtime.acoustics import AcousticsSimulatorRegistry
    from arena_runtime.env.collision_grid import Cell
    from arena_runtime.env.constants import Constants
    from arena_runtime.env.environment_manager import EnvironmentManager
    from arena_runtime.env.realizer import Realizer
    from arena_runtime.env.world_manager.utils import WorldMap
    from arena_runtime.env.world_manager.world_manager_ros import WorldManagerROS
    from arena_runtime.humans.arena_humansim.arena_humansim import ArenaHumanSimulator
    from arena_runtime.sim.flatsim_simulator.flatsim_simulator import SERVER, SERVICE_QOS, FlatsimSimulator
    from arena_runtime.testing.env_host import env_host
    from arena_simulation_setup.tree import DynamicPaths
    from arena_simulation_setup.tree.World import World, Zone
    from flatsim_msgs.msg import Discs, EntityPoses
    from flatsim_msgs.srv import (
        AddFloors,
        AddOutlines,
        DeleteEntities,
        DeletePrefix,
        DeleteRobot,
        Republish,
        SetRobotPose,
        SpawnBoxes,
        SpawnRobot,
    )
    from rcl_interfaces.srv import SetParametersAtomically

    bundle = tmp_path / "assets" / "Common" / "Object" / "bench"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "annotation.yaml").write_text(
        yaml.safe_dump({"bounding_box": [[-0.4, 0.4], [-0.3, 0.3], [0.0, 0.8]]}),
        encoding="utf-8",
    )
    (tmp_path / "assets" / "Common" / "Material" / "plaster").mkdir(parents=True, exist_ok=True)

    def make_bench(name: str, x: float, y: float) -> Obstacle:
        return Obstacle(
            name=name,
            model=ObjectIdentifier("bench"),
            pose=Pose(position=Position(x, y, 0.0)),
        )

    ref_x, ref_y = 5.225, 5.300
    old_xy = (10.0, 5.0)
    new_xy = (14.0, 8.0)

    prev_world_path = DynamicPaths.WORLD.path
    DynamicPaths.WORLD.path = tmp_path
    room = Zone(
        name="hall",
        polygon=[Position(0.0, 0.0), Position(20.0, 0.0), Position(20.0, 12.0), Position(0.0, 12.0)],
    )
    level = Level(id="0", zones=[room], objects=[make_bench("bench_1", *old_xy)])
    world = World(levels={"0": level})
    compacted = world.compact_world(origins={"0": (0.0, 0.0)})

    async def main() -> None:
        executor = create_executor()
        node = env_host()
        executor.add_node(node)

        # In-process stand-ins for flatsim and arena_humansim ROS services
        flatsim_outlines: dict[str, list[tuple[float, float]]] = {}
        humansim_obstacles: dict[str, tuple[float, float]] = {}
        humansim_world_objs: dict[str, tuple[float, float]] = {}
        served_maps: list[tuple[np.ndarray, dict]] = []

        def on_add_outlines(req: AddOutlines.Request, res: AddOutlines.Response) -> AddOutlines.Response:
            for outline in req.outlines:
                ring = outline.rings[0]
                flatsim_outlines[outline.name] = list(zip(ring.x, ring.y, strict=True))
            res.success = True
            return res

        def on_del_entities(req: DeleteEntities.Request, res: DeleteEntities.Response) -> DeleteEntities.Response:
            res.removed = [flatsim_outlines.pop(n, None) is not None for n in req.names]
            return res

        def on_ok_floors(req: AddFloors.Request, res: AddFloors.Response) -> AddFloors.Response:
            res.success = True
            return res

        def on_ok_boxes(req: SpawnBoxes.Request, res: SpawnBoxes.Response) -> SpawnBoxes.Response:
            res.success = True
            return res

        def on_ok_prefix(req: DeletePrefix.Request, res: DeletePrefix.Response) -> DeletePrefix.Response:
            for k in [k for k in flatsim_outlines if k.startswith(req.prefix)]:
                flatsim_outlines.pop(k, None)
                res.removed += 1
            return res

        def on_ok_repub(req: Republish.Request, res: Republish.Response) -> Republish.Response:
            res.success = True
            return res

        node.create_service(AddOutlines, f"{SERVER}/add_outlines", on_add_outlines, qos_profile=SERVICE_QOS)
        node.create_service(DeleteEntities, f"{SERVER}/delete_entities", on_del_entities, qos_profile=SERVICE_QOS)
        node.create_service(AddFloors, f"{SERVER}/add_floors", on_ok_floors, qos_profile=SERVICE_QOS)
        node.create_service(SpawnBoxes, f"{SERVER}/spawn_boxes", on_ok_boxes, qos_profile=SERVICE_QOS)
        node.create_service(DeletePrefix, f"{SERVER}/delete_prefix", on_ok_prefix, qos_profile=SERVICE_QOS)
        node.create_service(Republish, f"{SERVER}/republish", on_ok_repub, qos_profile=SERVICE_QOS)
        node.create_service(SpawnRobot, f"{SERVER}/spawn_robot", lambda req, res: res, qos_profile=SERVICE_QOS)
        node.create_service(SetRobotPose, f"{SERVER}/set_robot_pose", lambda req, res: res, qos_profile=SERVICE_QOS)
        node.create_service(DeleteRobot, f"{SERVER}/delete_robot", lambda req, res: res, qos_profile=SERVICE_QOS)
        disc_sub = node.create_subscription(Discs, f"{SERVER}/discs", lambda _m: None, 10)
        pose_sub = node.create_subscription(EntityPoses, f"{SERVER}/poses", lambda _m: None, 10)
        del disc_sub, pose_sub

        def on_hs_add_obs(req: AddObstacles.Request, res: AddObstacles.Response) -> AddObstacles.Response:
            for obs in req.obstacles:
                if obs.name not in humansim_obstacles:  # exact humansim AgentManager semantics!
                    humansim_obstacles[obs.name] = (float(obs.pose.x), float(obs.pose.y))
            res.success = True
            return res

        def on_hs_rem_obs(req: RemoveObstacles.Request, res: RemoveObstacles.Response) -> RemoveObstacles.Response:
            if not req.names:
                humansim_obstacles.clear()
            else:
                for n in req.names:
                    humansim_obstacles.pop(n, None)
            res.success = True
            return res

        def on_hs_add_wo(req: AddWorldObjects.Request, res: AddWorldObjects.Response) -> AddWorldObjects.Response:
            for wo in req.objects:
                humansim_world_objs[wo.object_id] = (float(wo.pose.x), float(wo.pose.y))
            res.success = True
            return res

        def on_hs_rem_wo(req: RemoveWorldObjects.Request, res: RemoveWorldObjects.Response) -> RemoveWorldObjects.Response:
            for oid in req.object_ids:
                humansim_world_objs.pop(oid, None)
            res.success = True
            return res

        def on_hs_params(req: SetParametersAtomically.Request, res: SetParametersAtomically.Response) -> SetParametersAtomically.Response:
            res.result.successful = True
            return res

        from arena_humansim_msgs.srv import RemoveAgents

        def on_hs_rem_agents(req: RemoveAgents.Request, res: RemoveAgents.Response) -> RemoveAgents.Response:
            res.success = True
            return res

        node.create_service(AddObstacles, str(node.service_namespace("add_obstacles")), on_hs_add_obs)
        node.create_service(RemoveObstacles, str(node.service_namespace("remove_obstacles")), on_hs_rem_obs)
        node.create_service(AddWorldObjects, str(node.service_namespace("add_world_objects")), on_hs_add_wo)
        node.create_service(RemoveWorldObjects, str(node.service_namespace("remove_world_objects")), on_hs_rem_wo)
        node.create_service(RemoveAgents, str(node.service_namespace("remove_agents")), on_hs_rem_agents)
        node.create_service(SetParametersAtomically, str(node.service_namespace("arena_humansim/set_parameters_atomically")), on_hs_params)

        spin = asyncio.get_running_loop().run_in_executor(None, executor.spin)
        try:
            realizer = Realizer(Realizer._Configuration(x=ref_x, y=ref_y, prefix="env_0"), level_origins={"0": (0.0, 0.0)})
            node._realizer = realizer
            sim = await FlatsimSimulator.create(node=node, namespace=node._namespace, realizer=realizer, env_id=0)
            acoustics = await AcousticsSimulatorRegistry.get(Constants.AcousticsSimulator.NONE, node=node, namespace=node._namespace)
            human = ArenaHumanSimulator(node=node, namespace=node._namespace, simulator=sim, realizer=realizer, acoustics=acoustics)
            for cli in (
                human._add_obstacles_client,
                human._remove_obstacles_client,
                human._add_world_objects_client,
                human._remove_world_objects_client,
                human._remove_client,
                human._set_params_client,
            ):
                assert await cli.ensure(timeout_sec=5.0)

            env = EnvironmentManager(node=node, simulator=sim, human_simulator=human, realizer=realizer)
            wm = WorldManagerROS(node=node, environment_manager=env)
            wm._world_name = "test_reloc_world"
            wm._map_server_present = True

            async def fake_load_png(png_bytes: bytes, map_yaml_text: str) -> None:
                arr = np.asarray(PIL.Image.open(io.BytesIO(png_bytes)).convert("L"))
                served_maps.append((arr, yaml.safe_load(map_yaml_text)))

            wm._load_png_to_server = fake_load_png  # type: ignore[method-assign]

            world_map = WorldMap.from_world_description(compacted, resolution=0.05, time=Time(), _level_origins={"0": (0.0, 0.0)})
            footprints = [await o.footprint() for o in world.all_static_entities]
            wm.update_world(world_map=world_map, world_description=world, static_footprints=footprints)

            await env.spawn_world_obstacles(wm.world, world_map=world_map)
            await wm._push_world_to_map_server(compacted, level_origins={"0": (0.0, 0.0)})

            def probe_box(local_x: float, local_y: float) -> shapely.Polygon:
                wx, wy = local_x + ref_x, local_y + ref_y
                return shapely.box(wx - 0.1, wy - 0.1, wx + 0.1, wy + 0.1)

            def map_pixel(arr: np.ndarray, meta: dict, local_x: float, local_y: float) -> int:
                res = float(meta["resolution"])
                ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
                col = int((local_x - ox) / res)
                row = int(arr.shape[0] - (local_y - oy) / res)
                return int(arr[row, col])

            # Relocate bench_1 from (10.0, 5.0) to (14.0, 8.0) via scenario respawn!
            await env.respawn(lambda: env.spawn_obstacles([make_bench("bench_1", *new_xy)]))

            # Layer 1: ArenaHumanSimulator (engine coords are unshifted local world coords via _to_engine)
            assert len(humansim_obstacles) == 1
            only_hs_key, only_hs_xy = next(iter(humansim_obstacles.items()))
            assert f"{WORLD_ENTITY_PREFIX}bench_1" in only_hs_key
            assert only_hs_xy == pytest.approx(new_xy, abs=1e-4)
            assert humansim_world_objs[only_hs_key] == pytest.approx(new_xy, abs=1e-4)

            # Layer 2: Nav2 static /map PNG + WorldManager.map.occupancy
            latest_png, latest_meta = served_maps[-1]
            assert map_pixel(latest_png, latest_meta, *new_xy) == 0, "Relocated pose (14.0, 8.0) must be occupied (0) on /map"
            assert map_pixel(latest_png, latest_meta, *old_xy) == 255, "Old pose (10.0, 5.0) must be free (255) on /map"
            old_r, old_c = wm.map.tf_pos2grid(Position(*old_xy))
            new_r, new_c = wm.map.tf_pos2grid(Position(*new_xy))
            assert int(wm.map.occupancy.grid[int(new_r), int(new_c)]) == 0
            assert int(wm.map.occupancy.grid[int(old_r), int(old_c)]) == 255

            # Layer 3: flatsim 2D lidar/physics outlines (env-realized coords)
            bench_outlines = {k: v for k, v in flatsim_outlines.items() if "bench_1" in k}
            assert len(bench_outlines) == 1, f"Expected single flatsim outline for bench_1, got {list(bench_outlines)}"
            flat_poly = shapely.Polygon(next(iter(bench_outlines.values())))
            assert flat_poly.contains(shapely.Point(new_xy[0] + ref_x, new_xy[1] + ref_y))
            assert not flat_poly.intersects(probe_box(*old_xy))

            # Layer 4: CollisionGrid / CollisionTracker
            assert env.collision_grid is not None
            assert env.collision_grid.hit(probe_box(*new_xy)) == (Cell.STATIC, f"{WORLD_ENTITY_PREFIX}bench_1")
            assert env.collision_grid.hit(probe_box(*old_xy)) is None

            # Bonus: releasing the takeover in the next episode restores (10.0, 5.0) and frees (14.0, 8.0) across all 4 layers!
            await env.respawn(lambda: env.spawn_obstacles([]))
            assert next(iter(humansim_obstacles.values())) == pytest.approx(old_xy, abs=1e-4)
            restored_png, restored_meta = served_maps[-1]
            assert map_pixel(restored_png, restored_meta, *old_xy) == 0
            assert map_pixel(restored_png, restored_meta, *new_xy) == 255
            restored_poly = shapely.Polygon(next(v for k, v in flatsim_outlines.items() if "bench_1" in k))
            assert restored_poly.contains(shapely.Point(old_xy[0] + ref_x, old_xy[1] + ref_y))
            assert not restored_poly.intersects(probe_box(*new_xy))
            assert env.collision_grid.hit(probe_box(*old_xy)) == (Cell.STATIC, f"{WORLD_ENTITY_PREFIX}bench_1")
            assert env.collision_grid.hit(probe_box(*new_xy)) is None
        finally:
            await sim.shutdown()
            node._heartbeat_stop.set()
            executor.shutdown()
            await spin
            node.destroy_node()

    try:
        asyncio.run(main())
    finally:
        DynamicPaths.WORLD.path = prev_world_path
