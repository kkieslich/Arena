"""Unit tests for DrlAdapter lockstep global-plan handoff and staged phase resets."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from arena_robots.task_kinds import TaskKind
from arena_runtime.env.adapters.mobile.drl import DrlAdapter
from arena_runtime.env.request import GoToPhase
from arena_runtime.shared import Orientation, Pose, Position


def _make_stub_adapter(*, depends_global_plan: bool = True, global_planner: str = "cflow/directional") -> DrlAdapter:
    adapter = object.__new__(DrlAdapter)
    adapter._depends_global_plan = depends_global_plan
    adapter._global_planner = global_planner
    adapter._bringup_kwargs = {}
    adapter._run_loop_task = None
    adapter._current_phase = None
    adapter._parked = False
    adapter._controls_orientation = False
    adapter.bringup = MagicMock()
    adapter.bringup._launch_actions.return_value = []
    mock_client = MagicMock()
    mock_client.is_done.return_value = True
    mock_client.send_goal = AsyncMock()
    adapter._clients = {TaskKind.GOTO_POSE: mock_client}
    adapter._resolve_tolerances = MagicMock(return_value=(1.0, 0.0))  # type: ignore[method-assign]
    return adapter


def test_launch_description_disables_goal_to_plan_bridge_when_global_plan_active() -> None:
    adapter = _make_stub_adapter(depends_global_plan=True, global_planner="cflow/directional")
    ctx = SimpleNamespace(
        use_sim_time=True,
        frame="jackal_",
        arena_env_node="/env",
        env_namespace="/arena/env_0",
    )
    adapter.launch_description(ctx)  # type: ignore[arg-type]
    _, kwargs = adapter.bringup._launch_actions.call_args
    assert kwargs["use_goal_to_plan_bridge"] is False

    adapter_no_plan = _make_stub_adapter(depends_global_plan=False, global_planner="none")
    adapter_no_plan.launch_description(ctx)  # type: ignore[arg-type]
    _, kwargs_no_plan = adapter_no_plan.bringup._launch_actions.call_args
    assert kwargs_no_plan["use_goal_to_plan_bridge"] is True


def test_dispatch_phase_stages_reset_when_already_driving() -> None:
    adapter = _make_stub_adapter()
    edge = MagicMock()
    edge.is_driving = False
    edge.request_reset = AsyncMock()
    edge.stage_phase_reset = MagicMock()
    adapter._edge_node = edge

    robot = MagicMock()
    robot.node.sim_time.to_msg.return_value = MagicMock()

    phase1 = GoToPhase(pose=Pose(Position(1.0, 2.0, 0.0), Orientation.identity()))
    asyncio.run(adapter.dispatch_phase(phase1, robot))
    edge.request_reset.assert_awaited_once()
    edge.stage_phase_reset.assert_not_called()

    edge.is_driving = True
    phase2 = GoToPhase(pose=Pose(Position(5.0, 6.0, 0.0), Orientation.identity()))
    asyncio.run(adapter.dispatch_phase(phase2, robot))
    assert edge.request_reset.await_count == 1
    edge.stage_phase_reset.assert_called_once()


def test_dispatch_phase_evaluates_in_process_without_external_goto_client() -> None:
    adapter = _make_stub_adapter()
    adapter._in_reset = False
    edge = MagicMock()
    edge.is_driving = True
    edge.stage_phase_reset = MagicMock()
    edge.current_pose_2d = MagicMock(return_value=(38.1565, 16.5569, 0.25))
    adapter._edge_node = edge

    loop_task = MagicMock()
    loop_task.done.return_value = False
    adapter._run_loop_task = loop_task
    assert adapter.synchronizes_phase_judge is True

    robot = MagicMock()
    robot.name = "jackal"
    robot.node.sim_time.to_msg.return_value = MagicMock()
    phase = GoToPhase(pose=Pose(Position(32.50, 17.45, 0.0), Orientation.identity()))
    asyncio.run(adapter.dispatch_phase(phase, robot))

    adapter.client.send_goal.assert_not_called()
    robot._goal_pub.publish.assert_called_once()
    edge.stage_phase_reset.assert_called_once()
