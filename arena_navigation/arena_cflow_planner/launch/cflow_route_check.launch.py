"""The planner-only cflow stack of one robot in its own namespace, as the runtime launches it, for `cflow_route_check`.

Takes the arguments of `global_planner/cflow.launch.py`."""

from launch import LaunchContext, LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def _stack(context: LaunchContext) -> list[GroupAction]:
    arguments = dict(context.launch_configurations)
    cflow = PathJoinSubstitution([FindPackageShare("arena_cflow_planner"), "launch", "global_planner", "cflow.launch.py"])
    return [GroupAction([PushRosNamespace(arguments["namespace"]), IncludeLaunchDescription(PythonLaunchDescriptionSource(cflow), launch_arguments=arguments.items())])]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([OpaqueFunction(function=_stack)])
