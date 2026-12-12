"""cflow family handler for `mobile.global_planner:=cflow/<kind>`.

Bootstraps a planner_server-only Nav2 stack configured with DirectionalFlowPlanner
(kind='directional' or 'cflow' for anisotropic Eq. 3, kind='isotropic' for isotropic ablation)
plus the goal-pose -> compute_path_to_pose bridge used by DRL / CrowdNav adapters.
"""

from arena_bringup.future import PythonExpression
from arena_rclpy_mixins.launch_argument import LaunchArgument
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    ld_items = []
    LaunchArgument.auto_append(ld_items)

    robot = LaunchArgument("robot", description="Robot model name.")
    arena_env_node = LaunchArgument(
        "arena_env_node",
        default_value="",
        description="Name of the env node whose map and services the robot uses.",
    )
    env_namespace = LaunchArgument(
        "env_namespace",
        default_value="",
        description="ROS namespace of the env the robot belongs to.",
    )
    namespace = LaunchArgument("namespace", description="ROS namespace of the robot.")
    frame = LaunchArgument("frame", description="Frame prefix of the robot.")
    base_frame = LaunchArgument(
        "base_frame", description="Base link frame of the robot."
    )
    use_sim_time = LaunchArgument(
        "use_sim_time", description="Whether nodes follow the simulator clock."
    )
    mobile_caps = LaunchArgument(
        "mobile_caps",
        description="Path of the effective mobile cap file the nav2 parameters derive from.",
    )
    sensors_json = LaunchArgument(
        "sensors_json",
        description="JSON list of the robot sensor specs used to derive the costmap observation sources.",
    )
    kind = LaunchArgument(
        "kind",
        default_value="directional",
        description="DirectionalFlowPlanner variant ('directional' or 'isotropic').",
    )
    use_goal_to_plan_bridge = LaunchArgument(
        "use_goal_to_plan_bridge",
        default_value="true",
        description="Whether to launch goal_to_plan_bridge alongside planner_server.",
    )

    flow_map = LaunchArgument(
        "flow_map",
        default_value="",
        description="Crowd-flow map file the planner loads (empty = flow_grid topic only).",
    )
    flow_key = LaunchArgument(
        "flow_key",
        default_value="",
        description="Map inside the flow_map file, e.g. p_old or p_hat (empty = p_hat).",
    )

    planner_name = PythonExpression(
        ['"cflow_isotropic" if "', kind.substitution, '" == "isotropic" else "cflow"']
    )

    nav2_launch = PathJoinSubstitution(
        [
            FindPackageShare("arena_robots"),
            "launch",
            "adapters",
            "mobile",
            "nav2.launch.py",
        ]
    )

    nav2_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(nav2_launch),
        launch_arguments={
            "robot": robot.substitution,
            "namespace": namespace.substitution,
            "use_sim_time": use_sim_time.substitution,
            "frame": frame.substitution,
            "base_frame": base_frame.substitution,
            "global_planner": planner_name,
            "local_planner": "dwb",
            "inter_planner": "empty",
            "train_mode": "true",
            "planner_only": "true",
            "arena_env_node": arena_env_node.substitution,
            "env_namespace": LaunchConfiguration("env_namespace", default=""),
            "mobile_caps": mobile_caps.substitution,
            "flow_map": flow_map.substitution,
            "flow_key": flow_key.substitution,
            "sensors_json": sensors_json.substitution,
        }.items(),
    )

    bridge_node = Node(
        package="arena_robots",
        executable="goal_to_plan_bridge",
        name="goal_to_plan_bridge",
        namespace=namespace.substitution,
        output="screen",
        parameters=[{"use_sim_time": use_sim_time.substitution}],
        condition=IfCondition(use_goal_to_plan_bridge.substitution),
    )

    return LaunchDescription([*ld_items, nav2_include, bridge_node])
