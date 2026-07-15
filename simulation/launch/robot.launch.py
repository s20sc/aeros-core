"""Launch AEROS robot simulation in Gazebo (Gazebo Harmonic / ROS2 Jazzy).

Usage
----
    ros2 launch simulation robot.launch.py
        namespace:="robot1"   # optional, for multi-robot setups
        world:="empty"         # optional, pick world from simulation/worlds/

Full startup sequence
---------------------
  1. Gazebo server (physics engine, no GUI) with selected world.
  2. Spawn URDF entity into Gazebo.
  3. ROS 2 node that manages the lifecycle (not started here; use
     the Python API or a separate launch file for that).
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def get_package_path() -> Path:
    """Return the simulation package share directory."""
    pkg = get_package_share_directory("simulation")
    return Path(pkg)


def generate_launch_description() -> LaunchDescription:
    # ------------------------------------------------------------------ #
    # Arguments
    # ------------------------------------------------------------------ #
    ns_arg = DeclareLaunchArgument(
        "namespace",
        default_value="",
        description="ROS namespace for this robot (empty = root topics)",
    )
    world_arg = DeclareLaunchArgument(
        "world",
        default_value="empty",
        description="World name (without .world extension) from simulation/worlds/",
    )
    gui_arg = DeclareLaunchArgument(
        "gui",
        default_value="true",
        description="Launch Gazebo client (GUI)",
    )

    namespace = LaunchConfiguration("namespace")
    world_name = LaunchConfiguration("world")
    gui = LaunchConfiguration("gui")

    # Paths
    sim_share = get_package_path()
    worlds_dir = sim_share / "worlds"
    urdf_dir = sim_share / "urdf"
    xacro_file = urdf_dir / "robot.xacro"
    world_file = worlds_dir / f"{world_name}.world"

    # ------------------------------------------------------------------ #
    # Environment setup (Gazebo needs GAZEBO_MODEL_PATH + GAZEBO_RESOURCE_PATH)
    # ------------------------------------------------------------------ #
    gazebo_model_path = str(urdf_dir)
    gazebo_resource_path = str(sim_share)

    envs = {
        "GAZEBO_MODEL_PATH": gazebo_model_path,
        "GAZEBO_RESOURCE_PATH": gazebo_resource_path,
        "ROS_DISTRO": os.environ.get("ROS_DISTRO", "jazzy"),
    }

    # ------------------------------------------------------------------ #
    # 1. Gazebo server (headless physics)
    # ------------------------------------------------------------------ #
    gzserver = ExecuteProcess(
        cmd=[
            "gz",
            "server",
            "-s",
            "libgz_sim_physics-system.so",
            "-s",
            "libgz_sim_sensors-system.so",
            "--worlds",
            str(world_file),
        ],
        output="screen",
        additional_env=envs,
    )

    # ------------------------------------------------------------------ #
    # 2. Gazebo client (GUI) — optional
    # ------------------------------------------------------------------ #
    gzclient = ExecuteProcess(
        cmd=["gz", "client"],
        output="screen",
        additional_env=envs,
        condition=LaunchConfiguration("gui"),
    )

    # ------------------------------------------------------------------ #
    # 3. Generate URDF from xacro
    # ------------------------------------------------------------------ #
    urdf_generated = sim_share / "urdf" / "robot_generated.urdf"

    xacro_cmd = ExecuteProcess(
        cmd=[
            "xacro",
            str(xacro_file),
            f"name:=aeros_robot namespace:={namespace}",
            "-o",
            str(urdf_generated),
        ],
        output="screen",
    )

    # ------------------------------------------------------------------ #
    # 4. Spawn robot into Gazebo (after URDF is ready)
    # ------------------------------------------------------------------ #
    spawn_robot = TimerAction(
        period=1.5,
        actions=[
            ExecuteProcess(
                cmd=[
                    "gz",
                    "service",
                    "-s",
                    "/world/empty/create",
                    "--reqtype",
                    "gz.msgs.EntityFactory",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    "3000",
                    "--req",
                    f'{{"sdf_file": "{str(urdf_generated)}", '
                    f'"name": "aeros_robot", '
                    f'"pose": {{"position": {{"x": 0, "y": 0, "z": 0.05}}}}, '
                    f'"allow_renaming": true}}',
                ],
                output="screen",
            )
        ],
    )

    # ------------------------------------------------------------------ #
    # 5. ROS 2 lifecycle bridge (optional — not started here so callers
    #    can manage lifecycle via the Python API directly)
    # ------------------------------------------------------------------ #

    return LaunchDescription(
        [
            ns_arg,
            world_arg,
            gui_arg,
            # Start server first, then client
            gzserver,
            TimerAction(period=0.5, actions=[gzclient]),
            # Build URDF
            TimerAction(period=1.0, actions=[xacro_cmd]),
            # Spawn
            spawn_robot,
        ]
    )
