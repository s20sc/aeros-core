"""Launch Gazebo with the kitchen_simple world.

Startup sequence
----------------
1. Export GAZEBO_MODEL_PATH so Gazebo finds models in simulation/models/.
2. Start Gazebo server (physics, headless) with kitchen_simple.world.
3. Optionally start Gazebo client (GUI).
4. Optionally spawn the AEROS robot (disabled by default so the scene can
   be inspected standalone first).

Usage
-----
    ros2 launch simulation kitchen_sim.launch.py
    ros2 launch simulation kitchen_sim.launch.py gui:=false
    ros2 launch simulation kitchen_sim.launch.py spawn_robot:=true
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _sim_share() -> Path:
    """Return the simulation package share directory as a Path object."""
    return Path(get_package_share_directory("simulation"))


def generate_launch_description() -> LaunchDescription:
    sim_share = _sim_share()
    world_file = sim_share / "worlds" / "kitchen_simple.world"
    models_dir = sim_share / "models"
    urdf_dir = sim_share / "urdf"

    # ------------------------------------------------------------------ #
    # Launch arguments
    # ------------------------------------------------------------------ #
    gui_arg = DeclareLaunchArgument(
        "gui",
        default_value="true",
        description="Launch Gazebo client GUI (set false for headless).",
    )
    spawn_robot_arg = DeclareLaunchArgument(
        "spawn_robot",
        default_value="false",
        description="Spawn AEROS robot into the kitchen world.",
    )
    robot_x_arg = DeclareLaunchArgument(
        "robot_x",
        default_value="-0.8",
        description="Robot spawn X position (m). Default: behind the table.",
    )
    robot_y_arg = DeclareLaunchArgument(
        "robot_y",
        default_value="0.0",
        description="Robot spawn Y position (m).",
    )

    gui = LaunchConfiguration("gui")
    spawn_robot = LaunchConfiguration("spawn_robot")
    robot_x = LaunchConfiguration("robot_x")
    robot_y = LaunchConfiguration("robot_y")

    # ------------------------------------------------------------------ #
    # Environment: make Gazebo aware of our local models directory
    # GAZEBO_MODEL_PATH is colon-separated; prepend our path.
    # ------------------------------------------------------------------ #
    existing_model_path = os.environ.get("GAZEBO_MODEL_PATH", "")
    new_model_path = (
        f"{models_dir}:{existing_model_path}" if existing_model_path else str(models_dir)
    )

    set_model_path = SetEnvironmentVariable(
        name="GAZEBO_MODEL_PATH",
        value=new_model_path,
    )

    # ------------------------------------------------------------------ #
    # 1. Gazebo server (always started)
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
        additional_env={
            "GAZEBO_MODEL_PATH": new_model_path,
            "GAZEBO_RESOURCE_PATH": str(sim_share),
        },
    )

    # ------------------------------------------------------------------ #
    # 2. Gazebo client / GUI (conditional)
    # ------------------------------------------------------------------ #
    gzclient = ExecuteProcess(
        cmd=["gz", "gui"],
        output="screen",
        condition=IfCondition(gui),
        additional_env={
            "GAZEBO_MODEL_PATH": new_model_path,
        },
    )

    # ------------------------------------------------------------------ #
    # 3. Robot state publisher (publishes /robot_description from xacro)
    #    Only started when spawn_robot=true.
    # ------------------------------------------------------------------ #
    xacro_file = str(urdf_dir / "robot.xacro")

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[
            {
                "robot_description": (
                    # xacro is processed at launch time via a command substitution
                    # In a real deployment replace this with a Command() substitution.
                    f"<!-- Placeholder: run 'xacro {xacro_file}' to generate. -->"
                )
            }
        ],
        condition=IfCondition(spawn_robot),
    )

    # ------------------------------------------------------------------ #
    # 4. Spawn robot entity into Gazebo (1.5 s delay so server is ready)
    #    Uses gz service call with EntityFactory message.
    # ------------------------------------------------------------------ #
    spawn_robot_action = TimerAction(
        period=1.5,
        actions=[
            ExecuteProcess(
                cmd=[
                    "gz",
                    "service",
                    "-s",
                    "/world/kitchen_simple/create",
                    "--reqtype",
                    "gz.msgs.EntityFactory",
                    "--reptype",
                    "gz.msgs.Boolean",
                    "--timeout",
                    "5000",
                    "--req",
                    (
                        '{"sdf_filename": "'
                        + str(urdf_dir / "robot.xacro")
                        + '", '
                        '"name": "aeros_robot", '
                        '"pose": {"position": {"x": '
                        + str(robot_x)
                        + ', "y": '
                        + str(robot_y)
                        + ', "z": 0.05}}, '
                        '"allow_renaming": true}'
                    ),
                ],
                output="screen",
                condition=IfCondition(spawn_robot),
            )
        ],
    )

    # ------------------------------------------------------------------ #
    # Assembly
    # ------------------------------------------------------------------ #
    return LaunchDescription(
        [
            # Arguments must be declared before use
            gui_arg,
            spawn_robot_arg,
            robot_x_arg,
            robot_y_arg,
            # Environment
            set_model_path,
            # Gazebo server (immediately)
            gzserver,
            # Gazebo GUI (0.5 s after server, waits for server socket)
            TimerAction(period=0.5, actions=[gzclient]),
            # Optional robot
            robot_state_publisher,
            spawn_robot_action,
        ]
    )
