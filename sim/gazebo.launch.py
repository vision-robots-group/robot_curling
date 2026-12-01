"""Gazebo curling field + rover (run via sim/gazebo.sh, in a sim_mode terminal).

  gzserver (+ gzclient)  generated/curling.world (make_sim.py runs first)
  robot_state_publisher  the rover URDF, joints from /ugv/joint_states (as on the rover)
  spawn                  curling_rover at x, y, heading
  static TF              3d_camera_link -> oak_rgb_camera_optical_frame (the OAK driver's frame)
  sim_bridge.py          pan-tilt servo, /ugv/joint_states, /sim/reset (teleport)
"""
import importlib.util
import math
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))


def _make_sim():
    spec = importlib.util.spec_from_file_location('make_sim', os.path.join(HERE, 'make_sim.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)
    world, urdf = _make_sim().generate(n_obstacles=int(arg('obstacles')))
    with open(urdf) as f:
        description = f.read()
    gazebo_ros = get_package_share_directory('gazebo_ros')
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(gazebo_ros, 'launch', 'gzserver.launch.py')),
                                 launch_arguments={'world': world, 'verbose': 'false'}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(gazebo_ros, 'launch', 'gzclient.launch.py')),
                                 condition=IfCondition(arg('gui'))),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description, 'use_sim_time': True}],
             remappings=[('/joint_states', '/ugv/joint_states')]),
        Node(package='tf2_ros', executable='static_transform_publisher', output='log',
             arguments=['--roll', str(-math.pi / 2), '--yaw', str(-math.pi / 2),
                        '--frame-id', '3d_camera_link', '--child-frame-id', 'oak_rgb_camera_optical_frame'],
             parameters=[{'use_sim_time': True}]),
        Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
             arguments=['-entity', 'curling_rover', '-file', urdf, '-x', arg('x'), '-y', arg('y'), '-z', '0.02',
                        '-Y', str(math.radians(float(arg('heading'))))]),
        ExecuteProcess(cmd=[sys.executable, os.path.join(HERE, 'sim_bridge.py'), '--ros-args', '-p', 'use_sim_time:=true'],
                       output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='false: no Gazebo window (faster)'),
        DeclareLaunchArgument('x', default_value='-3.8'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('heading', default_value='0.0', description='degrees, 0 = towards the target goal (+x)'),
        DeclareLaunchArgument('obstacles', default_value='6', description='number of obstacle rovers (parked)'),
        OpaqueFunction(function=setup),
    ])
