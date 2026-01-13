"""
Launch file for Companion Robot System
Starts vision node and robot control node
Uses system Python (all dependencies installed with --break-system-packages)
"""

from launch import LaunchDescription
from launch.actions import ExecuteProcess, LogInfo
import os
from pathlib import Path


def generate_launch_description():
    # Get paths - nodes are in src directory
    src_dir = Path.home() / 'turtlebot4_ws' / 'src' / 'companion_robot'
    companion_robot_dir = src_dir / 'companion_robot'
    
    # Use system Python (no venv)
    python_cmd = 'python3'
    
    # Environment variables
    python_path = str(src_dir)
    
    return LaunchDescription([
        # Log startup message
        LogInfo(msg=[
            '\n' + '='*60,
            '\nCOMPANION ROBOT SYSTEM LAUNCH',
            '\n' + '='*60,
            '\nStarting nodes:',
            '\n  1. Vision Node (Owner Recognition + Gesture Detection)',
            '\n  2. Robot Control Node (Movement Control)',
            '\n',
            '\nMake sure:',
            '\n Owner profile created',
            '\n Connected to TurtleBot4',
            '\n Laptop webcam working',
            '\n' + '='*60 + '\n'
        ]),
        
        # Vision Node (Laptop Webcam)
        ExecuteProcess(
            cmd=[
                python_cmd,
                str(companion_robot_dir / 'vision_node.py')
            ],
            output='screen',
            name='vision_node',
            env={
                'PYTHONPATH': python_path
            },
            shell=False
        ),
        
        # Robot Control Node
        ExecuteProcess(
            cmd=[
                python_cmd,
                str(companion_robot_dir / 'robot_control_node.py')
            ],
            output='screen',
            name='robot_control_node',
            env={
                'PYTHONPATH': python_path
            },
            shell=False
        ),
    ])