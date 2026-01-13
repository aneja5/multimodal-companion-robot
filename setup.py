from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'companion_robot'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sahil',
    maintainer_email='your_email@example.com',
    description='Autonomous Companion Robot for TurtleBot4',
    license='MIT',
    entry_points={
        'console_scripts': [
            'person_detection = companion_robot.person_detection_node:main',
            'owner_recognition = companion_robot.owner_recognition_node:main',
            'gesture_detection = companion_robot.gesture_detection_node:main',
            'vision = companion_robot.vision_node:main',
            'gesture_webcam = companion_robot.gesture_webcam_node:main',
            'robot_control = companion_robot.robot_control_node:main',
            'person_following = companion_robot.person_following_node:main',
        ],
    },
)