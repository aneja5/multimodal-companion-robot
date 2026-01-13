#!/usr/bin/env python3
"""
Quick TB4 Camera Viewer
"""

import sys
import os

try:
    import rclpy
except ImportError:
    import site
    site.addsitedir('/opt/ros/jazzy/lib/python3.12/site-packages')
    import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class TB4CameraViewer(Node):
    def __init__(self):
        super().__init__('tb4_camera_viewer')
        
        self.bridge = CvBridge()
        
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        self.subscription = self.create_subscription(
            Image,
            '/oakd/rgb/preview/image_raw',
            self.image_callback,
            qos
        )
        
        print("Viewing TB4 Camera - Press Q to quit")
    
    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Resize for better viewing (3x larger)
            h, w = cv_image.shape[:2]
            cv_image = cv2.resize(cv_image, (w*3, h*3))
            
            cv2.imshow('TurtleBot4 Camera View', cv_image)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                rclpy.shutdown()
        except Exception as e:
            self.get_logger().error(f'Error: {e}')


def main():
    rclpy.init()
    node = TB4CameraViewer()
    rclpy.spin(node)
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
