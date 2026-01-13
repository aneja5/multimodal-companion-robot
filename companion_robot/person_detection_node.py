#!/usr/bin/env python3
"""
Person Following Node - TurtleBot4 Camera
Detects and follows closest person with adaptive speed
No facial recognition - just follows whoever is closest
"""

import sys
import os

import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import json

from companion_robot.core.person_detector import PersonDetector


class PersonFollowingNode(Node):
    def __init__(self):
        super().__init__('person_following_node')
        
        # Initialize person detector (YOLO only)
        self.detector = PersonDetector(model_size='n', confidence_threshold=0.5)
        
        # CV Bridge
        self.bridge = CvBridge()
        
        # QoS for camera
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Subscribe to TB4 camera
        self.camera_topic = '/oakd/rgb/preview/image_raw'
        self.image_sub = self.create_subscription(
            Image,
            self.camera_topic,
            self.image_callback,
            qos_profile
        )
        
        # Publisher for person tracking info
        self.tracking_pub = self.create_publisher(
            String,
            '/companion/person_tracking',
            10
        )
        
        # State
        self.frame_count = 0
        self.last_log_time = self.get_clock().now()
        
        # Person locking (follow first detected person only)
        self.locked_person_bbox = None
        self.person_locked = False
        self.frames_without_person = 0
        self.max_frames_lost = 30  # Unlock after 1 second of no detection
        
        self.get_logger().info('🎥 Person Following Node ready')
        self.get_logger().info(f'Subscribed to: {self.camera_topic}')
        self.get_logger().info('Publishing to: /companion/person_tracking')
    
    def image_callback(self, msg):
        """Process TB4 camera for person detection"""
        try:
            # Convert image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.frame_count += 1
            
            # Detect people
            detections, fps, _ = self.detector.detect(cv_image, visualize=False)
            
            # Person locking logic
            closest_person = None
            
            if detections:
                if not self.person_locked:
                    # Lock onto first detected person
                    closest_person = self.detector.get_largest_detection(detections)
                    self.locked_person_bbox = closest_person['bbox']
                    self.person_locked = True
                    self.frames_without_person = 0
                    self.get_logger().info('🔒 Locked onto person')
                else:
                    # Track the locked person (find closest match to locked bbox)
                    closest_person = self._find_locked_person(detections)
                    
                    if closest_person:
                        self.locked_person_bbox = closest_person['bbox']
                        self.frames_without_person = 0
                    else:
                        # Lost locked person
                        self.frames_without_person += 1
                        if self.frames_without_person > self.max_frames_lost:
                            self.person_locked = False
                            self.locked_person_bbox = None
                            self.get_logger().warn('⚠️  Person lost - unlocking')
            else:
                # No detections
                self.frames_without_person += 1
                if self.frames_without_person > self.max_frames_lost:
                    self.person_locked = False
                    self.locked_person_bbox = None
            
            # Publish tracking info
            tracking_msg = {
                'timestamp': self.get_clock().now().nanoseconds,
                'person_detected': closest_person is not None,
                'bbox': closest_person['bbox'] if closest_person else None,
                'distance': self.detector.estimate_distance(closest_person['bbox']) if closest_person else 0.0,
                'num_people': len(detections),
                'fps': fps
            }
            
            self.tracking_pub.publish(String(data=json.dumps(tracking_msg)))
            
            # Log periodically
            current_time = self.get_clock().now()
            time_diff = (current_time - self.last_log_time).nanoseconds / 1e9
            if time_diff >= 3.0:
                if closest_person:
                    dist = tracking_msg['distance']
                    self.get_logger().info(f'Tracking person | Distance: {dist:.1f}m | FPS: {fps:.0f}')
                else:
                    self.get_logger().info(f'No person detected | FPS: {fps:.0f}')
                self.last_log_time = current_time
        
        except Exception as e:
            self.get_logger().error(f'Error: {e}')
    
    def _find_locked_person(self, detections):
        """Find person matching locked bbox (closest match)"""
        if not self.locked_person_bbox or not detections:
            return None
        
        # Find detection with highest IoU to locked bbox
        best_match = None
        best_iou = 0.3  # Minimum IoU threshold
        
        for det in detections:
            iou = self._calculate_iou(self.locked_person_bbox, det['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_match = det
        
        return best_match
    
    def _calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max <= xi_min or yi_max <= yi_min:
            return 0.0
        
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        
        # Union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


def main(args=None):
    print("\n" + "=" * 60)
    print("PERSON FOLLOWING NODE - TB4 CAMERA")
    print("=" * 60)
    print("Detects and tracks closest person")
    print("=" * 60 + "\n")
    
    rclpy.init(args=args)
    node = PersonFollowingNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()