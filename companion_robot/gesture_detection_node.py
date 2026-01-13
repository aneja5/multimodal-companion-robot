#!/usr/bin/env python3
"""
Gesture Detection Node - Step 4
Detects hand gestures from owner using MediaPipe
Subscribes to owner info and camera feed
Publishes detected gestures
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

from companion_robot.core.gesture_detector import GestureDetector, GestureCommand


class GestureDetectionNode(Node):
    def __init__(self):
        super().__init__('gesture_detection_node')
        
        self.get_logger().info('Initializing Gesture Detection Node...')
        
        # CV Bridge
        self.bridge = CvBridge()
        
        # Initialize gesture detector
        self.get_logger().info('Loading MediaPipe gesture detector...')
        self.gesture_detector = GestureDetector(
            stability_frames=5,
            hold_frames=30,
            cooldown_frames=45
        )
        self.get_logger().info('Gesture detector loaded')
        
        # QoS profile matching camera
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Subscribe to camera
        self.camera_topic = '/oakd/rgb/preview/image_raw'
        self.image_sub = self.create_subscription(
            Image,
            self.camera_topic,
            self.image_callback,
            qos_profile
        )
        
        # Subscribe to owner info
        self.owner_sub = self.create_subscription(
            String,
            '/companion/owner_info',
            self.owner_callback,
            10
        )
        
        # Publisher for gesture commands
        self.gesture_pub = self.create_publisher(
            String,
            '/companion/gestures',
            10
        )
        
        # State
        self.current_image = None
        self.owner_locked = False
        self.owner_bbox = None
        self.frame_count = 0
        self.last_gesture = GestureCommand.NONE
        self.last_log_time = self.get_clock().now()
        
        # NO frame skipping for gesture detection - process every frame for smoothness
        
        self.get_logger().info(f'Subscribed to: {self.camera_topic}')
        self.get_logger().info('Subscribed to: /companion/owner_info')
        self.get_logger().info('Publishing gestures to: /companion/gestures')
        self.get_logger().info('Gesture Detection Node ready!')
        self.get_logger().info('\nGestures:')
        self.get_logger().info('  ✌️  FOLLOW - Peace sign (2 fingers)')
        self.get_logger().info('  ✋ STOP - Open palm (all fingers)')
        self.get_logger().info('  👉 COME_HERE - Pointing (index only)')
        self.get_logger().info('  👈 TURN_LEFT - Thumb left')
        self.get_logger().info('  👉 TURN_RIGHT - Thumb right')
    
    def owner_callback(self, msg):
        """Update owner information"""
        try:
            owner_data = json.loads(msg.data)
            was_locked = self.owner_locked
            self.owner_locked = owner_data['owner_locked']
            self.owner_bbox = owner_data['owner_bbox']
            
            # Log when owner lock changes
            if self.owner_locked and not was_locked:
                self.get_logger().info(f'Owner locked! ROI: {self.owner_bbox}')
            elif not self.owner_locked and was_locked:
                self.get_logger().warn('Owner lock lost!')
                
        except Exception as e:
            self.get_logger().error(f'Error parsing owner info: {e}')
    
    def image_callback(self, msg):
        """Process incoming camera frames"""
        try:
            # Convert ROS Image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.current_image = cv_image
            self.frame_count += 1
            
            # Process EVERY frame for smooth gesture detection
            
            # Only detect gestures if owner is locked and visible
            if not self.owner_locked or self.owner_bbox is None:
                # Log every 60 frames why we're not detecting
                if self.frame_count % 60 == 0:
                    if not self.owner_locked:
                        self.get_logger().warn('Waiting for owner lock...')
                    elif self.owner_bbox is None:
                        self.get_logger().warn('Owner locked but bbox is None!')
                return
            
            # Detect gesture in owner's ROI
            gesture, confidence, hand_landmarks = self.gesture_detector.detect(
                cv_image,
                roi=self.owner_bbox
            )
            
            # Publish confirmed gestures
            if confidence == 1.0 and gesture != GestureCommand.NONE:
                gesture_name = self.gesture_detector.classifier.get_gesture_name(gesture)
                
                gesture_msg = {
                    'timestamp': self.get_clock().now().nanoseconds,
                    'frame_id': self.frame_count,
                    'gesture': gesture.value,
                    'gesture_name': gesture_name,
                    'confidence': confidence
                }
                
                self.gesture_pub.publish(String(data=json.dumps(gesture_msg)))
                
                # Log confirmed gesture
                if gesture != self.last_gesture:
                    self.get_logger().info(f'GESTURE DETECTED: {gesture_name}')
                    self.last_gesture = gesture
            
            # Reset last gesture when none detected
            elif gesture == GestureCommand.NONE and confidence == 0.0:
                self.last_gesture = GestureCommand.NONE
            
            # Log progress for gestures being held
            elif confidence > 0 and confidence < 1.0:
                current_time = self.get_clock().now()
                time_diff = (current_time - self.last_log_time).nanoseconds / 1e9
                
                if time_diff >= 0.5:  # Log every 0.5s during hold
                    gesture_name = self.gesture_detector.classifier.get_gesture_name(
                        self.gesture_detector.current_hold_gesture
                    )
                    self.get_logger().info(
                        f'Holding {gesture_name}: {confidence:.0%}'
                    )
                    self.last_log_time = current_time
            
            # Save debug frames with hand skeleton periodically
            if self.frame_count % 30 == 0 and hand_landmarks is not None:
                debug_frame = cv_image.copy()
                
                # Draw hand skeleton
                self.gesture_detector.draw_hand(
                    debug_frame, hand_landmarks, roi=self.owner_bbox
                )
                
                # Draw owner bbox
                if self.owner_bbox:
                    x1, y1, x2, y2 = self.owner_bbox
                    cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(debug_frame, 'OWNER ROI', 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                output_path = f'/tmp/gesture_frame_{self.frame_count}.jpg'
                cv2.imwrite(output_path, debug_frame)
                if self.frame_count == 30:
                    self.get_logger().info(f'Saving gesture debug frames to /tmp/gesture_frame_*.jpg')
        
        except Exception as e:
            self.get_logger().error(f'Error processing frame: {e}')
            import traceback
            self.get_logger().error(traceback.format_exc())


def main(args=None):
    print("\n" + "=" * 60)
    print("GESTURE DETECTION NODE - STEP 4")
    print("=" * 60)
    print("\nThis node will:")
    print("  1. Receive camera feed and owner info")
    print("  2. Detect hand gestures in owner's ROI")
    print("  3. Publish confirmed gestures to /companion/gestures")
    print("  4. Save debug frames to /tmp/")
    print("\nMake sure owner_recognition node is running!")
    print("\nGestures (hold for 1 second):")
    print("  ✌️  FOLLOW - Peace sign")
    print("  ✋ STOP - Open palm")
    print("  👉 COME_HERE - Pointing")
    print("  👈 TURN_LEFT - Thumb left")
    print("  👉 TURN_RIGHT - Thumb right")
    print("\nPress Ctrl+C to quit")
    print("=" * 60 + "\n")
    
    rclpy.init(args=args)
    
    node = GestureDetectionNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()