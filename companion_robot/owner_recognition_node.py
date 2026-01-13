#!/usr/bin/env python3
"""
Owner Recognition Node - Laptop Webcam
Uses laptop webcam for facial recognition and tracking
No ROS image subscription - direct OpenCV capture
"""

import sys
import os

import rclpy

from rclpy.node import Node
from std_msgs.msg import String
import cv2
import json

from companion_robot.core.owner_recognition import OwnerRecognition


class OwnerRecognitionNode(Node):
    def __init__(self):
        super().__init__('owner_recognition_node')
        
        self.get_logger().info('Initializing Owner Recognition (Laptop Webcam)...')
        
        # Initialize owner recognition system
        try:
            self.owner_system = OwnerRecognition(
                profile_path='config/owner_profile.pkl'
            )
            self.get_logger().info('Owner recognition system loaded')
        except ValueError as e:
            self.get_logger().error(f'Failed to load owner profile: {e}')
            raise
        
        # Open laptop webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap.isOpened():
            self.get_logger().error('Failed to open webcam!')
            raise RuntimeError("Cannot open webcam")
        
        self.get_logger().info('Webcam opened successfully')
        
        # Publisher for owner information
        self.owner_pub = self.create_publisher(
            String,
            '/companion/owner_info',
            10
        )
        
        # State
        self.frame_count = 0
        self.owner_locked = False
        self.skip_face_recognition = False
        self.last_log_time = self.get_clock().now()
        
        # Timer for processing frames
        self.timer = self.create_timer(0.033, self.process_frame)  # ~30 Hz
        
        self.get_logger().info('Publishing owner info to: /companion/owner_info')
        self.get_logger().info('Owner Recognition ready!')
        self.get_logger().info('Stand in front of laptop camera...')
    
    def process_frame(self):
        """Process webcam frames for owner recognition"""
        try:
            ret, frame = self.cap.read()
            if not ret:
                return
            
            self.frame_count += 1
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process with appropriate method
            if self.owner_locked and self.skip_face_recognition:
                # Fast tracking (no facial recognition)
                owner_info, tracked_people, fps = self.owner_system.process_frame_fast(frame)
                
                # If track lost, re-enable facial recognition
                if not owner_info['locked']:
                    self.skip_face_recognition = False
                    self.owner_locked = False
                    self.get_logger().warn('Owner track lost! Re-enabling facial recognition...')
            else:
                # Full recognition with facial recognition
                owner_info, tracked_people, fps = self.owner_system.process_frame(frame)
                
                # Check if owner just got locked
                if owner_info['locked'] and not self.owner_locked:
                    self.owner_locked = True
                    self.skip_face_recognition = True
                    self.get_logger().info('OWNER LOCKED! Switching to fast tracking')
            
            # Publish owner information
            owner_msg = {
                'timestamp': self.get_clock().now().nanoseconds,
                'frame_id': self.frame_count,
                'owner_locked': owner_info['locked'],
                'owner_track_id': owner_info['track_id'],
                'owner_bbox': owner_info['bbox'],
                'owner_distance': owner_info['distance_estimate'],
                'owner_confidence': owner_info['confidence'],
                'num_people': len(tracked_people),
                'fps': fps
            }
            
            self.owner_pub.publish(String(data=json.dumps(owner_msg)))
            
            # Log stats every 2 seconds
            current_time = self.get_clock().now()
            time_diff = (current_time - self.last_log_time).nanoseconds / 1e9
            
            if time_diff >= 2.0:
                if owner_info['locked']:
                    status = f"OWNER LOCKED (ID:{owner_info['track_id']})"
                    if owner_info['bbox']:
                        status += f" | Distance: {owner_info['distance_estimate']:.1f}m"
                else:
                    status = f"SCANNING ({len(tracked_people)} people visible)"
                
                self.get_logger().info(f'FPS: {fps:.1f} | {status}')
                self.last_log_time = current_time
            
            # Optional: Display frame (comment out for production)
            # Uncomment these lines if you want to see the camera feed
            # debug_frame = self.owner_system.draw_detections(frame.copy(), owner_info, tracked_people)
            # cv2.imshow('Owner Recognition', debug_frame)
            # cv2.waitKey(1)
        
        except Exception as e:
            self.get_logger().error(f'Error processing frame: {e}')
    
    def destroy_node(self):
        """Cleanup"""
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    print("\n" + "=" * 60)
    print("OWNER RECOGNITION - LAPTOP WEBCAM")
    print("=" * 60)
    print("\nThis node:")
    print("Uses your laptop webcam")
    print("Recognizes you via facial recognition")
    print("Locks onto you exclusively")
    print("Publishes to /companion/owner_info")
    print("\nStand in front of laptop camera!")
    print("Press Ctrl+C to quit")
    print("=" * 60 + "\n")
    
    rclpy.init(args=args)
    
    node = OwnerRecognitionNode()
    rclpy.spin(node)
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()