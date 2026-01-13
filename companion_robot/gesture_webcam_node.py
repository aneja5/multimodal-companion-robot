#!/usr/bin/env python3
"""
Gesture Detection Node - Laptop Webcam
Uses laptop webcam for easy gesture input
No owner tracking needed - just detects ANY hand gestures
"""

import sys
import os

import rclpy

from rclpy.node import Node
from std_msgs.msg import String
import cv2
import json
import time

from companion_robot.core.gesture_detector import GestureDetector, GestureCommand


class GestureWebcamNode(Node):
    def __init__(self):
        super().__init__('gesture_webcam_node')
        
        self.get_logger().info('Initializing Gesture Detection (Laptop Webcam)...')
        
        # Initialize gesture detector
        self.gesture_detector = GestureDetector(
            stability_frames=2,      # Fast detection
            hold_frames=10,          # Hold for ~0.3s at 30fps
            cooldown_frames=30       # 1s cooldown
        )
        
        # Open laptop webcam
        self.cap = cv2.VideoCapture(0)  # /dev/video0
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap.isOpened():
            self.get_logger().error('Failed to open webcam!')
            raise RuntimeError("Cannot open webcam")
        
        self.get_logger().info('Webcam opened successfully')
        
        # Publisher for gestures
        self.gesture_pub = self.create_publisher(
            String,
            '/companion/gestures',
            10
        )
        
        # State
        self.frame_count = 0
        self.last_gesture = GestureCommand.NONE
        self.last_confirmed_gesture = GestureCommand.NONE
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 2.0  # 2 seconds between same gestures
        
        # Timer for processing frames
        self.timer = self.create_timer(0.033, self.process_frame)  # ~30 Hz
        
        self.get_logger().info('Publishing gestures to: /companion/gestures')
        self.get_logger().info('Gesture Detection ready!')
        self.get_logger().info('\nShow gestures to your laptop camera:')
        self.get_logger().info('  ✌️  FOLLOW - Peace sign')
        self.get_logger().info('  ✋ STOP - Open palm')
        self.get_logger().info('  👉 COME_HERE - Pointing')
        self.get_logger().info('  👈 TURN_LEFT - Thumb left')
        self.get_logger().info('  👉 TURN_RIGHT - Thumb right')
    
    def process_frame(self):
        """Process webcam frames for gesture detection"""
        try:
            ret, frame = self.cap.read()
            if not ret:
                return
            
            self.frame_count += 1
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect gestures (full frame - no ROI needed)
            gesture, confidence, hand_landmarks = self.gesture_detector.detect(frame)
            
            # Draw hand skeleton
            if hand_landmarks is not None:
                frame = self.gesture_detector.draw_hand(frame, hand_landmarks)
            
            # Process confirmed gestures
            if confidence == 1.0 and gesture != GestureCommand.NONE:
                # Check cooldown to prevent spam
                current_time = time.time()
                time_since_last = current_time - self.last_gesture_time
                
                # Only publish if different gesture OR cooldown expired
                if gesture != self.last_confirmed_gesture or time_since_last > self.gesture_cooldown:
                    gesture_name = self.gesture_detector.classifier.get_gesture_name(gesture)
                    
                    # Publish gesture
                    gesture_msg = {
                        'timestamp': self.get_clock().now().nanoseconds,
                        'gesture': gesture.value,
                        'gesture_name': gesture_name,
                        'confidence': confidence
                    }
                    
                    self.gesture_pub.publish(String(data=json.dumps(gesture_msg)))
                    
                    self.get_logger().info(f'👆 GESTURE: {gesture_name}')
                    self.last_confirmed_gesture = gesture
                    self.last_gesture_time = current_time
            
            # Show gesture progress bar
            if confidence > 0 and confidence < 1.0:
                h, w = frame.shape[:2]
                bar_width = int(confidence * (w - 40))
                cv2.rectangle(frame, (20, h - 40), (w - 20, h - 20), (50, 50, 50), -1)
                cv2.rectangle(frame, (20, h - 40), (20 + bar_width, h - 20), (0, 255, 0), -1)
                
                gesture_name = self.gesture_detector.classifier.get_gesture_name(
                    self.gesture_detector.current_hold_gesture
                )
                cv2.putText(frame, f'Holding: {gesture_name} {confidence:.0%}',
                           (25, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show instructions
            cv2.putText(frame, 'Show gestures here', (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, 'Press Q to quit', (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Display
            cv2.imshow('Gesture Detection - Laptop Camera', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.get_logger().info('Quit requested')
                rclpy.shutdown()
        
        except Exception as e:
            self.get_logger().error(f'Error processing frame: {e}')
    
    def destroy_node(self):
        """Cleanup"""
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    print("\n" + "=" * 60)
    print("GESTURE DETECTION - LAPTOP WEBCAM")
    print("=" * 60)
    print("\nThis node:")
    print("Uses your laptop webcam")
    print("Detects hand gestures")
    print("Publishes to /companion/gestures")
    print("\nShow gestures to your laptop camera!")
    print("Hold each gesture for ~0.5 seconds")
    print("\nPress Q in window to quit")
    print("=" * 60 + "\n")
    
    rclpy.init(args=args)
    
    node = GestureWebcamNode()
    rclpy.spin(node)
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()