#!/usr/bin/env python3
"""
Vision Node - Laptop Webcam
Owner recognition + Gesture detection with enhanced UI
"""

import sys
import os

import rclpy

from rclpy.node import Node
from std_msgs.msg import String
import cv2
import json
import time

from companion_robot.core.owner_recognition import OwnerRecognition
from companion_robot.core.gesture_detector import GestureDetector, GestureCommand


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        
        # Initialize systems
        self.owner_system = OwnerRecognition(profile_path='config/owner_profile_deepface.pkl')
        self.gesture_detector = GestureDetector(stability_frames=5, hold_frames=45, cooldown_frames=30)
        
        # Open webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam")
        
        # Publishers
        self.owner_pub = self.create_publisher(String, '/companion/owner_info', 10)
        self.gesture_pub = self.create_publisher(String, '/companion/gestures', 10)
        
        # State
        self.frame_count = 0
        self.owner_locked = False
        self.skip_face_recognition = False
        self.last_confirmed_gesture = GestureCommand.NONE
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 2.0
        self.last_log_time = self.get_clock().now()
        
        # Statistics
        self.total_gestures = 0
        self.total_distance_commanded = 0.0
        self.session_start_time = time.time()
        
        # Timer (30 Hz)
        self.timer = self.create_timer(0.033, self.process_frame)
        
        self.get_logger().info('Vision System Ready')
    
    def process_frame(self):
        """Process webcam frame"""
        try:
            ret, frame = self.cap.read()
            if not ret:
                return
            
            self.frame_count += 1
            frame = cv2.flip(frame, 1)
            
            # Owner Recognition
            if self.owner_locked and self.skip_face_recognition:
                owner_info, tracked_people, fps = self.owner_system.process_frame_fast(frame)
                if not owner_info['locked']:
                    self.skip_face_recognition = False
                    self.owner_locked = False
            else:
                owner_info, tracked_people, fps = self.owner_system.process_frame(frame)
                if owner_info['locked'] and not self.owner_locked:
                    self.owner_locked = True
                    self.skip_face_recognition = True
                    self.get_logger().info('Owner Recognized')
            
            # Publish owner info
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
            
            # Gesture Detection
            current_gesture_name = None
            if owner_info['locked'] and owner_info['bbox'] is not None:
                gesture, confidence, hand_landmarks = self.gesture_detector.detect(
                    frame, roi=owner_info['bbox']
                )
                
                # Confirmed gesture
                if confidence == 1.0 and gesture != GestureCommand.NONE:
                    current_time = time.time()
                    time_since_last = current_time - self.last_gesture_time
                    
                    if gesture != self.last_confirmed_gesture or time_since_last > self.gesture_cooldown:
                        gesture_name = self.gesture_detector.classifier.get_gesture_name(gesture)
                        
                        # Publish
                        gesture_msg = {
                            'timestamp': self.get_clock().now().nanoseconds,
                            'gesture': gesture.value,
                            'gesture_name': gesture_name,
                            'confidence': confidence
                        }
                        self.gesture_pub.publish(String(data=json.dumps(gesture_msg)))
                        
                        # Update stats
                        self.total_gestures += 1
                        if 'forward' in gesture.value:
                            distance = int(gesture.value.split('_')[1].replace('m', ''))
                            self.total_distance_commanded += distance
                        
                        self.get_logger().info(f'Gesture: {gesture_name}')
                        self.last_confirmed_gesture = gesture
                        self.last_gesture_time = current_time
                        current_gesture_name = gesture_name
                
                elif gesture == GestureCommand.NONE:
                    self.last_confirmed_gesture = GestureCommand.NONE
                
                # Draw hand skeleton
                if hand_landmarks is not None:
                    frame = self.gesture_detector.draw_hand(frame, hand_landmarks, roi=owner_info['bbox'])
                
                # Show hold progress
                if 0 < confidence < 1.0:
                    gesture_name = self.gesture_detector.classifier.get_gesture_name(
                        self.gesture_detector.current_hold_gesture
                    )
                    self._draw_progress_bar(frame, confidence, gesture_name)
            
            # Enhanced Visualization
            frame = self._draw_enhanced_ui(frame, owner_info, tracked_people, fps, current_gesture_name)
            
            # Display
            cv2.imshow('Companion Robot - Vision System', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self._show_session_stats()
                rclpy.shutdown()
        
        except Exception as e:
            self.get_logger().error(f'Error: {e}')
    
    def _draw_progress_bar(self, frame, confidence, gesture_name):
        """Draw gesture hold progress bar"""
        h, w = frame.shape[:2]
        bar_y = h - 70
        bar_height = 40
        
        # Background
        cv2.rectangle(frame, (20, bar_y), (w - 20, bar_y + bar_height), (40, 40, 40), -1)
        
        # Progress
        bar_width = int(confidence * (w - 40))
        color = (0, int(255 * confidence), int(255 * (1 - confidence)))
        cv2.rectangle(frame, (20, bar_y), (20 + bar_width, bar_y + bar_height), color, -1)
        
        # Border
        cv2.rectangle(frame, (20, bar_y), (w - 20, bar_y + bar_height), (255, 255, 255), 3)
        
        # Text
        text = f'Hold: {gesture_name} - {confidence:.0%}'
        cv2.putText(frame, text, (30, bar_y + 27), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def _draw_enhanced_ui(self, frame, owner_info, tracked_people, fps, current_gesture=None):
        """Draw comprehensive UI overlay"""
        h, w = frame.shape[:2]
        
        # Header Panel
        cv2.rectangle(frame, (0, 0), (w, 100), (20, 20, 20), -1)
        cv2.rectangle(frame, (0, 0), (w, 100), (255, 255, 255), 2)
        
        # Owner status
        if owner_info['locked']:
            status = f"OWNER: {self.owner_system.profile_manager.owner_profile['name']}"
            color = (0, 255, 0)
            cv2.circle(frame, (w - 30, 30), 12, (0, 255, 0), -1)
        else:
            status = "SCANNING..."
            color = (100, 100, 100)
            cv2.circle(frame, (w - 30, 30), 12, (100, 100, 100), -1)
        
        cv2.putText(frame, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # FPS and people count
        cv2.putText(frame, f"FPS: {fps:.0f}", (15, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"People: {len(tracked_people)}", (120, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Stats Panel (Bottom Right)
        stats_w = 250
        stats_h = 120
        stats_x = w - stats_w - 10
        stats_y = h - stats_h - 80
        
        cv2.rectangle(frame, (stats_x, stats_y), (w - 10, stats_y + stats_h), (20, 20, 20), -1)
        cv2.rectangle(frame, (stats_x, stats_y), (w - 10, stats_y + stats_h), (100, 100, 100), 2)
        
        # Session stats
        session_time = time.time() - self.session_start_time
        cv2.putText(frame, "SESSION STATS", (stats_x + 10, stats_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Time: {int(session_time)}s", (stats_x + 10, stats_y + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Gestures: {self.total_gestures}", (stats_x + 10, stats_y + 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Distance: {self.total_distance_commanded:.1f}m", (stats_x + 10, stats_y + 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Current Gesture Indicator
        if current_gesture:
            gesture_panel_h = 80
            gesture_y = h - gesture_panel_h - 10
            cv2.rectangle(frame, (10, gesture_y), (w - stats_w - 20, h - 10), (0, 150, 0), -1)
            cv2.rectangle(frame, (10, gesture_y), (w - stats_w - 20, h - 10), (0, 255, 0), 3)
            
            cv2.putText(frame, f"EXECUTING: {current_gesture}", (20, gesture_y + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, "Press Q to quit | Hold gestures for 1.5s", 
                   (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        return frame
    
    def _show_session_stats(self):
        """Print session statistics on exit"""
        session_time = time.time() - self.session_start_time
        print("\n" + "=" * 60)
        print("SESSION SUMMARY")
        print("=" * 60)
        print(f"Duration: {int(session_time)}s")
        print(f"Frames processed: {self.frame_count}")
        print(f"Gestures detected: {self.total_gestures}")
        print(f"Total distance commanded: {self.total_distance_commanded:.1f}m")
        print("=" * 60)
    
    def destroy_node(self):
        """Cleanup"""
        self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    print("\n" + "=" * 60)
    print("COMPANION ROBOT - VISION SYSTEM")
    print("=" * 60)
    print("Owner Recognition + Gesture Detection")
    print("=" * 60 + "\n")
    
    rclpy.init(args=args)
    node = VisionNode()
    rclpy.spin(node)
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()