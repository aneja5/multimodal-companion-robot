#!/usr/bin/env python3
"""
Robot Control Node - Polished for Demo
Clean logging, statistics tracking, enhanced feedback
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
from std_msgs.msg import String
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import json
import time
import math

from companion_robot.core.robot_state_machine import RobotStateMachine, RobotMode
from companion_robot.core.gesture_classifier import GestureCommand


class RobotControlNode(Node):
    def __init__(self):
        super().__init__('robot_control_node')
        
        # Initialize systems
        self.state_machine = RobotStateMachine()
        
        # Subscribers
        self.owner_sub = self.create_subscription(String, '/companion/owner_info', 
                                                  self.owner_callback, 10)
        self.gesture_sub = self.create_subscription(String, '/companion/gestures', 
                                                     self.gesture_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', 
                                                  self.odom_callback, 10)
        self.tracking_sub = self.create_subscription(String, '/companion/person_tracking',
                                                      self.tracking_callback, 10)
        
        # Publisher
        self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.base_frame_id = 'base_link'
        
        # Odometry
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_theta = 0.0
        self.origin_x = None
        self.origin_y = None
        self.odom_initialized = False
        
        # Movement
        self.movement_start_x = 0.0
        self.movement_start_y = 0.0
        self.target_distance = 0.0
        self.distance_traveled = 0.0
        
        # State
        self.owner_locked = False
        self.current_mode = RobotMode.IDLE
        self.last_log_time = self.get_clock().now()
        self.processed_gesture_ids = set()
        self.temp_action_start_time = None
        
        # Person tracking (for follow mode)
        self.person_detected = False
        self.person_bbox = None
        self.person_distance = 0.0
        self.frame_width = 250  # TB4 camera width
        
        # Parameters
        self.turn_speed = 0.5
        self.forward_speed = 0.2
        self.distance_tolerance = 0.05
        
        # Follow mode parameters (adaptive speed with safety)
        self.follow_target_distance = 1.0  # Ideal distance
        self.follow_min_speed = 0.05       # Minimum speed
        self.follow_max_speed = 0.35       # Maximum speed
        self.follow_distance_min = 0.4     # STOP if closer (safety!)
        self.follow_distance_max = 2.5     # Speed up if farther
        
        # Statistics
        self.total_distance_traveled = 0.0
        self.total_turns = 0
        self.total_gestures = 0
        self.session_start_time = time.time()
        
        # Control loop (50 Hz)
        self.control_timer = self.create_timer(0.02, self.control_loop)
        
        self.get_logger().info('Robot Control Ready')
    
    def odom_callback(self, msg):
        """Update odometry"""
        try:
            self.current_x = msg.pose.pose.position.x
            self.current_y = msg.pose.pose.position.y
            
            orientation = msg.pose.pose.orientation
            self.current_theta = self._quaternion_to_yaw(orientation)
            
            if not self.odom_initialized:
                self.origin_x = self.current_x
                self.origin_y = self.current_y
                self.odom_initialized = True
                self.get_logger().info(f'Origin set: ({self.origin_x:.2f}, {self.origin_y:.2f})')
        
        except Exception as e:
            self.get_logger().error(f'Odom error: {e}')
    
    def _quaternion_to_yaw(self, q):
        """Convert quaternion to yaw"""
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)
    
    def owner_callback(self, msg):
        """Update owner state"""
        try:
            owner_data = json.loads(msg.data)
            was_locked = self.owner_locked
            self.owner_locked = owner_data['owner_locked']
            
            # Safety: stop if owner lock lost during movement
            if was_locked and not self.owner_locked:
                if self.current_mode not in [RobotMode.IDLE, RobotMode.STOPPED]:
                    self.get_logger().warn('Owner lost - Emergency stop!')
                    self.state_machine.reset()
                    self.current_mode = RobotMode.IDLE
                    self.stop_robot()
        except Exception as e:
            self.get_logger().error(f'Owner callback error: {e}')
    
    def tracking_callback(self, msg):
        """Update person tracking from TB4 camera"""
        try:
            tracking_data = json.loads(msg.data)
            self.person_detected = tracking_data['person_detected']
            self.person_bbox = tracking_data['bbox']
            self.person_distance = tracking_data['distance']
        except Exception as e:
            self.get_logger().error(f'Tracking callback error: {e}')
    
    def gesture_callback(self, msg):
        """Process gestures"""
        try:
            gesture_data = json.loads(msg.data)
            gesture_timestamp = gesture_data['timestamp']
            gesture_str = gesture_data['gesture']
            gesture_name = gesture_data['gesture_name']
            
            # Deduplication
            if gesture_timestamp in self.processed_gesture_ids:
                return
            
            self.processed_gesture_ids.add(gesture_timestamp)
            if len(self.processed_gesture_ids) > 100:
                self.processed_gesture_ids.remove(min(self.processed_gesture_ids))
            
            if not self.odom_initialized:
                return
            
            # Process
            gesture = GestureCommand(gesture_str)
            new_mode, action_type, target_dist = self.state_machine.process_gesture(gesture)
            
            self.current_mode = new_mode
            self.target_distance = target_dist
            self.total_gestures += 1
            
            # Log cleanly
            if new_mode == RobotMode.MOVING_FORWARD:
                self.movement_start_x = self.current_x
                self.movement_start_y = self.current_y
                self.distance_traveled = 0.0
                self.get_logger().info(f'→ Moving forward {target_dist:.0f}m')
            
            elif new_mode in [RobotMode.TURNING_LEFT, RobotMode.TURNING_RIGHT]:
                self.temp_action_start_time = time.time()
                self.temp_action_duration = 1.5708 / self.turn_speed
                self.total_turns += 1
                direction = "left" if new_mode == RobotMode.TURNING_LEFT else "right"
                self.get_logger().info(f'Turning {direction} 90°')
            
            elif new_mode == RobotMode.RETURNING_HOME:
                self.get_logger().info('Returning to origin')
            
            elif new_mode == RobotMode.FOLLOWING:
                self.get_logger().info('Follow mode activated')
            
            elif new_mode == RobotMode.STOPPED:
                self.get_logger().info('Stopped')
            
        except Exception as e:
            self.get_logger().error(f'Gesture error: {e}')
    
    def tracking_callback(self, msg):
        """Update person tracking from TB4 camera"""
        try:
            tracking_data = json.loads(msg.data)
            self.person_detected = tracking_data['person_detected']
            self.person_bbox = tracking_data['bbox']
            self.person_distance = tracking_data['distance']
        except Exception as e:
            self.get_logger().error(f'Tracking error: {e}')
    
    def control_loop(self):
        """Main control loop"""
        try:
            if not self.odom_initialized:
                return
            
            # Check turn timeout
            if self.temp_action_start_time is not None:
                if time.time() - self.temp_action_start_time >= self.temp_action_duration:
                    self.state_machine.complete_temporary_action()
                    self.current_mode = self.state_machine.get_current_mode()
                    self.temp_action_start_time = None
            
            # Create command
            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = self.base_frame_id
            
            # Execute mode
            if self.current_mode == RobotMode.TURNING_LEFT:
                cmd.twist.angular.z = self.turn_speed
            
            elif self.current_mode == RobotMode.TURNING_RIGHT:
                cmd.twist.angular.z = -self.turn_speed
            
            elif self.current_mode == RobotMode.MOVING_FORWARD:
                dx = self.current_x - self.movement_start_x
                dy = self.current_y - self.movement_start_y
                self.distance_traveled = math.sqrt(dx**2 + dy**2)
                
                if self.distance_traveled >= self.target_distance - self.distance_tolerance:
                    self.total_distance_traveled += self.distance_traveled
                    self.get_logger().info(f'Completed {self.distance_traveled:.2f}m')
                    self.state_machine.complete_temporary_action()
                    self.current_mode = self.state_machine.get_current_mode()
                else:
                    cmd.twist.linear.x = self.forward_speed
            
            elif self.current_mode == RobotMode.FOLLOWING:
                # ADAPTIVE SPEED FOLLOWING with SAFETY
                if self.person_detected and self.person_bbox:
                    # Calculate centering error
                    x1, y1, x2, y2 = self.person_bbox
                    person_center_x = (x1 + x2) / 2
                    frame_center = self.frame_width / 2
                    center_error = (person_center_x - frame_center) / frame_center
                    
                    # Angular velocity (turn to center person)
                    angular_z = -center_error * 0.8
                    angular_z = max(-0.8, min(0.8, angular_z))
                    
                    # SAFETY: Stop if too close!
                    if self.person_distance < self.follow_distance_min:
                        # TOO CLOSE - STOP!
                        linear_x = 0.0
                        angular_z = 0.0  # Also stop turning
                        
                        # Log safety stop
                        current_time = self.get_clock().now()
                        time_diff = (current_time - self.last_log_time).nanoseconds / 1e9
                        if time_diff >= 2.0:
                            self.get_logger().info(
                                f'SAFETY STOP | Too close: {self.person_distance:.2f}m'
                            )
                            self.last_log_time = current_time
                    
                    elif self.person_distance > self.follow_distance_max:
                        # Too far - speed up!
                        linear_x = self.follow_max_speed
                    
                    elif abs(self.person_distance - self.follow_target_distance) < 0.2:
                        # Good distance - just maintain
                        linear_x = 0.0
                    
                    else:
                        # ADAPTIVE SPEED: Proportional to distance error
                        distance_error = self.person_distance - self.follow_target_distance
                        speed_factor = abs(distance_error) / 1.0
                        linear_x = speed_factor * self.follow_max_speed
                        linear_x = max(self.follow_min_speed, min(self.follow_max_speed, linear_x))
                    
                    cmd.twist.linear.x = linear_x
                    cmd.twist.angular.z = angular_z
                    
                    # Log follow status
                    current_time = self.get_clock().now()
                    time_diff = (current_time - self.last_log_time).nanoseconds / 1e9
                    if time_diff >= 2.0:
                        status = "SAFETY STOP" if linear_x == 0 and self.person_distance < self.follow_distance_min else "FOLLOWING"
                        self.get_logger().info(
                            f'{status} | Dist: {self.person_distance:.1f}m | Speed: {abs(linear_x):.2f} m/s'
                        )
                        self.last_log_time = current_time
                else:
                    # No person detected - stop
                    cmd.twist.linear.x = 0.0
                    cmd.twist.angular.z = 0.0
            
            elif self.current_mode == RobotMode.RETURNING_HOME:
                dx = self.origin_x - self.current_x
                dy = self.origin_y - self.current_y
                distance_to_origin = math.sqrt(dx**2 + dy**2)
                angle_to_origin = math.atan2(dy, dx)
                angle_diff = math.atan2(math.sin(angle_to_origin - self.current_theta), 
                                       math.cos(angle_to_origin - self.current_theta))
                
                if distance_to_origin < 0.1:
                    self.get_logger().info('✓ Returned to origin')
                    self.state_machine.complete_temporary_action()
                    self.current_mode = self.state_machine.get_current_mode()
                else:
                    if abs(angle_diff) > 0.1:
                        cmd.twist.angular.z = 0.5 if angle_diff > 0 else -0.5
                    else:
                        cmd.twist.linear.x = min(0.2, distance_to_origin * 0.5)
                        cmd.twist.angular.z = angle_diff * 0.5
            
            self.cmd_vel_pub.publish(cmd)
        
        except Exception as e:
            self.get_logger().error(f'Control error: {e}')
    
    def stop_robot(self):
        """Emergency stop"""
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = self.base_frame_id
        self.cmd_vel_pub.publish(cmd)
    
    def show_final_stats(self):
        """Show final statistics"""
        session_time = time.time() - self.session_start_time
        print("\n" + "=" * 60)
        print("ROBOT CONTROL SESSION SUMMARY")
        print("=" * 60)
        print(f"Session duration: {int(session_time)}s")
        print(f"Total gestures: {self.total_gestures}")
        print(f"Distance traveled: {self.total_distance_traveled:.2f}m")
        print(f"Total turns: {self.total_turns}")
        print("=" * 60)


def main(args=None):
    print("\n" + "=" * 60)
    print("COMPANION ROBOT - CONTROL SYSTEM")
    print("=" * 60)
    print("Gesture Commands:")
    print("  ✌️  Peace sign → FOLLOW mode (adaptive speed)")
    print("  1 finger → Forward 1m")
    print("  3-5 fingers → Forward 3-5m")
    print("  Thumb L/R → Turn 90°")
    print("  Fist → Stop")
    print("  OK sign → Return home")
    print("=" * 60 + "\n")
    
    rclpy.init(args=args)
    
    try:
        node = RobotControlNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
        node.show_final_stats()
        node.stop_robot()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()