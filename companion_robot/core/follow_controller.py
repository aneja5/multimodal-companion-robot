"""
Follow Controller - Generates movement commands based on owner position
"""

import numpy as np
from enum import Enum

class FollowController:
    def __init__(self, 
                 target_distance=1.0,
                 distance_tolerance=0.2,
                 max_linear_speed=0.3,
                 max_angular_speed=0.8):
        """
        Initialize follow controller
        
        Args:
            target_distance: Desired following distance (meters)
            distance_tolerance: Distance tolerance (meters)
            max_linear_speed: Maximum forward speed (m/s)
            max_angular_speed: Maximum rotation speed (rad/s)
        """
        self.target_distance = target_distance
        self.distance_tolerance = distance_tolerance
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        
        # Control gains (tune these for smooth motion)
        self.kp_linear = 0.5  # Proportional gain for linear velocity
        self.kp_angular = 1.0  # Proportional gain for angular velocity
        
        # Frame dimensions (will be set when processing)
        self.frame_width = 640
        self.frame_height = 480
    
    def compute_velocity(self, owner_bbox, owner_distance, frame_shape, robot_mode):
        """
        Compute velocity commands based on owner position
        
        Args:
            owner_bbox: (x1, y1, x2, y2) - owner's bounding box
            owner_distance: float - estimated distance to owner (meters)
            frame_shape: (height, width) - camera frame dimensions
            robot_mode: RobotMode enum - current robot mode
        
        Returns:
            cmd: dict with keys:
                - linear_x: forward/backward velocity (m/s)
                - angular_z: rotation velocity (rad/s)
                - description: text description of action
        """
        from core.robot_state_machine import RobotMode
        
        self.frame_height, self.frame_width = frame_shape[:2]
        
        # Default: no movement
        cmd = {
            'linear_x': 0.0,
            'angular_z': 0.0,
            'description': 'IDLE'
        }
        
        # Only move in FOLLOWING or APPROACHING modes
        if robot_mode not in [RobotMode.FOLLOWING, RobotMode.APPROACHING]:
            if robot_mode == RobotMode.STOPPED:
                cmd['description'] = 'STOPPED'
            return cmd
        
        if owner_bbox is None:
            cmd['description'] = 'NO OWNER VISIBLE'
            return cmd
        
        # Calculate owner center in frame
        x1, y1, x2, y2 = owner_bbox
        owner_center_x = (x1 + x2) / 2
        owner_center_y = (y1 + y2) / 2
        
        # Calculate centering error (normalized -1 to 1)
        # Negative = owner on left, Positive = owner on right
        frame_center_x = self.frame_width / 2
        center_error = (owner_center_x - frame_center_x) / (self.frame_width / 2)
        
        # Calculate distance error
        distance_error = owner_distance - self.target_distance
        
        # ANGULAR VELOCITY (centering)
        # Turn to keep owner centered in frame
        angular_z = -center_error * self.kp_angular
        angular_z = np.clip(angular_z, -self.max_angular_speed, self.max_angular_speed)
        
        # LINEAR VELOCITY (distance maintenance)
        if robot_mode == RobotMode.FOLLOWING:
            # Maintain target distance
            if distance_error > self.distance_tolerance:
                # Too far - move forward
                linear_x = distance_error * self.kp_linear
                linear_x = np.clip(linear_x, 0, self.max_linear_speed)
                description = f"FOLLOWING (closing {distance_error:.1f}m)"
            elif distance_error < -self.distance_tolerance:
                # Too close - move backward
                linear_x = distance_error * self.kp_linear
                linear_x = np.clip(linear_x, -self.max_linear_speed * 0.5, 0)
                description = f"FOLLOWING (backing {-distance_error:.1f}m)"
            else:
                # Good distance - just center
                linear_x = 0.0
                description = "FOLLOWING (good distance)"
        
        elif robot_mode == RobotMode.APPROACHING:
            # Approach more aggressively
            if owner_distance > 0.5:
                linear_x = self.max_linear_speed * 0.8  # Faster approach
                description = f"APPROACHING ({owner_distance:.1f}m)"
            else:
                linear_x = 0.0
                description = "REACHED OWNER"
        
        else:
            linear_x = 0.0
            description = "IDLE"
        
        # Apply angular velocity scaling based on linear velocity
        # (slower rotation when moving fast forward)
        if abs(linear_x) > 0.1:
            angular_z *= 0.7
        
        cmd = {
            'linear_x': linear_x,
            'angular_z': angular_z,
            'description': description
        }
        
        return cmd
    
    def visualize_command(self, frame, cmd, owner_bbox):
        """
        Draw velocity command visualization on frame
        
        Args:
            frame: BGR image
            cmd: Command dict from compute_velocity
            owner_bbox: Owner's bounding box
        
        Returns:
            frame: Frame with visualization
        """
        import cv2
        
        h, w = frame.shape[:2]
        
        # Draw command info panel
        panel_height = 100
        cv2.rectangle(frame, (0, h - panel_height), (w, h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, h - panel_height), (w, h), (255, 255, 255), 2)
        
        # Command description
        cv2.putText(frame, f"Action: {cmd['description']}", 
                   (10, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Velocity values
        linear_text = f"Linear: {cmd['linear_x']:+.2f} m/s"
        angular_text = f"Angular: {cmd['angular_z']:+.2f} rad/s"
        
        cv2.putText(frame, linear_text, 
                   (10, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, angular_text, 
                   (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Draw velocity arrows if owner visible
        if owner_bbox is not None:
            center_x = w // 2
            center_y = h - panel_height - 50
            
            # Linear velocity arrow (forward/backward)
            if abs(cmd['linear_x']) > 0.01:
                arrow_length = int(abs(cmd['linear_x']) * 100)
                arrow_color = (0, 255, 0) if cmd['linear_x'] > 0 else (0, 0, 255)
                end_y = center_y - arrow_length if cmd['linear_x'] > 0 else center_y + arrow_length
                cv2.arrowedLine(frame, (center_x, center_y), (center_x, end_y), 
                               arrow_color, 3, tipLength=0.3)
            
            # Angular velocity arc (left/right)
            if abs(cmd['angular_z']) > 0.01:
                arrow_length = int(abs(cmd['angular_z']) * 80)
                arrow_color = (255, 0, 255)
                end_x = center_x - arrow_length if cmd['angular_z'] > 0 else center_x + arrow_length
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, center_y), 
                               arrow_color, 3, tipLength=0.3)
                
                # Label
                label = "LEFT" if cmd['angular_z'] > 0 else "RIGHT"
                cv2.putText(frame, label, (end_x - 20, center_y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        
        return frame