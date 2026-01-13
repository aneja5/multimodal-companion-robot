"""
Robot State Machine for distance-based movement
"""

from enum import Enum
from companion_robot.core.gesture_classifier import GestureCommand

class RobotMode(Enum):
    IDLE = "idle"
    MOVING_FORWARD = "moving_forward"
    FOLLOWING = "following"
    STOPPED = "stopped"
    TURNING_LEFT = "turning_left"
    TURNING_RIGHT = "turning_right"
    RETURNING_HOME = "returning_home"

class RobotStateMachine:
    def __init__(self):
        self.current_mode = RobotMode.IDLE
        self.previous_mode = RobotMode.IDLE
        self.target_distance = 0.0  # For distance-based movement
        self.mode_history = []
    
    def process_gesture(self, gesture):
        """
        Process gesture and update mode
        
        Returns:
            (new_mode, action_type, target_distance)
        """
        if gesture == GestureCommand.NONE:
            return self.current_mode, None, 0.0
        
        old_mode = self.current_mode
        action_type = None
        target_distance = 0.0
        
        # FOLLOW MODE (persistent - continues until STOP)
        if gesture == GestureCommand.FOLLOW:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.FOLLOWING
            action_type = "persistent"
            #print(f"Entering FOLLOW mode")
        
        # FORWARD MOVEMENTS (temporary)
        if gesture == GestureCommand.FORWARD_1M:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.MOVING_FORWARD
            target_distance = 1.0
            action_type = "temporary"
            #print(f"Moving forward 1m")
        
        elif gesture == GestureCommand.FORWARD_2M:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.MOVING_FORWARD
            target_distance = 2.0
            action_type = "temporary"
            #print(f"Moving forward 2m")
        
        elif gesture == GestureCommand.FORWARD_3M:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.MOVING_FORWARD
            target_distance = 3.0
            action_type = "temporary"
            #print(f"Moving forward 3m")
        
        elif gesture == GestureCommand.FORWARD_4M:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.MOVING_FORWARD
            target_distance = 4.0
            action_type = "temporary"
            #print(f"Moving forward 4m")
        
        elif gesture == GestureCommand.FORWARD_5M:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.MOVING_FORWARD
            target_distance = 5.0
            action_type = "temporary"
            #print(f"Moving forward 5m")
        
        # STOP (persistent)
        elif gesture == GestureCommand.STOP:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.STOPPED
            action_type = "persistent"
            #print(f"STOPPED")
        
        # TURNS (temporary)
        elif gesture == GestureCommand.TURN_LEFT:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.TURNING_LEFT
            action_type = "temporary"
            #print(f"Turning left 90°")
        
        elif gesture == GestureCommand.TURN_RIGHT:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.TURNING_RIGHT
            action_type = "temporary"
            #print(f"turning right 90°")
        
        # RETURN HOME (temporary)
        elif gesture == GestureCommand.RETURN_HOME:
            self.previous_mode = self.current_mode
            self.current_mode = RobotMode.RETURNING_HOME
            action_type = "temporary"
            #print(f"Returning to origin")
        
        # Log mode change
        if old_mode != self.current_mode:
            self.mode_history.append((old_mode, self.current_mode))
        
        return self.current_mode, action_type, target_distance
    
    def complete_temporary_action(self):
        """Complete temporary action and return to previous mode"""
        if self.current_mode in [RobotMode.MOVING_FORWARD, RobotMode.TURNING_LEFT, 
                                  RobotMode.TURNING_RIGHT, RobotMode.RETURNING_HOME]:
            old_mode = self.current_mode
            # Always return to IDLE after completing an action
            self.current_mode = RobotMode.IDLE
            # print(f"Completed {old_mode.value} → IDLE")
            return self.current_mode
        return self.current_mode
    
    def get_current_mode(self):
        """Get current robot mode"""
        return self.current_mode
    
    def reset(self):
        """Reset to IDLE"""
        self.current_mode = RobotMode.IDLE
        self.previous_mode = RobotMode.IDLE
        self.target_distance = 0.0
        self.mode_history.clear()