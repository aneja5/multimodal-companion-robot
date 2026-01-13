"""
Gesture Classifier using MediaPipe Hands
Detects gestures for distance-based movement and control
"""

import numpy as np
from enum import Enum

class GestureCommand(Enum):
    FOLLOW = "follow"              # ✌️ Peace sign
    FORWARD_1M = "forward_1m"      # ☝️ 1 finger
    FORWARD_2M = "forward_2m"      # (not used - conflicts with FOLLOW)
    FORWARD_3M = "forward_3m"      # 🤟 3 fingers
    FORWARD_4M = "forward_4m"      # 🖖 4 fingers
    FORWARD_5M = "forward_5m"      # ✋ 5 fingers (all)
    TURN_LEFT = "turn_left"        # 👍 Thumb left
    TURN_RIGHT = "turn_right"      # 👍 Thumb right
    STOP = "stop"                  # ✊ Fist
    RETURN_HOME = "return_home"    # 👌 OK sign
    NONE = "none"

class GestureClassifier:
    def __init__(self):
        self.gesture_names = {
            GestureCommand.FOLLOW: "FOLLOW MODE ✌️",
            GestureCommand.FORWARD_1M: "FORWARD 1m ☝️",
            GestureCommand.FORWARD_3M: "FORWARD 3m 🤟",
            GestureCommand.FORWARD_4M: "FORWARD 4m 🖖",
            GestureCommand.FORWARD_5M: "FORWARD 5m ✋",
            GestureCommand.TURN_LEFT: "TURN LEFT 👈",
            GestureCommand.TURN_RIGHT: "TURN RIGHT 👉",
            GestureCommand.STOP: "STOP ✊",
            GestureCommand.RETURN_HOME: "RETURN HOME 👌",
            GestureCommand.NONE: "NO GESTURE"
        }
    
    def classify_with_intent(self, hand_landmarks):
        """
        Classify gesture only if hand position shows deliberate intent
        """
        if hand_landmarks is None:
            return GestureCommand.NONE
        
        # Extract landmark coordinates
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        landmarks = np.array(landmarks)
        
        wrist = landmarks[0]
        
        # INTENTIONALITY CHECKS
        # 1. Hand must be in upper 60% of frame
        if wrist[1] > 0.6:
            return GestureCommand.NONE
        
        # 2. Hand must be relatively centered
        if wrist[0] < 0.2 or wrist[0] > 0.8:
            return GestureCommand.NONE
        
        # 3. Hand must be reasonably visible
        if wrist[2] > 0.1:
            return GestureCommand.NONE
        
        # Passed intentionality checks - classify
        return self.classify(hand_landmarks)
    
    def classify(self, hand_landmarks):
        """
        Classify gesture from MediaPipe hand landmarks
        """
        if hand_landmarks is None:
            return GestureCommand.NONE
        
        # Extract landmarks
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        landmarks = np.array(landmarks)
        
        # Key points
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        index_tip = landmarks[8]
        index_mcp = landmarks[5]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        
        # Check which fingers are extended
        fingers_extended = self._get_extended_fingers(landmarks)
        extended_count = sum(fingers_extended)
        
        # STOP: Fist (no fingers extended)
        if extended_count == 0:
            # Check thumb direction
            thumb_direction = self._get_thumb_direction(thumb_tip, thumb_ip, wrist)
            
            if thumb_direction == "left":
                return GestureCommand.TURN_LEFT
            elif thumb_direction == "right":
                return GestureCommand.TURN_RIGHT
            else:
                # Pure fist - STOP
                return GestureCommand.STOP
        
        # RETURN HOME: OK sign (thumb and index forming circle)
        if self._is_ok_sign(landmarks):
            return GestureCommand.RETURN_HOME
        
        # FORWARD COMMANDS: Based on number of fingers
        if extended_count == 1 and fingers_extended[0]:  # Index only
            return GestureCommand.FORWARD_1M
        
        elif extended_count == 2 and fingers_extended[0] and fingers_extended[1]:  # Index + Middle
            # Peace sign = FOLLOW mode
            return GestureCommand.FOLLOW
        
        elif extended_count == 3 and fingers_extended[0] and fingers_extended[1] and fingers_extended[2]:
            return GestureCommand.FORWARD_3M
        
        elif extended_count == 4:  # All four fingers
            return GestureCommand.FORWARD_4M
        
        elif extended_count == 5:  # Would need thumb extended too - not in our current detection
            # For now, use all 4 fingers + relaxed thumb as 5
            return GestureCommand.FORWARD_5M
        
        return GestureCommand.NONE
    
    def _is_ok_sign(self, landmarks):
        """
        Detect OK sign (thumb tip touching index tip)
        """
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        
        # Calculate distance between thumb and index fingertips
        distance = np.linalg.norm(thumb_tip[:2] - index_tip[:2])
        
        # If tips are close together, it's an OK sign
        return distance < 0.05  # Threshold for "touching"
    
    def _get_extended_fingers(self, landmarks):
        """
        Check which fingers are extended (thumb excluded)
        Returns: [index, middle, ring, pinky] boolean array
        """
        wrist = landmarks[0]
        fingers = []
        
        finger_indices = [
            (8, 5),   # Index
            (12, 9),  # Middle
            (16, 13), # Ring
            (20, 17)  # Pinky
        ]
        
        for tip_idx, mcp_idx in finger_indices:
            tip = landmarks[tip_idx]
            mcp = landmarks[mcp_idx]
            
            tip_dist = np.linalg.norm(tip[:2] - wrist[:2])
            mcp_dist = np.linalg.norm(mcp[:2] - wrist[:2])
            
            is_extended = tip_dist > mcp_dist * 1.2
            fingers.append(is_extended)
        
        return fingers
    
    def _get_thumb_direction(self, thumb_tip, thumb_ip, wrist):
        """Determine thumb direction"""
        dx = thumb_tip[0] - wrist[0]
        dy = thumb_tip[1] - wrist[1]
        angle = np.arctan2(dy, dx)
        
        # Left: 2.0 to 3.5 radians
        if 2.0 < angle < 3.5 or angle < -2.5:
            return "left"
        # Right: -1.5 to 1.5 radians
        elif -1.5 < angle < 1.5:
            return "right"
        
        return "none"
    
    def get_gesture_name(self, gesture):
        """Get friendly name for gesture"""
        return self.gesture_names.get(gesture, "UNKNOWN")