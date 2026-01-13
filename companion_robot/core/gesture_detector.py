"""
Gesture Detector with MediaPipe integration and stability filtering
"""

import cv2
import mediapipe as mp
from collections import deque
from .gesture_classifier import GestureClassifier, GestureCommand

class GestureDetector:
    def __init__(self, stability_frames=5, hold_frames=30, cooldown_frames=45):
        """
        Args:
            stability_frames: Number of consecutive frames for initial detection (5 = 0.17s at 30fps)
            hold_frames: Frames gesture must be held for confirmation (30 = 1s at 30fps)
            cooldown_frames: Frames to wait before detecting next gesture (45 = 1.5s at 30fps)
        """
        # MediaPipe Hands setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Only detect one hand for simplicity
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Gesture classifier
        self.classifier = GestureClassifier()
        
        # Stability filtering
        self.stability_frames = stability_frames
        self.gesture_history = deque(maxlen=stability_frames)
        
        # Hold requirement (prevents accidental detections)
        self.hold_frames = hold_frames
        self.current_hold_gesture = GestureCommand.NONE
        self.hold_counter = 0
        
        # Cooldown to prevent rapid repeated commands
        self.cooldown_frames = cooldown_frames
        self.cooldown_counter = 0
        
        # Last confirmed gesture
        self.last_confirmed_gesture = GestureCommand.NONE
    
    def detect(self, frame, roi=None):
        """
        Detect gesture in frame or ROI with hold requirement
        
        Args:
            frame: BGR image from camera
            roi: Optional [x1, y1, x2, y2] region of interest
        
        Returns:
            (gesture, confidence, hand_landmarks)
            gesture: GestureCommand enum (only confirmed after hold)
            confidence: float 0-1 (hold progress: 0=not held, 1=confirmed)
            hand_landmarks: MediaPipe hand landmarks (for visualization)
        """
        # Extract ROI if provided
        if roi is not None:
            x1, y1, x2, y2 = roi
            x1, y1, x2, y2 = max(0, x1), max(0, y1), x2, y2
            detection_frame = frame[y1:y2, x1:x2]
        else:
            detection_frame = frame
        
        if detection_frame.size == 0:
            return GestureCommand.NONE, 0.0, None
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.hands.process(rgb_frame)
        
        # No hand detected
        if not results.multi_hand_landmarks:
            self.gesture_history.append(GestureCommand.NONE)
            self.hold_counter = 0
            self.current_hold_gesture = GestureCommand.NONE
            return GestureCommand.NONE, 0.0, None
        
        # Get first hand (we only track one)
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Classify gesture with intentionality check
        current_gesture = self.classifier.classify_with_intent(hand_landmarks)
        
        # Add to history for stability check
        self.gesture_history.append(current_gesture)
        
        # Need full history before checking stability
        if len(self.gesture_history) < self.stability_frames:
            return GestureCommand.NONE, 0.0, hand_landmarks
        
        # Check if gesture is stable (all recent frames have same gesture)
        if all(g == current_gesture for g in self.gesture_history):
            stable_gesture = current_gesture
        else:
            stable_gesture = GestureCommand.NONE
        
        # Hold counter logic
        if stable_gesture != GestureCommand.NONE and stable_gesture == self.current_hold_gesture:
            # Same stable gesture continues - increment hold
            self.hold_counter += 1
        else:
            # New gesture or lost gesture - reset hold
            self.current_hold_gesture = stable_gesture
            self.hold_counter = 0
        
        # Calculate hold progress (0.0 to 1.0)
        hold_progress = min(1.0, self.hold_counter / self.hold_frames) if self.hold_counter > 0 else 0.0
        
        # Gesture confirmed only if held long enough
        if self.hold_counter >= self.hold_frames:
            # Check if still in cooldown
            if self.cooldown_counter > 0:
                self.cooldown_counter -= 1
                return self.last_confirmed_gesture, hold_progress, hand_landmarks
            
            # NEW GESTURE CONFIRMED!
            if stable_gesture != GestureCommand.NONE:
                self.last_confirmed_gesture = stable_gesture
                self.cooldown_counter = self.cooldown_frames
                self.hold_counter = 0  # Reset for next gesture
                return stable_gesture, 1.0, hand_landmarks
        
        # Decrement cooldown if active
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
        
        # Return current progress (not confirmed yet)
        return GestureCommand.NONE, hold_progress, hand_landmarks
    
    def draw_hand(self, frame, hand_landmarks, roi=None):
        """
        Draw hand skeleton on frame
        
        Args:
            frame: BGR image
            hand_landmarks: MediaPipe hand landmarks
            roi: Optional [x1, y1, x2, y2] if landmarks are in ROI coordinates
        """
        if hand_landmarks is None:
            return frame
        
        # If ROI provided, draw on ROI portion
        if roi is not None:
            x1, y1, x2, y2 = roi
            roi_frame = frame[y1:y2, x1:x2]
            self.mp_draw.draw_landmarks(
                roi_frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
        else:
            self.mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
        
        return frame
    
    def reset(self):
        """Reset detector state"""
        self.gesture_history.clear()
        self.hold_counter = 0
        self.current_hold_gesture = GestureCommand.NONE
        self.cooldown_counter = 0
        self.last_confirmed_gesture = GestureCommand.NONE
    
    def release(self):
        """Release resources"""
        self.hands.close()