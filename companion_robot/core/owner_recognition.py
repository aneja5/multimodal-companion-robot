"""
Owner Recognition System with Persistent Tracking
Combines person detection with face recognition and assigns persistent track ID
OPTIMIZED: Fast tracking mode that skips facial recognition after owner is locked
"""

import cv2
import numpy as np
from core.person_detector import PersonDetector
from companion_robot.core.owner_profile_deepface import OwnerProfileManager

class PersonTracker:
    """Simple tracker to maintain consistent IDs across frames"""
    def __init__(self, max_distance=100, max_frames_lost=30):
        self.tracks = {}  # track_id -> {'bbox': (x,y,w,h), 'frames_lost': int, 'is_owner': bool}
        self.next_id = 0
        self.max_distance = max_distance
        self.max_frames_lost = max_frames_lost
    
    def update(self, detections, owner_bbox=None):
        """
        Update tracks with new detections
        
        Args:
            detections: List of detection dicts with 'bbox' key
            owner_bbox: If provided, this bbox will be marked as owner
        
        Returns:
            tracked_detections: List of dicts with added 'track_id' and 'is_owner' keys
        """
        if not detections:
            # Increment frames_lost for all tracks
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id]['frames_lost'] += 1
                if self.tracks[track_id]['frames_lost'] > self.max_frames_lost:
                    del self.tracks[track_id]
            return []
        
        tracked_detections = []
        used_track_ids = set()
        
        # Match detections to existing tracks
        for detection in detections:
            bbox = detection['bbox']
            best_match_id = None
            best_match_distance = float('inf')
            
            # Find closest existing track
            for track_id, track in self.tracks.items():
                if track_id in used_track_ids:
                    continue
                
                distance = self._bbox_distance(bbox, track['bbox'])
                if distance < self.max_distance and distance < best_match_distance:
                    best_match_distance = distance
                    best_match_id = track_id
            
            # Assign track ID
            if best_match_id is not None:
                track_id = best_match_id
                self.tracks[track_id]['bbox'] = bbox
                self.tracks[track_id]['frames_lost'] = 0
            else:
                # New track
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    'bbox': bbox,
                    'frames_lost': 0,
                    'is_owner': False
                }
            
            used_track_ids.add(track_id)
            
            # Check if this is the owner
            is_owner = False
            if owner_bbox is not None:
                # If this detection matches owner_bbox
                if self._bbox_iou(bbox, owner_bbox) > 0.5:
                    is_owner = True
                    self.tracks[track_id]['is_owner'] = True
            else:
                # Use stored owner status
                is_owner = self.tracks[track_id].get('is_owner', False)
            
            tracked_detections.append({
                **detection,
                'track_id': track_id,
                'is_owner': is_owner
            })
        
        # Remove lost tracks
        for track_id in list(self.tracks.keys()):
            if track_id not in used_track_ids:
                self.tracks[track_id]['frames_lost'] += 1
                if self.tracks[track_id]['frames_lost'] > self.max_frames_lost:
                    del self.tracks[track_id]
        
        return tracked_detections
    
    def _bbox_distance(self, bbox1, bbox2):
        """Calculate center distance between two bboxes"""
        x1, y1, x2, y2 = bbox1
        cx1, cy1 = (x1 + x2) / 2, (y1 + y2) / 2
        
        x1, y1, x2, y2 = bbox2
        cx2, cy2 = (x1 + x2) / 2, (y1 + y2) / 2
        
        return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    
    def _bbox_iou(self, bbox1, bbox2):
        """Calculate IoU between two bboxes"""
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
    
    def get_owner_track_id(self):
        """Get the track ID marked as owner"""
        for track_id, track in self.tracks.items():
            if track.get('is_owner', False):
                return track_id
        return None
    
    def reset(self):
        """Reset all tracks"""
        self.tracks.clear()
        self.next_id = 0


class OwnerRecognition:
    def __init__(self, profile_path='onfig/owner_profile_deepface.pkl'):
        """
        Initialize owner recognition system with tracking
        
        Args:
            profile_path: Path to owner profile
        """
        # Initialize components
        print("Initializing Owner Recognition System with Tracking...")
        
        # Person detector
        self.person_detector = PersonDetector(model_size='n', confidence_threshold=0.5)
        print("Person detector ready")
        
        # Face recognition
        self.profile_manager = OwnerProfileManager(profile_path=profile_path)
        if not self.profile_manager.load_profile():
            raise ValueError("Owner profile not found! Create one first with create_owner_profile.py")
        print("Owner profile loaded")
        
        # Tracker
        self.tracker = PersonTracker(max_distance=100, max_frames_lost=30)
        print("Tracker initialized")
        
        # State
        self.owner_locked = False
        self.owner_track_id = None
        self.frames_since_face_check = 0
        self.face_check_interval = 10  # Check face every 10 frames when locked
        
        print("Owner Recognition System ready")
    
    def process_frame(self, frame):
        """
        Process frame to detect, identify, and track owner
        WITH facial recognition (use when owner not locked)
        
        Args:
            frame: BGR image from camera
        
        Returns:
            owner_info: dict with keys:
                - locked: bool (owner track locked)
                - track_id: int or None
                - bbox: (x1, y1, x2, y2) or None
                - confidence: float (0-1)
                - distance_estimate: float (meters)
            tracked_people: list of all tracked person detections
            fps: current FPS
        """
        # Detect all people
        person_detections, fps, _ = self.person_detector.detect(frame, visualize=False)
        
        owner_bbox_for_tracker = None
        face_confidence = 0.0
        
        # ONLY run facial recognition if owner is NOT locked
        # Once locked, ignore all other people
        if not self.owner_locked:
            # Check each detected person for owner face
            for detection in person_detections:
                bbox = detection['bbox']
                
                # Verify if this person is the owner using face recognition
                is_owner, face_confidence, face_location = self.profile_manager.verify_owner(
                    frame, 
                    distance_threshold=0.4
                )
                
                if is_owner:
                    # Owner found! Lock this person
                    owner_bbox_for_tracker = bbox
                    print(f"OWNER LOCKED! Face confidence: {face_confidence:.2f}")
                    break
        
        # If owner is locked, NO facial recognition runs
        # Just use the existing tracking
        
        # Update tracker with detections
        tracked_people = self.tracker.update(person_detections, owner_bbox_for_tracker)
        
        # Check if owner is now locked
        if not self.owner_locked:
            self.owner_track_id = self.tracker.get_owner_track_id()
            if self.owner_track_id is not None:
                self.owner_locked = True
        
        # Build owner info
        owner_info = {
            'locked': self.owner_locked,
            'track_id': self.owner_track_id,
            'bbox': None,
            'confidence': face_confidence,
            'distance_estimate': 0.0
        }
        
        # Find owner in tracked people
        if self.owner_locked and self.owner_track_id is not None:
            for person in tracked_people:
                if person['track_id'] == self.owner_track_id:
                    owner_info['bbox'] = person['bbox']
                    owner_info['distance_estimate'] = self.person_detector.estimate_distance(person['bbox'])
                    break
            
            # If owner track lost for too long, unlock
            if owner_info['bbox'] is None:
                owner_track = self.tracker.tracks.get(self.owner_track_id)
                if owner_track and owner_track['frames_lost'] > 20:
                    print("Owner track lost, unlocking...")
                    self.owner_locked = False
                    self.owner_track_id = None
        
        return owner_info, tracked_people, fps
    
    def process_frame_fast(self, frame):
        """
        FAST MODE: Process frame WITHOUT facial recognition
        Only person detection and tracking (much faster!)
        Use this when owner is already locked
        
        Args:
            frame: BGR image from camera
        
        Returns:
            owner_info, tracked_people, fps (same as process_frame)
        """
        # Detect all people (fast with YOLO)
        person_detections, fps, _ = self.person_detector.detect(frame, visualize=False)
        
        # Update tracker (no facial recognition needed)
        tracked_people = self.tracker.update(person_detections, owner_bbox=None)
        owner_info = {
            'locked': self.owner_locked,
            'track_id': self.owner_track_id,
            'bbox': None,
            'confidence': 0.0,
            'distance_estimate': 0.0
        }
        
        # Find owner in tracked people
        if self.owner_locked and self.owner_track_id is not None:
            for person in tracked_people:
                if person['track_id'] == self.owner_track_id:
                    owner_info['bbox'] = person['bbox']
                    owner_info['distance_estimate'] = self.person_detector.estimate_distance(person['bbox'])
                    owner_info['confidence'] = 1.0  # Tracking confidence
                    break
            
            # If owner track lost for too long, unlock
            if owner_info['bbox'] is None:
                owner_track = self.tracker.tracks.get(self.owner_track_id)
                if owner_track and owner_track['frames_lost'] > 20:
                    self.owner_locked = False
                    self.owner_track_id = None
        
        return owner_info, tracked_people, fps
    
    def get_owner_roi(self):
        """
        Get owner's region of interest for gesture detection
        
        Returns:
            roi: (x1, y1, x2, y2) or None
        """
        if self.owner_locked and self.owner_track_id is not None:
            owner_track = self.tracker.tracks.get(self.owner_track_id)
            if owner_track and owner_track['frames_lost'] == 0:
                return owner_track['bbox']
        return None
    
    def draw_detections(self, frame, owner_info, tracked_people):
        """
        Draw all detections on frame with track IDs
        
        Args:
            frame: BGR image
            owner_info: Owner information dict
            tracked_people: List of tracked person detections
        
        Returns:
            frame: Frame with visualizations
        """
        # Draw all people with track IDs
        for person in tracked_people:
            x1, y1, x2, y2 = person['bbox']
            track_id = person['track_id']
            is_owner = person.get('is_owner', False)
            
            if is_owner:
                # GREEN for owner
                color = (0, 255, 0)
                label = f"OWNER (ID:{track_id})"
                thickness = 4
            else:
                # GRAY for others
                color = (100, 100, 100)
                label = f"Person (ID:{track_id})"
                thickness = 2
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_size[0] + 10, y1), color, -1)
            cv2.putText(frame, label, 
                       (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw track ID in center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 25, color, -1)
            cv2.putText(frame, str(track_id), 
                       (center_x - 10, center_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Draw owner-specific info
        if owner_info['locked'] and owner_info['bbox'] is not None:
            x1, y1, x2, y2 = owner_info['bbox']
            
            # Distance
            distance = owner_info['distance_estimate']
            cv2.putText(frame, f"{distance:.1f}m", 
                       (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Lock indicator
            cv2.putText(frame, "LOCKED", 
                       (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return frame
    
    def reset(self):
        """Reset tracking state"""
        self.owner_locked = False
        self.owner_track_id = None
        self.tracker.reset()
        self.frames_since_face_check = 0
        print("Owner recognition reset")