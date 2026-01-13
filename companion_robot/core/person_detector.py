"""
Person Detector using YOLOv8
Fast and accurate person detection for real-time use
"""

from ultralytics import YOLO
import cv2
import numpy as np
import time

class PersonDetector:
    def __init__(self, model_size='n', confidence_threshold=0.5):
        """
        Initialize YOLOv8 person detector
        
        Args:
            model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
                       'n' is fastest, 'x' is most accurate
            confidence_threshold: Minimum confidence for detection (0-1)
        """
        self.confidence_threshold = confidence_threshold
        self.model_size = model_size
        
        # Load YOLOv8 model
        model_name = f'yolov8{model_size}.pt'
        print(f"Loading YOLOv8 model: {model_name}...")
        self.model = YOLO(model_name)
        print(f"Model loaded successfully")
        
        # COCO dataset class names (person is class 0)
        self.person_class_id = 0
        
        # Performance tracking
        self.fps_history = []
        self.last_time = time.time()
    
    def detect(self, frame, visualize=False):
        """
        Detect people in frame
        
        Args:
            frame: BGR image from camera
            visualize: If True, draw bounding boxes on frame
        
        Returns:
            detections: List of dicts with keys:
                       - bbox: (x1, y1, x2, y2)
                       - confidence: float (0-1)
                       - class_id: int (always 0 for person)
            fps: Current FPS
            frame: Frame with visualizations (if visualize=True)
        """
        # Run inference
        results = self.model(frame, verbose=False, classes=[self.person_class_id])
        
        # Extract detections
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                # Filter by confidence
                if confidence >= self.confidence_threshold:
                    detections.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'confidence': confidence,
                        'class_id': class_id
                    })
        
        # Calculate FPS
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time) if (current_time - self.last_time) > 0 else 0
        self.last_time = current_time
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)
        
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0
        
        # Visualize if requested
        if visualize:
            frame = self.draw_detections(frame, detections, avg_fps)
        
        return detections, avg_fps, frame
    
    def draw_detections(self, frame, detections, fps=0):
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: BGR image
            detections: List of detection dicts
            fps: Current FPS
        
        Returns:
            frame: Frame with drawn boxes
        """
        h, w = frame.shape[:2]
        
        # Draw FPS counter
        cv2.rectangle(frame, (0, 0), (200, 40), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {fps:.1f}", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw detection count
        cv2.putText(frame, f"People: {len(detections)}", 
                   (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw each detection
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['bbox']
            confidence = det['confidence']
            
            # Color based on confidence (green=high, yellow=medium, red=low)
            if confidence > 0.8:
                color = (0, 255, 0)  # Green
            elif confidence > 0.6:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 165, 255)  # Orange
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label = f"Person {i+1}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_size[0] + 10, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, 
                       (x1 + 5, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            # Draw person number in center of box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 20, color, -1)
            cv2.putText(frame, str(i+1), 
                       (center_x - 8, center_y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        
        return frame
    
    def get_largest_detection(self, detections):
        """
        Get the largest detection (closest person)
        
        Args:
            detections: List of detection dicts
        
        Returns:
            detection dict or None
        """
        if not detections:
            return None
        
        # Calculate area for each detection
        largest = max(detections, key=lambda d: 
                     (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]))
        
        return largest
    
    def get_detection_by_position(self, detections, target_x, target_y):
        """
        Get detection closest to target position
        
        Args:
            detections: List of detection dicts
            target_x, target_y: Target position in frame
        
        Returns:
            detection dict or None
        """
        if not detections:
            return None
        
        def distance_to_target(det):
            x1, y1, x2, y2 = det['bbox']
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            return np.sqrt((center_x - target_x)**2 + (center_y - target_y)**2)
        
        closest = min(detections, key=distance_to_target)
        return closest
    
    def estimate_distance(self, bbox, reference_height=1.7, focal_length=600):
        """
        Rough distance estimation based on bounding box height
        
        Args:
            bbox: (x1, y1, x2, y2)
            reference_height: Assumed person height in meters
            focal_length: Camera focal length in pixels (approximate)
        
        Returns:
            distance in meters (rough estimate)
        """
        x1, y1, x2, y2 = bbox
        box_height = y2 - y1
        
        if box_height == 0:
            return float('inf')
        
        # Simple distance formula
        distance = (reference_height * focal_length) / box_height
        
        return distance
    
    def update_confidence_threshold(self, threshold):
        """Update confidence threshold"""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        print(f"Confidence threshold updated: {self.confidence_threshold:.2f}")
    
    def get_stats(self):
        """Get detector statistics"""
        return {
            'model_size': self.model_size,
            'confidence_threshold': self.confidence_threshold,
            'avg_fps': np.mean(self.fps_history) if self.fps_history else 0
        }