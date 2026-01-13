"""
Owner Profile Manager - Simplified with Haar Cascades
Very fast, works with basic OpenCV installation
"""

import cv2
import numpy as np
import pickle
import os
from datetime import datetime

class OwnerProfileManager:
    def __init__(self, profile_path='config/owner_profile.pkl'):
        """
        Args:
            profile_path: Path to save/load owner profile
        """
        self.profile_path = profile_path
        self.owner_profile = None
        
        # Ensure config directory exists
        os.makedirs(os.path.dirname(profile_path), exist_ok=True)
        
        # Initialize Haar Cascade face detector (built into OpenCV)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Initialize face recognizer
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer_trained = False
    
    def _detect_faces(self, frame):
        """
        Detect faces using Haar Cascade (very fast, built-in)
        
        Returns:
            List of (x, y, w, h)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        return faces
    
    def create_profile(self, name="Owner"):
        """
        Create owner profile by capturing face from webcam
        
        Args:
            name: Owner's name
        
        Returns:
            bool: True if profile created successfully
        """
        print("\n" + "=" * 60)
        print("OWNER PROFILE CREATION - FAST MODE")
        print("=" * 60)
        print(f"\nCreating profile for: {name}")
        print("\nInstructions:")
        print("  1. Position your face in the camera frame")
        print("  2. Press SPACE to capture (need 5 different angles)")
        print("  3. Capture angles: Front, Left, Right, Up, Down")
        print("  4. System auto-captures 10 frames per angle")
        print("  5. Press ESC to cancel")
        print("\nTips:")
        print("  - Face the camera directly")
        print("  - Good lighting helps")
        print("  - Stay still while capturing each angle")
        print("=" * 60)
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        face_samples = []
        labels = []
        capture_labels = ["Front", "Left 30°", "Right 30°", "Up", "Down"]
        current_capture = 0
        frames_per_capture = 10  # Capture 10 frames per angle
        current_frame_count = 0
        
        print(f"\n📸 Angle {current_capture + 1}/5: {capture_labels[current_capture]}")
        print("   Press SPACE to start capturing...")
        
        capturing = False
        
        while True:  # Changed from: while current_capture < 5:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                cap.release()
                cv2.destroyAllWindows()
                return False
            
            # Break if all captures complete
            if current_capture >= 5:
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            faces = self._detect_faces(frame)
            
            # Auto-capture frames when SPACE is pressed
            if capturing and len(faces) > 0:
                (x, y, w, h) = faces[0]
                
                # Extract face region
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size > 0:
                    # Resize to standard size
                    face_roi = cv2.resize(face_roi, (200, 200))
                    # Convert to grayscale
                    face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    
                    face_samples.append(face_gray)
                    labels.append(1)  # Label 1 = owner
                    
                    current_frame_count += 1
                    
                    if current_frame_count >= frames_per_capture:
                        current_capture += 1
                        current_frame_count = 0
                        capturing = False
                        
                        print(f"Captured angle {current_capture}/5: {capture_labels[current_capture - 1]} ({frames_per_capture} frames)")
                        
                        if current_capture < 5:
                            print(f"📸 Angle {current_capture + 1}/5: {capture_labels[current_capture]}")
                            print("   Press SPACE to start capturing...")
                        else:
                            print("\nAll angles captured! Processing...")
                            break  # Exit the loop
            
            # Draw UI
            display_frame = frame.copy()
            h_frame, w_frame = display_frame.shape[:2]
            
            # Draw instruction panel
            cv2.rectangle(display_frame, (0, 0), (w_frame, 150), (0, 0, 0), -1)
            cv2.rectangle(display_frame, (0, 0), (w_frame, 150), (255, 255, 255), 2)
            
            cv2.putText(display_frame, f"Angle {current_capture + 1}/5: {capture_labels[current_capture]}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            if capturing:
                status = f"CAPTURING... {current_frame_count}/{frames_per_capture}"
                status_color = (0, 255, 255)
            else:
                status = "Press SPACE to start"
                status_color = (200, 200, 200)
            
            cv2.putText(display_frame, status, 
                       (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(display_frame, "ESC to cancel", 
                       (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Draw progress bar
            total_progress = (current_capture * frames_per_capture + current_frame_count) / (5 * frames_per_capture)
            bar_width = int(total_progress * (w_frame - 40))
            cv2.rectangle(display_frame, (20, 115), (w_frame - 20, 140), (50, 50, 50), -1)
            cv2.rectangle(display_frame, (20, 115), (20 + bar_width, 140), (0, 255, 0), -1)
            cv2.rectangle(display_frame, (20, 115), (w_frame - 20, 140), (255, 255, 255), 2)
            
            # Draw face detection boxes
            for (x, y, w, h) in faces:
                color = (0, 255, 0) if capturing else (255, 255, 0)
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(display_frame, "Face Detected", 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Show status at bottom
            if len(faces) == 0:
                cv2.putText(display_frame, "No face detected - adjust position", 
                           (10, h_frame - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(display_frame, "Face detected - ready!", 
                           (10, h_frame - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Owner Profile Creation', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 32:  # SPACE
                if len(faces) > 0 and not capturing:
                    capturing = True
                    print(f"Capturing {frames_per_capture} frames...")
                elif len(faces) == 0:
                    print("No face detected! Adjust position and try again.")
            
            elif key == 27:  # ESC
                print("\nProfile creation cancelled")
                cap.release()
                cv2.destroyAllWindows()
                return False
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Train recognizer
        if face_samples:
            print(f"\nTraining face recognizer with {len(face_samples)} samples...")
            self.face_recognizer.train(face_samples, np.array(labels))
            self.recognizer_trained = True
            
            # Create profile
            self.owner_profile = {
                'name': name,
                'num_samples': len(face_samples),
                'created_at': datetime.now().isoformat()
            }
            
            # Save both profile info and trained model
            self.save_profile()
            
            print(f"\nProfile created successfully!")
            print(f"   Name: {name}")
            print(f"   Samples: {len(face_samples)} frames")
            print(f"   Saved to: {self.profile_path}")
            
            return True
        else:
            print("\nNo faces captured")
            return False
    
    def save_profile(self):
        """Save profile and trained recognizer to disk"""
        if self.owner_profile is None:
            print("No profile to save")
            return False
        
        try:
            # Save profile metadata
            with open(self.profile_path, 'wb') as f:
                pickle.dump(self.owner_profile, f)
            
            # Save trained recognizer model
            model_path = self.profile_path.replace('.pkl', '_model.yml')
            self.face_recognizer.save(model_path)
            
            print(f"Profile saved to {self.profile_path}")
            print(f"Model saved to {model_path}")
            return True
        except Exception as e:
            print(f"Failed to save profile: {e}")
            return False
    
    def load_profile(self):
        """Load profile and trained recognizer from disk"""
        if not os.path.exists(self.profile_path):
            print(f"Profile not found at {self.profile_path}")
            return False
        
        try:
            # Load profile metadata
            with open(self.profile_path, 'rb') as f:
                self.owner_profile = pickle.load(f)
            
            # Load trained recognizer model
            model_path = self.profile_path.replace('.pkl', '_model.yml')
            if os.path.exists(model_path):
                self.face_recognizer.read(model_path)
                self.recognizer_trained = True
            else:
                print(f"Model file not found: {model_path}")
                return False
            
            print(f"   Profile loaded: {self.owner_profile['name']}")
            print(f"   Samples: {self.owner_profile['num_samples']}")
            print(f"   Created: {self.owner_profile['created_at']}")
            return True
        except Exception as e:
            print(f"Failed to load profile: {e}")
            return False
    
    def verify_owner(self, frame, confidence_threshold=70):
        """
        Verify if person in frame is the owner
        VERY FAST - uses Haar Cascade + LBPH
        
        Args:
            frame: BGR image from camera
            confidence_threshold: Lower is more confident (0-100)
                                 Typical values: 50-80
        
        Returns:
            (is_owner, confidence, face_location)
            is_owner: bool
            confidence: float (0-1, higher is better)
            face_location: (x1, y1, x2, y2) or None
        """
        if self.owner_profile is None or not self.recognizer_trained:
            return False, 0.0, None
        
        # Detect faces
        faces = self._detect_faces(frame)
        
        if len(faces) == 0:
            return False, 0.0, None
        
        # Get first face (closest/largest)
        (x, y, w, h) = faces[0]
        face_location = (x, y, x+w, y+h)
        
        # Extract and prepare face for recognition
        face_roi = frame[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            return False, 0.0, face_location
        
        # Resize and convert to grayscale
        face_roi = cv2.resize(face_roi, (200, 200))
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Predict
        label, confidence_score = self.face_recognizer.predict(face_gray)
        
        # LBPH confidence: lower is better (0 = perfect match)
        # Convert to 0-1 scale where 1 = confident match
        normalized_confidence = max(0.0, 1.0 - (confidence_score / 100.0))
        
        # Check if it's the owner (label 1) and confidence is good
        is_owner = (label == 1) and (confidence_score < confidence_threshold)
        
        return is_owner, normalized_confidence, face_location
    
    def get_profile_info(self):
        """Get profile information"""
        if self.owner_profile is None:
            return None
        
        return {
            'name': self.owner_profile['name'],
            'num_samples': self.owner_profile['num_samples'],
            'created_at': self.owner_profile['created_at']
        }
    
    def delete_profile(self):
        """Delete current profile"""
        if os.path.exists(self.profile_path):
            os.remove(self.profile_path)
            print(f"Profile deleted: {self.profile_path}")
        
        model_path = self.profile_path.replace('.pkl', '_model.yml')
        if os.path.exists(model_path):
            os.remove(model_path)
            print(f"Model deleted: {model_path}")
        
        self.owner_profile = None
        self.recognizer_trained = False