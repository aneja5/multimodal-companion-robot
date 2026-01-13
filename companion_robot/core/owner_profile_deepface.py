"""
Owner Profile Manager - DeepFace Version
Uses deep learning for highly accurate face recognition
Runs on GPU for fast inference
"""

import cv2
import numpy as np
import pickle
import os
from datetime import datetime
from deepface import DeepFace

class OwnerProfileManager:
    def __init__(self, profile_path='config/owner_profile_deepface.pkl'):
        """
        Args:
            profile_path: Path to save/load owner profile
        """
        self.profile_path = profile_path
        self.owner_profile = None
        self.owner_embedding = None
        
        # Ensure config directory exists
        os.makedirs(os.path.dirname(profile_path), exist_ok=True)
        
        # DeepFace model
        # Using VGG-Face: More stable, works well on CPU/GPU
        # Facenet512 has TensorFlow JIT issues on some systems
        self.model_name = "VGG-Face"  # Changed from Facenet512
        
        # Face detection backend
        self.detector_backend = "opencv"  # Fast and reliable
        
        print(f"Using DeepFace model: {self.model_name}")
    
    def create_profile(self, name="Owner", num_samples=5):
        """
        Create owner profile by capturing face from webcam
        
        Args:
            name: Owner's name
            num_samples: Number of face samples to capture
        
        Returns:
            bool: True if profile created successfully
        """
        print("\n" + "=" * 60)
        print("OWNER PROFILE CREATION - DEEPFACE")
        print("=" * 60)
        print(f"\nCreating profile for: {name}")
        print(f"\nWill capture {num_samples} face samples")
        print("\nInstructions:")
        print("  1. Position your face in the camera frame")
        print("  2. Press SPACE to capture each sample")
        print("  3. Vary your angles slightly between captures")
        print("  4. Press ESC to cancel")
        print("=" * 60)
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        face_samples = []
        current_capture = 0
        
        print(f"\nSample {current_capture + 1}/{num_samples}")
        print("   Press SPACE to capture...")
        
        while current_capture < num_samples:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                cap.release()
                cv2.destroyAllWindows()
                return False
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()
            h, w = display_frame.shape[:2]
            
            # Try to detect face
            try:
                # Detect face using DeepFace
                face_objs = DeepFace.extract_faces(
                    frame,
                    detector_backend=self.detector_backend,
                    enforce_detection=False
                )
                
                face_detected = len(face_objs) > 0 and face_objs[0]['confidence'] > 0.9
                
                if face_detected:
                    # Draw face region
                    face_region = face_objs[0]['facial_area']
                    x, y, w_face, h_face = face_region['x'], face_region['y'], face_region['w'], face_region['h']
                    cv2.rectangle(display_frame, (x, y), (x+w_face, y+h_face), (0, 255, 0), 2)
                    cv2.putText(display_frame, "Face Detected - Press SPACE", 
                               (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            except:
                face_detected = False
            
            # Draw UI
            cv2.rectangle(display_frame, (0, 0), (w, 100), (0, 0, 0), -1)
            cv2.rectangle(display_frame, (0, 0), (w, 100), (255, 255, 255), 2)
            
            cv2.putText(display_frame, f"Sample {current_capture + 1}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            if face_detected:
                status = "Ready - Press SPACE"
                status_color = (0, 255, 0)
            else:
                status = "No face detected"
                status_color = (0, 0, 255)
            
            cv2.putText(display_frame, status, 
                       (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            # Progress bar
            progress = current_capture / num_samples
            bar_width = int(progress * (w - 40))
            cv2.rectangle(display_frame, (20, h - 40), (w - 20, h - 20), (50, 50, 50), -1)
            cv2.rectangle(display_frame, (20, h - 40), (20 + bar_width, h - 20), (0, 255, 0), -1)
            cv2.rectangle(display_frame, (20, h - 40), (w - 20, h - 20), (255, 255, 255), 2)
            
            cv2.imshow('Owner Profile Creation - DeepFace', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 32:  # SPACE
                if face_detected:
                    # Capture the frame
                    face_samples.append(frame.copy())
                    current_capture += 1
                    print(f"Captured sample {current_capture}/{num_samples}")
                    
                    if current_capture < num_samples:
                        print(f"\nSample {current_capture + 1}/{num_samples}")
                        print("   Vary your angle slightly and press SPACE...")
                else:
                    print("No face detected! Adjust position and try again.")
            
            elif key == 27:  # ESC
                print("\nProfile creation cancelled")
                cap.release()
                cv2.destroyAllWindows()
                return False
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Generate face embeddings for all samples
        if face_samples:
            print(f"\nGenerating face embeddings with {self.model_name}...")
            embeddings = []
            
            for i, sample in enumerate(face_samples):
                try:
                    # Generate embedding
                    result = DeepFace.represent(
                        sample,
                        model_name=self.model_name,
                        detector_backend=self.detector_backend,
                        enforce_detection=False
                    )
                    
                    if result:
                        embeddings.append(result[0]['embedding'])
                        print(f"  Sample {i+1}/{len(face_samples)} processed")
                except Exception as e:
                    print(f"  Sample {i+1} failed: {e}")
            
            if embeddings:
                # Average the embeddings for robust matching
                self.owner_embedding = np.mean(embeddings, axis=0)
                
                # Create profile
                self.owner_profile = {
                    'name': name,
                    'num_samples': len(embeddings),
                    'model': self.model_name,
                    'created_at': datetime.now().isoformat()
                }
                
                # Save profile
                self.save_profile()
                
                print(f"\nProfile created successfully!")
                print(f"   Name: {name}")
                print(f"   Samples: {len(embeddings)}")
                print(f"   Model: {self.model_name}")
                print(f"   Saved to: {self.profile_path}")
                
                return True
            else:
                print("\nFailed to generate embeddings")
                return False
        else:
            print("\nNo faces captured")
            return False
    
    def save_profile(self):
        """Save profile and embeddings to disk"""
        if self.owner_profile is None or self.owner_embedding is None:
            print("No profile to save")
            return False
        
        try:
            data = {
                'profile': self.owner_profile,
                'embedding': self.owner_embedding
            }
            
            with open(self.profile_path, 'wb') as f:
                pickle.dump(data, f)
            
            print(f"Profile saved to {self.profile_path}")
            return True
        except Exception as e:
            print(f"Failed to save profile: {e}")
            return False
    
    def load_profile(self):
        """Load profile and embeddings from disk"""
        if not os.path.exists(self.profile_path):
            print(f"Profile not found at {self.profile_path}")
            return False
        
        try:
            with open(self.profile_path, 'rb') as f:
                data = pickle.load(f)
            
            self.owner_profile = data['profile']
            self.owner_embedding = data['embedding']
            
            print(f"   Profile loaded: {self.owner_profile['name']}")
            print(f"   Model: {self.owner_profile['model']}")
            print(f"   Samples: {self.owner_profile['num_samples']}")
            print(f"   Created: {self.owner_profile['created_at']}")
            return True
        except Exception as e:
            print(f"  Failed to load profile: {e}")
            return False
    
    def verify_owner(self, frame, distance_threshold=0.4):
        """
        Verify if person in frame is the owner using DeepFace
        
        Args:
            frame: BGR image from camera
            distance_threshold: Maximum distance for match
                               VGG-Face: 0.3-0.5 (lower = stricter)
        
        Returns:
            (is_owner, confidence, face_location)
        """
        if self.owner_profile is None or self.owner_embedding is None:
            return False, 0.0, None
        
        try:
            # Extract face and generate embedding
            result = DeepFace.represent(
                frame,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False
            )
            
            if not result:
                return False, 0.0, None
            
            # Get face region
            face_data = result[0]
            face_region = face_data['facial_area']
            face_embedding = np.array(face_data['embedding'])
            
            # Calculate cosine distance to owner embedding
            distance = self._cosine_distance(self.owner_embedding, face_embedding)
            
            # Convert distance to confidence (0 = perfect match, 1 = no match)
            confidence = max(0.0, 1.0 - distance)
            
            # Check if it's a match
            is_owner = distance < distance_threshold
            
            # Face location
            x, y, w, h = face_region['x'], face_region['y'], face_region['w'], face_region['h']
            face_location = (x, y, x+w, y+h)
            
            return is_owner, confidence, face_location
        
        except Exception as e:
            # No face detected or other error
            return False, 0.0, None
    
    def _cosine_distance(self, emb1, emb2):
        """Calculate cosine distance between embeddings"""
        # Normalize embeddings
        emb1_norm = emb1 / np.linalg.norm(emb1)
        emb2_norm = emb2 / np.linalg.norm(emb2)
        
        # Cosine similarity
        similarity = np.dot(emb1_norm, emb2_norm)
        
        # Convert to distance (0 = identical, 1 = opposite)
        distance = 1 - similarity
        
        return distance
    
    def get_profile_info(self):
        """Get profile information"""
        if self.owner_profile is None:
            return None
        
        return {
            'name': self.owner_profile['name'],
            'model': self.owner_profile['model'],
            'num_samples': self.owner_profile['num_samples'],
            'created_at': self.owner_profile['created_at']
        }
    
    def delete_profile(self):
        """Delete current profile"""
        if os.path.exists(self.profile_path):
            os.remove(self.profile_path)
            print(f"  Profile deleted: {self.profile_path}")
        
        self.owner_profile = None
        self.owner_embedding = None