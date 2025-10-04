import cv2
import numpy as np
import mediapipe as mp

class LivenessDetector:
    """
    Detects liveness using blink detection and face analysis
    """
    
    def __init__(self, blink_threshold=0.2, min_blinks=2, quality_threshold=0.55):
        """
        Initialize liveness detector
        
        Args:
            blink_threshold: Eye aspect ratio threshold for blink detection
            min_blinks: Minimum number of blinks required
            quality_threshold: Minimum average quality score required
        """
        self.blink_threshold = blink_threshold
        self.min_blinks = min_blinks
        self.quality_threshold = quality_threshold
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmark indices for MediaPipe Face Mesh
        self.LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        
        self.blink_counter = 0
        self.blink_detected = False
        self.previous_ear = None
    
    def calculate_eye_aspect_ratio(self, eye_landmarks):
        """
        Calculate Eye Aspect Ratio (EAR) for blink detection
        
        Args:
            eye_landmarks: List of eye landmark coordinates
        
        Returns:
            float: Eye aspect ratio
        """
        # Compute vertical distances
        vertical_1 = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
        vertical_2 = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
        
        # Compute horizontal distance
        horizontal = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
        
        # Calculate EAR
        if horizontal == 0:
            return 0.0
        
        ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return ear
    
    def detect_blink(self, frame):
        """
        Detect blink in frame
        
        Args:
            frame: Input frame (RGB)
        
        Returns:
            dict: Blink detection results
        """
        results = {
            'blink_detected': False,
            'ear': 0.0,
            'total_blinks': self.blink_counter,
            'face_detected': False
        }
        
        # Process frame with MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if len(frame.shape) == 3 else frame
        mp_results = self.face_mesh.process(frame_rgb)
        
        if not mp_results.multi_face_landmarks:
            return results
        
        results['face_detected'] = True
        
        # Get face landmarks
        face_landmarks = mp_results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Extract eye landmarks
        left_eye = []
        right_eye = []
        
        for idx in self.LEFT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            left_eye.append([landmark.x * w, landmark.y * h])
        
        for idx in self.RIGHT_EYE_INDICES:
            landmark = face_landmarks.landmark[idx]
            right_eye.append([landmark.x * w, landmark.y * h])
        
        # Calculate EAR for both eyes
        left_ear = self.calculate_eye_aspect_ratio(left_eye)
        right_ear = self.calculate_eye_aspect_ratio(right_eye)
        
        # Average EAR
        ear = (left_ear + right_ear) / 2.0
        results['ear'] = ear
        
        # Detect blink
        if ear < self.blink_threshold:
            if not self.blink_detected:
                self.blink_detected = True
        else:
            if self.blink_detected:
                self.blink_counter += 1
                results['blink_detected'] = True
                self.blink_detected = False
        
        results['total_blinks'] = self.blink_counter
        
        return results
    
    def check_liveness(self, frames_data):
        """
        Check if liveness criteria are met based on collected frames
        
        Args:
            frames_data: List of frame analysis data
        
        Returns:
            dict: Liveness check results
        """
        results = {
            'is_live': False,
            'blink_count': self.blink_counter,
            'blink_check': False,
            'quality_check': False,
            'messages': []
        }
        
        # Check blink count
        if self.blink_counter >= self.min_blinks:
            results['blink_check'] = True
            results['messages'].append(f"Blink check passed ({self.blink_counter} blinks detected)")
        else:
            results['messages'].append(f"Insufficient blinks ({self.blink_counter}/{self.min_blinks})")
        
        # Check frame quality
        quality_scores = [d.get('quality_score', 0) for d in frames_data]
        avg_quality = np.mean(quality_scores) if quality_scores else 0
        
        # Use the configurable quality threshold instead of hardcoded 0.6
        if avg_quality > self.quality_threshold:
            results['quality_check'] = True
            results['messages'].append(f"Quality check passed (avg: {avg_quality:.2f})")
        else:
            results['messages'].append(f"Quality check failed (avg: {avg_quality:.2f})")
        
        # Overall liveness check
        results['is_live'] = results['blink_check'] and results['quality_check']
        
        if results['is_live']:
            results['messages'].append("✓ Liveness verification PASSED")
        else:
            results['messages'].append("✗ Liveness verification FAILED")
        
        return results
    
    def reset(self):
        """Reset blink counter and state"""
        self.blink_counter = 0
        self.blink_detected = False
        self.previous_ear = None