import cv2
import numpy as np
import time
import os
from .liveness_check import LivenessDetector
from .validators import FrameValidator
from ..utils.logger import setup_logger

class LivenessCapture:
    """
    Captures live selfie with liveness detection
    """
    
    def __init__(self, config):
        """
        Initialize liveness capture
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = setup_logger('LivenessCapture')
        
        # Initialize components - NOW PASSING quality_threshold!
        self.liveness_detector = LivenessDetector(
            blink_threshold=config['liveness']['blink_threshold'],
            min_blinks=config['liveness']['min_blinks'],
            quality_threshold=config['liveness']['quality_threshold']
        )
        
        self.frame_validator = FrameValidator(
            min_face_size=config['liveness']['min_face_size'],
            quality_threshold=config['liveness']['quality_threshold']
        )
        
        # Camera settings
        self.camera_id = config['camera']['device_id']
        self.frame_width = config['camera']['width']
        self.frame_height = config['camera']['height']
        self.capture_duration = config['liveness']['capture_duration']
        
        # Storage
        self.frames_data = []
        self.best_frame = None
        self.best_frame_score = 0
        
        # Initialize face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_face(self, frame):
        """
        Detect face in frame
        
        Args:
            frame: Input frame
        
        Returns:
            tuple: (face_bbox, face_detected)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.config['liveness']['min_face_size'], 
                    self.config['liveness']['min_face_size'])
        )
        
        if len(faces) == 0:
            return None, False
        
        # Get largest face
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        return largest_face, True
    
    def capture_selfie(self, save_path=None):
        """
        Capture selfie with liveness detection
        
        Args:
            save_path: Path to save captured selfie
        
        Returns:
            dict: Capture results
        """
        self.logger.info("Starting liveness capture...")
        
        # Reset detector
        self.liveness_detector.reset()
        self.frames_data = []
        self.best_frame = None
        self.best_frame_score = 0
        
        # Initialize camera
        cap = cv2.VideoCapture(self.camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        if not cap.isOpened():
            self.logger.error("Could not open camera")
            return {
                'success': False,
                'message': 'Could not open camera',
                'liveness_passed': False
            }
        
        self.logger.info(f"Camera opened. Capturing for {self.capture_duration} seconds...")
        
        start_time = time.time()
        frame_count = 0
        
        try:
            while time.time() - start_time < self.capture_duration:
                ret, frame = cap.read()
                
                if not ret:
                    self.logger.warning("Failed to read frame")
                    continue
                
                frame_count += 1
                
                # Convert to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect face
                face_bbox, face_detected = self.detect_face(frame)
                
                # Validate frame
                validation = self.frame_validator.validate_frame(frame_rgb, face_bbox)
                
                # Detect blink
                blink_result = self.liveness_detector.detect_blink(frame_rgb)
                
                # Store frame data
                frame_data = {
                    'frame_num': frame_count,
                    'timestamp': time.time() - start_time,
                    'face_detected': face_detected,
                    'quality_score': validation['quality_score'],
                    'is_valid': validation['is_valid'],
                    'blink_detected': blink_result['blink_detected'],
                    'ear': blink_result['ear'],
                    'total_blinks': blink_result['total_blinks']
                }
                
                self.frames_data.append(frame_data)
                
                # Update best frame
                if face_detected and validation['is_valid']:
                    if validation['quality_score'] > self.best_frame_score:
                        self.best_frame_score = validation['quality_score']
                        self.best_frame = frame_rgb.copy()
                
                # Display frame (optional for debugging)
                display_frame = frame.copy()
                
                # Draw face box
                if face_bbox is not None:
                    x, y, w, h = face_bbox
                    color = (0, 255, 0) if validation['is_valid'] else (0, 0, 255)
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                
                # Display info
                info_text = [
                    f"Time: {int(time.time() - start_time)}s / {self.capture_duration}s",
                    f"Blinks: {blink_result['total_blinks']}",
                    f"Quality: {validation['quality_score']:.2f}",
                    f"EAR: {blink_result['ear']:.2f}"
                ]
                
                for i, text in enumerate(info_text):
                    cv2.putText(display_frame, text, (10, 30 + i * 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Show instructions
                cv2.putText(display_frame, "Please blink naturally", 
                          (10, display_frame.shape[0] - 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                cv2.imshow('Liveness Detection - Press Q to quit', display_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.logger.info("Capture interrupted by user")
                    break
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        # Check liveness
        liveness_result = self.liveness_detector.check_liveness(self.frames_data)
        
        # Prepare results
        results = {
            'success': self.best_frame is not None,
            'liveness_passed': liveness_result['is_live'],
            'blink_count': liveness_result['blink_count'],
            'frames_captured': frame_count,
            'frames_data': self.frames_data,
            'best_frame_score': self.best_frame_score,
            'messages': liveness_result['messages']
        }
        
        # Save best frame
        if self.best_frame is not None and save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            best_frame_bgr = cv2.cvtColor(self.best_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, best_frame_bgr)
            results['saved_path'] = save_path
            self.logger.info(f"Best frame saved to: {save_path}")
        
        # Log results
        self.logger.info(f"Capture completed: {frame_count} frames")
        self.logger.info(f"Liveness check: {'PASSED' if liveness_result['is_live'] else 'FAILED'}")
        self.logger.info(f"Blinks detected: {liveness_result['blink_count']}")
        
        return results
    
    def capture_from_file(self, image_path):
        """
        Load and validate existing image (bypass live capture for testing)
        
        Args:
            image_path: Path to existing image
        
        Returns:
            dict: Validation results
        """
        self.logger.info(f"Loading image from: {image_path}")
        
        # Read image
        frame = cv2.imread(image_path)
        if frame is None:
            return {
                'success': False,
                'message': f'Could not read image from {image_path}',
                'liveness_passed': False
            }
        
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect face
        face_bbox, face_detected = self.detect_face(frame)
        
        if not face_detected:
            return {
                'success': False,
                'message': 'No face detected in image',
                'liveness_passed': False
            }
        
        # Validate frame
        validation = self.frame_validator.validate_frame(frame_rgb, face_bbox)
        
        results = {
            'success': validation['is_valid'],
            'liveness_passed': True,  # Assume true for pre-captured images
            'face_detected': face_detected,
            'quality_score': validation['quality_score'],
            'messages': validation['messages'],
            'image_path': image_path
        }
        
        self.logger.info(f"Image validation: {'PASSED' if validation['is_valid'] else 'FAILED'}")
        
        return results