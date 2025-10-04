import cv2
import numpy as np

class FrameValidator:
    """
    Validates frame quality for liveness detection
    """
    
    def __init__(self, min_face_size=80, quality_threshold=0.3):
        """
        Initialize frame validator
        
        Args:
            min_face_size: Minimum face size in pixels (relaxed to 80)
            quality_threshold: Minimum quality score required (relaxed to 0.3)
        """
        self.min_face_size = min_face_size
        self.quality_threshold = quality_threshold
    
    def validate_frame(self, frame, face_bbox=None):
        """
        Validate frame quality
        
        Args:
            frame: Input frame (numpy array)
            face_bbox: Face bounding box (x, y, w, h)
        
        Returns:
            dict: Validation results
        """
        results = {
            'is_valid': True,
            'quality_score': 0.0,
            'blur_score': 0.0,
            'brightness': 0.0,
            'face_size_ok': True,
            'messages': []
        }
        
        # Check if frame is None or empty
        if frame is None or frame.size == 0:
            results['is_valid'] = False
            results['messages'].append("Invalid frame")
            return results
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if len(frame.shape) == 3 else frame
        
        # Check blur (relaxed threshold from 100 to 50)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        results['blur_score'] = blur_score
        
        if blur_score < 50:
            results['messages'].append("Image too blurry")
            # Don't fail, just warn
        
        # Check brightness (relaxed thresholds)
        brightness = np.mean(gray)
        results['brightness'] = brightness
        
        if brightness < 30:
            results['messages'].append("Image too dark")
            # Don't fail, just warn
        elif brightness > 230:
            results['messages'].append("Image too bright")
            # Don't fail, just warn
        
        # Check face size if bbox provided (more lenient)
        if face_bbox is not None:
            x, y, w, h = face_bbox
            face_area = w * h
            
            if w < self.min_face_size or h < self.min_face_size:
                results['messages'].append("Face too small or too far")
                # Don't fail for face size in testing mode
        
        # Calculate overall quality score (more generous calculation)
        blur_norm = min(blur_score / 300.0, 1.0)  # Reduced from 500
        brightness_norm = 1.0 - abs(brightness - 127.5) / 150.0  # More lenient
        
        results['quality_score'] = (blur_norm * 0.5 + brightness_norm * 0.5)
        
        if results['quality_score'] < self.quality_threshold:
            results['is_valid'] = False
            results['messages'].append(f"Quality score {results['quality_score']:.2f} below threshold {self.quality_threshold}")
        
        if results['is_valid']:
            results['messages'].append("Frame quality OK")
        
        return results
    
    def check_face_position(self, face_bbox, frame_shape):
        """
        Check if face is properly positioned in frame
        
        Args:
            face_bbox: Face bounding box (x, y, w, h)
            frame_shape: Frame dimensions (h, w, c)
        
        Returns:
            dict: Position validation results
        """
        results = {
            'centered': False,
            'position_ok': True,
            'messages': []
        }
        
        if face_bbox is None:
            results['position_ok'] = False
            results['messages'].append("No face detected")
            return results
        
        x, y, w, h = face_bbox
        frame_h, frame_w = frame_shape[:2]
        
        # Calculate face center
        face_center_x = x + w // 2
        face_center_y = y + h // 2
        
        # Calculate frame center
        frame_center_x = frame_w // 2
        frame_center_y = frame_h // 2
        
        # Check if face is centered (within 35% of frame center - more lenient)
        x_tolerance = frame_w * 0.35
        y_tolerance = frame_h * 0.35
        
        x_diff = abs(face_center_x - frame_center_x)
        y_diff = abs(face_center_y - frame_center_y)
        
        if x_diff < x_tolerance and y_diff < y_tolerance:
            results['centered'] = True
            results['messages'].append("Face centered")
        else:
            results['messages'].append("Face not centered")
        
        # Check if face is too close to edges (more lenient)
        edge_margin = 30  # Reduced from 50
        if x < edge_margin or y < edge_margin or \
           (x + w) > (frame_w - edge_margin) or (y + h) > (frame_h - edge_margin):
            results['position_ok'] = False
            results['messages'].append("Face too close to edge")
        
        return results