import unittest
import numpy as np
import cv2
from src.liveness_detection import LivenessDetector, FrameValidator

class TestLivenessDetection(unittest.TestCase):
    """Test liveness detection functionality"""
    
    def setUp(self):
        """Setup test fixtures"""
        self.detector = LivenessDetector(blink_threshold=0.2, min_blinks=2)
        self.validator = FrameValidator(min_face_size=100, quality_threshold=0.6)
    
    def test_eye_aspect_ratio_calculation(self):
        """Test EAR calculation"""
        # Create mock eye landmarks
        eye_landmarks = [
            [0, 0], [0, 10], [0, 15],
            [30, 0], [0, 15], [0, 10]
        ]
        
        ear = self.detector.calculate_eye_aspect_ratio(eye_landmarks)
        self.assertIsInstance(ear, float)
        self.assertGreaterEqual(ear, 0)
    
    def test_frame_validation(self):
        """Test frame quality validation"""
        # Create test frame
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
        
        result = self.validator.validate_frame(frame)
        self.assertIn('is_valid', result)
        self.assertIn('quality_score', result)
    
    def test_blink_counter_reset(self):
        """Test blink counter reset"""
        self.detector.blink_counter = 5
        self.detector.reset()
        self.assertEqual(self.detector.blink_counter, 0)

if __name__ == '__main__':
    unittest.main()