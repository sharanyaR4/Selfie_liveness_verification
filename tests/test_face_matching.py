import unittest
import numpy as np
from src.face_matching import FaceDetector, FaceMatcher

class TestFaceMatching(unittest.TestCase):
    """Test face matching functionality"""
    
    def setUp(self):
        """Setup test fixtures"""
        self.detector = FaceDetector(backend='opencv')
        self.matcher = FaceMatcher(
            model_name='Facenet512',
            distance_metric='cosine',
            threshold=0.4
        )
    
    def test_face_detector_initialization(self):
        """Test face detector initialization"""
        self.assertIsNotNone(self.detector)
        self.assertEqual(self.detector.backend, 'opencv')
    
    def test_similarity_calculation(self):
        """Test similarity score calculation"""
        # Create mock embeddings
        embedding1 = np.random.rand(512)
        embedding2 = np.random.rand(512)
        
        similarity = self.matcher.calculate_similarity(embedding1, embedding2)
        self.assertIsInstance(similarity, float)
        self.assertGreaterEqual(similarity, 0)
    
    def test_match_threshold(self):
        """Test threshold matching"""
        distance = 0.3
        result = self.matcher.match_with_threshold(distance)
        
        self.assertIn('match', result)
        self.assertIn('result', result)
        self.assertEqual(result['result'], 'PASS')

if __name__ == '__main__':
    unittest.main()