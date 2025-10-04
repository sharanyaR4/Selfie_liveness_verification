import numpy as np
from scipy.spatial.distance import cosine, euclidean
from deepface import DeepFace
from ..utils.logger import setup_logger

class FaceMatcher:
    """
    Matches faces using similarity comparison
    """
    
    def __init__(self, model_name='Facenet512', distance_metric='cosine', 
                 threshold=0.4, detector_backend='mediapipe'):
        """
        Initialize face matcher
        
        Args:
            model_name: Model for face recognition
            distance_metric: Distance metric (cosine, euclidean, euclidean_l2)
            threshold: Similarity threshold
            detector_backend: Backend for face detection
        """
        self.model_name = model_name
        self.distance_metric = distance_metric
        self.threshold = threshold
        self.detector_backend = detector_backend
        self.logger = setup_logger('FaceMatcher')
    
    def calculate_similarity(self, embedding1, embedding2):
        """
        Calculate similarity between two embeddings
        
        Args:
            embedding1: First face embedding
            embedding2: Second face embedding
        
        Returns:
            float: Similarity score
        """
        if embedding1 is None or embedding2 is None:
            return None
        
        if self.distance_metric == 'cosine':
            distance = cosine(embedding1, embedding2)
        elif self.distance_metric == 'euclidean':
            distance = euclidean(embedding1, embedding2)
        elif self.distance_metric == 'euclidean_l2':
            distance = np.linalg.norm(embedding1 - embedding2)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance_metric}")
        
        return distance
    
    def verify_faces(self, img1_path, img2_path):
        """
        Verify if two faces match using DeepFace
        
        Args:
            img1_path: Path to first image
            img2_path: Path to second image
        
        Returns:
            dict: Verification results
        """
        try:
            self.logger.info(f"Verifying faces: {img1_path} vs {img2_path}")
            
            # Use DeepFace verify function
            result = DeepFace.verify(
                img1_path=img1_path,
                img2_path=img2_path,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                distance_metric=self.distance_metric,
                enforce_detection=True,
                align=True
            )
            
            # Extract distance from result
            distance = result['distance']
            
            # CRITICAL FIX: Use YOUR custom threshold from config, not DeepFace's
            threshold = self.threshold
            
            # CRITICAL FIX: Manually verify with YOUR threshold
            # For cosine distance: lower values mean more similar faces
            verified = distance <= threshold
            
            # Calculate confidence score (inverse of distance, normalized)
            if self.distance_metric == 'cosine':
                confidence = 1 - min(distance, 1.0)
            else:
                confidence = max(0, 1 - (distance / threshold))
            
            match_result = {
                'verified': verified,
                'distance': distance,
                'threshold': threshold,
                'confidence': confidence,
                'similarity_score': distance,
                'model': self.model_name,
                'metric': self.distance_metric,
                'result': 'PASS' if verified else 'FAIL'
            }
            
            self.logger.info(f"Verification result: {match_result['result']}")
            self.logger.info(f"Distance: {distance:.4f}, Threshold: {threshold:.4f}")
            
            return match_result
            
        except Exception as e:
            self.logger.error(f"Error during face verification: {str(e)}")
            return {
                'verified': False,
                'distance': None,
                'threshold': self.threshold,
                'confidence': 0.0,
                'similarity_score': None,
                'model': self.model_name,
                'metric': self.distance_metric,
                'result': 'ERROR',
                'error': str(e)
            }
    
    def match_with_threshold(self, distance, custom_threshold=None):
        """
        Check if distance meets threshold
        
        Args:
            distance: Calculated distance
            custom_threshold: Custom threshold (optional)
        
        Returns:
            dict: Match results
        """
        threshold = custom_threshold if custom_threshold is not None else self.threshold
        
        if distance is None:
            return {
                'match': False,
                'distance': None,
                'threshold': threshold,
                'result': 'ERROR'
            }
        
        # For cosine distance, lower is better
        match = distance <= threshold
        
        return {
            'match': match,
            'distance': distance,
            'threshold': threshold,
            'result': 'PASS' if match else 'FAIL'
        }