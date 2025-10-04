import numpy as np
from deepface import DeepFace
import cv2

class FaceEncoder:
    """
    Extracts face embeddings for matching
    """
    
    def __init__(self, model_name='Facenet512', detector_backend='mediapipe'):
        """
        Initialize face encoder
        
        Args:
            model_name: Model for face encoding (VGG-Face, Facenet, Facenet512, OpenFace, ArcFace)
            detector_backend: Backend for face detection
        """
        self.model_name = model_name
        self.detector_backend = detector_backend
    
    def extract_embedding(self, image_path):
        """
        Extract face embedding from image
        
        Args:
            image_path: Path to image or numpy array
        
        Returns:
            numpy.ndarray: Face embedding vector
        """
        try:
            # Extract embedding using DeepFace
            embedding_objs = DeepFace.represent(
                img_path=image_path,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True,
                align=True
            )
            
            if not embedding_objs:
                return None
            
            # Get first face embedding
            embedding = np.array(embedding_objs[0]['embedding'])
            
            return embedding
            
        except Exception as e:
            print(f"Error extracting embedding: {str(e)}")
            return None
    
    def extract_embedding_from_array(self, image_array):
        """
        Extract embedding from numpy array
        
        Args:
            image_array: Image as numpy array (RGB)
        
        Returns:
            numpy.ndarray: Face embedding vector
        """
        try:
            # DeepFace can work with numpy arrays directly
            embedding_objs = DeepFace.represent(
                img_path=image_array,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True,
                align=True
            )
            
            if not embedding_objs:
                return None
            
            embedding = np.array(embedding_objs[0]['embedding'])
            
            return embedding
            
        except Exception as e:
            print(f"Error extracting embedding from array: {str(e)}")
            return None