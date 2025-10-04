import cv2
import numpy as np
import mediapipe as mp

class FaceDetector:
    """
    Detects and extracts faces from images
    """
    
    def __init__(self, backend='mediapipe'):
        """
        Initialize face detector
        
        Args:
            backend: Detection backend ('opencv', 'mediapipe')
        """
        self.backend = backend
        
        if backend == 'opencv':
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
        elif backend == 'mediapipe':
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=0.5
            )
    
    def detect_face(self, image):
        """
        Detect face in image
        
        Args:
            image: Input image (RGB numpy array)
        
        Returns:
            tuple: (face_bbox, face_region) or (None, None)
        """
        if image is None or image.size == 0:
            return None, None
        
        if self.backend == 'opencv':
            return self._detect_opencv(image)
        elif self.backend == 'mediapipe':
            return self._detect_mediapipe(image)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")
    
    def _detect_opencv(self, image):
        """
        Detect face using OpenCV Haar Cascade
        
        Args:
            image: Input image (RGB)
        
        Returns:
            tuple: (face_bbox, face_region)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )
        
        if len(faces) == 0:
            return None, None
        
        # Get largest face
        face_bbox = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = face_bbox
        
        # Extract face region with padding
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_region = image[y1:y2, x1:x2]
        
        return face_bbox, face_region
    
    def _detect_mediapipe(self, image):
        """
        Detect face using MediaPipe
        
        Args:
            image: Input image (RGB)
        
        Returns:
            tuple: (face_bbox, face_region)
        """
        # Process image
        results = self.face_detection.process(image)
        
        if not results.detections:
            return None, None
        
        # Get first detection
        detection = results.detections[0]
        
        # Get bounding box
        bbox = detection.location_data.relative_bounding_box
        h, w = image.shape[:2]
        
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        width = int(bbox.width * w)
        height = int(bbox.height * h)
        
        # Ensure bbox is within image bounds
        x = max(0, x)
        y = max(0, y)
        width = min(width, w - x)
        height = min(height, h - y)
        
        face_bbox = (x, y, width, height)
        
        # Extract face region with padding
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w, x + width + padding)
        y2 = min(h, y + height + padding)
        
        face_region = image[y1:y2, x1:x2]
        
        return face_bbox, face_region
    
    def align_face(self, face_region, target_size=(224, 224)):
        """
        Align and resize face region
        
        Args:
            face_region: Cropped face region
            target_size: Target size for alignment
        
        Returns:
            numpy.ndarray: Aligned face
        """
        if face_region is None or face_region.size == 0:
            return None
        
        # Resize to target size
        aligned = cv2.resize(face_region, target_size, interpolation=cv2.INTER_AREA)
        
        return aligned