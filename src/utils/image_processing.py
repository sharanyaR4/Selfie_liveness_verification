import cv2
import numpy as np
from PIL import Image

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Preprocess image for face detection and matching
    
    Args:
        image_path: Path to image file
        target_size: Target size for resizing
    
    Returns:
        numpy.ndarray: Preprocessed image
    """
    # Read image
    if isinstance(image_path, str):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
    else:
        img = image_path
    
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return img_rgb

def enhance_image_quality(image):
    """
    Enhance image quality using various techniques
    
    Args:
        image: Input image (numpy array)
    
    Returns:
        numpy.ndarray: Enhanced image
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    # Merge channels
    enhanced_lab = cv2.merge([l_enhanced, a, b])
    
    # Convert back to RGB
    enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    
    return enhanced

def calculate_image_quality(image):
    """
    Calculate image quality score based on blur and brightness
    
    Args:
        image: Input image (numpy array)
    
    Returns:
        dict: Quality metrics
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Calculate blur (Laplacian variance)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Calculate brightness
    brightness = np.mean(gray)
    
    # Calculate contrast
    contrast = gray.std()
    
    # Normalize scores
    quality_score = min(blur_score / 500.0, 1.0) * 0.5 + \
                   min(brightness / 255.0, 1.0) * 0.3 + \
                   min(contrast / 100.0, 1.0) * 0.2
    
    return {
        'blur_score': blur_score,
        'brightness': brightness,
        'contrast': contrast,
        'overall_quality': quality_score
    }

def resize_with_aspect_ratio(image, target_size):
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        target_size: Target size (width, height)
    
    Returns:
        numpy.ndarray: Resized image
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    
    # Calculate new dimensions
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create padded image
    padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Calculate padding
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    
    # Place resized image in center
    padded[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = resized
    
    return padded