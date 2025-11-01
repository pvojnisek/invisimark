"""Attack simulation for robustness testing."""
import cv2
import numpy as np
from io import BytesIO
from PIL import Image


class AttackSimulator:
    """Simulate various attacks on watermarked images."""
    
    @staticmethod
    def jpeg_compression(image: np.ndarray, quality: int) -> np.ndarray:
        """Simulate JPEG compression."""
        # Convert to PIL
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Compress
        buffer = BytesIO()
        pil_img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        
        # Reload
        compressed = Image.open(buffer)
        result = cv2.cvtColor(np.array(compressed), cv2.COLOR_RGB2BGR)
        
        return result
    
    @staticmethod
    def resize_attack(image: np.ndarray, scale_factor: float) -> np.ndarray:
        """Resize image."""
        h, w = image.shape[:2]
        new_size = (int(w * scale_factor), int(h * scale_factor))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_LINEAR)
    
    @staticmethod
    def instagram_pipeline(image: np.ndarray) -> np.ndarray:
        """
        Simulate Instagram processing.
        Max dimensions: 1080x1350, JPEG Q=75
        """
        h, w = image.shape[:2]
        max_w, max_h = 1080, 1350
        
        # Calculate scaling
        scale = min(max_w / w, max_h / h, 1.0)
        
        if scale < 1.0:
            new_size = (int(w * scale), int(h * scale))
            image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        
        return AttackSimulator.jpeg_compression(image, 75)
    
    @staticmethod
    def facebook_pipeline(image: np.ndarray) -> np.ndarray:
        """Simulate Facebook processing."""
        h, w = image.shape[:2]
        max_w = 720
        
        scale = min(max_w / w, 1.0)
        
        if scale < 1.0:
            new_size = (int(w * scale), int(h * scale))
            image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        
        return AttackSimulator.jpeg_compression(image, 70)
    
    @staticmethod
    def rotation_attack(image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image."""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, matrix, (w, h))
