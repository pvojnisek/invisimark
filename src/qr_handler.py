"""QR Code generation and decoding module."""
import qrcode
import numpy as np
from PIL import Image
from pyzbar.pyzbar import decode
import cv2


class QRHandler:
    """Handle QR code generation and decoding."""
    
    def __init__(self, error_correction='H'):
        """
        Initialize QR handler.
        
        Args:
            error_correction: 'L'=7%, 'M'=15%, 'Q'=25%, 'H'=30%
        """
        self.error_correction_map = {
            'L': qrcode.constants.ERROR_CORRECT_L,
            'M': qrcode.constants.ERROR_CORRECT_M,
            'Q': qrcode.constants.ERROR_CORRECT_Q,
            'H': qrcode.constants.ERROR_CORRECT_H,
        }
        self.error_correction = self.error_correction_map.get(error_correction, 
                                                               qrcode.constants.ERROR_CORRECT_H)
    
    def generate_qr(self, data: str, output_path: str = None, version=None, box_size=10, border=4) -> np.ndarray:
        """
        Generate QR code with maximum error correction.

        Args:
            data: String to encode
            output_path: Optional path to save QR code
            version: QR version (1-40), None for auto
            box_size: Pixel size of each QR module
            border: Border size in modules

        Returns:
            QR code as numpy array (grayscale)
        """
        qr = qrcode.QRCode(
            version=version,  # Can specify version or None for auto
            error_correction=self.error_correction,
            box_size=box_size,
            border=border,
        )
        qr.add_data(data)
        qr.make(fit=True if version is None else False)
        
        img = qr.make_image(fill_color="black", back_color="white")
        
        if output_path:
            img.save(output_path)
        
        # Convert to numpy array
        qr_array = np.array(img.convert('L'))
        return qr_array
    
    def decode_qr(self, qr_image: np.ndarray) -> str:
        """
        Extract data from QR code image.

        Args:
            qr_image: QR code as numpy array

        Returns:
            Decoded string or None if decode fails
        """
        # Ensure correct format for pyzbar
        if qr_image.dtype != np.uint8:
            qr_image = qr_image.astype(np.uint8)

        decoded_objects = decode(qr_image)

        if decoded_objects:
            return decoded_objects[0].data.decode('utf-8')
        return None

    def validate_qr_size(self, qr_image: np.ndarray, max_size: int = 191) -> dict:
        """
        Validate if QR code fits within maximum size constraints.

        Args:
            qr_image: QR code as numpy array
            max_size: Maximum dimension (width or height) in pixels

        Returns:
            Dictionary with validation results:
            {
                'valid': bool,
                'current_size': (height, width),
                'max_size': int,
                'current_bits': int,
                'max_bits': int,
                'message': str
            }
        """
        h, w = qr_image.shape
        current_bits = h * w
        max_bits = max_size * max_size

        valid = h <= max_size and w <= max_size

        result = {
            'valid': valid,
            'current_size': (h, w),
            'max_size': max_size,
            'current_bits': current_bits,
            'max_bits': max_bits,
            'message': ''
        }

        if valid:
            result['message'] = f"✅ QR code {h}×{w} fits within {max_size}×{max_size} limit"
        else:
            result['message'] = (
                f"❌ QR code {h}×{w} ({current_bits} bits) exceeds maximum "
                f"{max_size}×{max_size} ({max_bits} bits). "
                f"Reduce box_size or use lower QR version."
            )

        return result

    def resize_qr_to_fit(self, qr_image: np.ndarray, max_size: int = 191) -> np.ndarray:
        """
        Resize QR code to fit within maximum size while preserving aspect ratio.

        Args:
            qr_image: QR code as numpy array
            max_size: Maximum dimension in pixels

        Returns:
            Resized QR code (may affect decodability)

        Warning:
            Resizing existing QR codes may reduce error correction capability.
            It's better to regenerate QR with smaller box_size.
        """
        h, w = qr_image.shape

        if h <= max_size and w <= max_size:
            return qr_image  # Already fits

        # Calculate scale factor
        scale = max_size / max(h, w)
        new_h = int(h * scale)
        new_w = int(w * scale)

        # Use nearest neighbor to preserve QR pattern
        resized = cv2.resize(qr_image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        return resized

    def crop_qr_border(self, qr_image: np.ndarray, threshold: int = 200) -> np.ndarray:
        """
        Crop white border from QR code to reduce size.

        Args:
            qr_image: QR code as numpy array
            threshold: Pixel value threshold (pixels < threshold are considered content)

        Returns:
            Cropped QR code
        """
        # Find content (black pixels)
        content_mask = qr_image < threshold

        # Find bounding box
        rows_with_content = np.any(content_mask, axis=1)
        cols_with_content = np.any(content_mask, axis=0)

        first_row = np.argmax(rows_with_content)
        last_row = len(rows_with_content) - np.argmax(rows_with_content[::-1]) - 1
        first_col = np.argmax(cols_with_content)
        last_col = len(cols_with_content) - np.argmax(cols_with_content[::-1]) - 1

        # Crop to content
        cropped = qr_image[first_row:last_row+1, first_col:last_col+1]

        return cropped


if __name__ == "__main__":
    # Quick test
    handler = QRHandler()
    data = "Owner: John Doe | Date: 2025-11-01"
    qr = handler.generate_qr(data, "test_qr.png")
    print(f"QR generated: {qr.shape}")
    decoded = handler.decode_qr(qr)
    print(f"Decoded: {decoded}")
