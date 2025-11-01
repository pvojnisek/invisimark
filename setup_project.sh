#!/bin/bash
set -e

echo "================================================"
echo "QR Watermarking Project Setup"
echo "================================================"

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Create directory structure
echo -e "${BLUE}Creating project structure...${NC}"
mkdir -p src tests config data/{input_images,qr_codes,watermarked,attacked} results/{reports,visualizations} docs

# Create __init__.py files
touch src/__init__.py tests/__init__.py

# Create requirements.txt
cat > requirements.txt << 'REQUIREMENTS'
opencv-python>=4.8.0
opencv-contrib-python>=4.8.0
pywavelets>=1.4.1
numpy>=1.24.0
pillow>=10.0.0
qrcode[pil]>=7.4.2
scikit-image>=0.21.0
matplotlib>=3.7.0
pyyaml>=6.0
pytest>=7.4.0
tqdm>=4.66.0
pyzbar>=0.1.9
REQUIREMENTS

# Create default config
cat > config/watermark_config.yaml << 'CONFIG'
# Watermark Configuration

dwt:
  wavelet: 'haar'  # Options: haar, db1, db2, db4, sym2
  level: 2         # Decomposition level (1-3)

dct:
  block_size: 8    # DCT block size (8x8 standard)

embedding:
  alpha: 0.1       # Embedding strength for LL band (0.05-0.25)
  beta: 0.05       # Embedding strength for HL/LH bands (0.03-0.1)

sift:
  min_match_count: 10      # Minimum keypoint matches
  ratio_threshold: 0.7     # Lowe's ratio test threshold
  ransac_threshold: 5.0    # RANSAC reprojection threshold

qr:
  error_correction: 'H'    # L=7%, M=15%, Q=25%, H=30%
  box_size: 10
  border: 4

attacks:
  jpeg_qualities: [95, 85, 75, 70, 60, 50]
  resize_factors: [0.9, 0.75, 0.5, 0.25]
  rotation_angles: [1, 5, 15, 30, 45, 90]
  
social_media:
  instagram:
    max_width: 1080
    max_height: 1350
    jpeg_quality: 75
  facebook:
    max_width: 720
    jpeg_quality: 70

performance:
  target_psnr: 40.0     # Minimum PSNR in dB
  target_ssim: 0.95     # Minimum SSIM
  max_ber: 0.05         # Maximum bit error rate
CONFIG

# Create README
cat > README.md << 'README'
# DWT-DCT-SIFT QR Code Watermarking System

Robust invisible watermarking system for 12MP images resistant to social media compression.

## Quick Start
```bash
# Setup
chmod +x setup_project.sh
./setup_project.sh
source .venv/bin/activate

# Embed watermark
python watermark_cli.py embed --input data/input_images/photo.jpg --qr-data "Owner: Peter"

# Extract watermark
python watermark_cli.py extract --input data/watermarked/photo_wm.jpg

# Run tests
python watermark_cli.py test --input data/watermarked/photo_wm.jpg
```

## Project Structure
```
watermark_project/
├── src/                    # Core implementation
├── tests/                  # Test suite
├── config/                 # Configuration
├── data/                   # Images and outputs
└── results/                # Reports and visualizations
```

## Requirements

- Python 3.8+
- UV package manager
- Linux
- OpenCV with SIFT support

## Documentation

See `docs/` for detailed documentation.
README

# Create .gitignore
cat > .gitignore << 'GITIGNORE'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
.venv/
venv/
*.egg-info/
dist/
build/

# Project specific
data/input_images/*
!data/input_images/.gitkeep
data/watermarked/*
!data/watermarked/.gitkeep
data/attacked/*
!data/attacked/.gitkeep
results/reports/*
!results/reports/.gitkeep
results/visualizations/*
!results/visualizations/.gitkeep

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db
GITIGNORE

# Create .gitkeep files
touch data/input_images/.gitkeep
touch data/qr_codes/.gitkeep
touch data/watermarked/.gitkeep
touch data/attacked/.gitkeep
touch results/reports/.gitkeep
touch results/visualizations/.gitkeep

# Create sample test image instruction
cat > data/input_images/README.md << 'TESTIMAGES'
# Input Images

Place your 12MP JPEG images here for testing.

Required:
- At least 5 images
- Resolution: 4000x3000 or similar (12MP)
- Format: JPEG or PNG
- Varied content: portraits, landscapes, etc.

Example filenames:
- photo1.jpg
- photo2.jpg
- landscape.jpg
- portrait.jpg
- lowlight.jpg
TESTIMAGES

echo -e "${GREEN}✓ Project structure created${NC}"

# Initialize uv if not exists
if [ ! -d ".venv" ]; then
    echo -e "${BLUE}Initializing UV virtual environment...${NC}"
    uv venv .venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate and install dependencies
echo -e "${BLUE}Installing dependencies with UV...${NC}"
source .venv/bin/activate
uv pip install -r requirements.txt

echo -e "${GREEN}✓ Dependencies installed${NC}"

# Create initial Python files with templates
cat > src/qr_handler.py << 'PYFILE'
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
    
    def generate_qr(self, data: str, output_path: str = None) -> np.ndarray:
        """
        Generate QR code with maximum error correction.
        
        Args:
            data: String to encode
            output_path: Optional path to save QR code
        
        Returns:
            QR code as numpy array (grayscale)
        """
        qr = qrcode.QRCode(
            version=None,  # Auto-select size
            error_correction=self.error_correction,
            box_size=10,
            border=4,
        )
        qr.add_data(data)
        qr.make(fit=True)
        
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


if __name__ == "__main__":
    # Quick test
    handler = QRHandler()
    data = "Owner: Peter | Date: 2024-11-01"
    qr = handler.generate_qr(data, "test_qr.png")
    print(f"QR generated: {qr.shape}")
    decoded = handler.decode_qr(qr)
    print(f"Decoded: {decoded}")
PYFILE

cat > src/dwt_dct_watermarker.py << 'PYFILE2'
"""DWT-DCT watermarking implementation - TO BE COMPLETED BY CLAUDE CODE."""
import numpy as np
import pywt
import cv2
from typing import Tuple


class DWTDCTWatermarker:
    """DWT-DCT hybrid watermarking system."""
    
    def __init__(self, wavelet='haar', dwt_level=2, alpha=0.1, beta=0.05):
        """Initialize watermarker with parameters."""
        self.wavelet = wavelet
        self.dwt_level = dwt_level
        self.alpha = alpha
        self.beta = beta
    
    def embed(self, host_image: np.ndarray, qr_watermark: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Embed QR watermark using DWT-DCT.
        
        TO BE IMPLEMENTED BY CLAUDE CODE
        """
        raise NotImplementedError("To be implemented")
    
    def extract(self, watermarked_image: np.ndarray, 
                watermark_shape: Tuple[int, int]) -> np.ndarray:
        """
        Extract watermark using DWT-DCT.
        
        TO BE IMPLEMENTED BY CLAUDE CODE
        """
        raise NotImplementedError("To be implemented")
PYFILE2

cat > src/sift_aligner.py << 'PYFILE3'
"""SIFT-based geometric alignment - TO BE COMPLETED BY CLAUDE CODE."""
import cv2
import numpy as np


class SIFTAligner:
    """SIFT-based geometric transformation correction."""
    
    def __init__(self, min_match_count=10, ratio_threshold=0.7):
        """Initialize SIFT aligner."""
        self.sift = cv2.SIFT_create()
        self.min_match_count = min_match_count
        self.ratio_threshold = ratio_threshold
    
    def extract_keypoints(self, image: np.ndarray):
        """Extract SIFT keypoints and descriptors."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def align_images(self, source_img, source_kp, source_desc,
                     target_img, target_kp, target_desc):
        """
        Align target image to source using SIFT matching.
        
        TO BE IMPLEMENTED BY CLAUDE CODE
        """
        raise NotImplementedError("To be implemented")
PYFILE3

cat > src/attacks.py << 'PYFILE4'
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
PYFILE4

cat > watermark_cli.py << 'PYCLI'
#!/usr/bin/env python3
"""Command-line interface for watermarking system - TO BE COMPLETED."""
import sys
print("CLI tool - To be implemented by Claude Code")
print("This is a placeholder for the full implementation")
sys.exit(0)
PYCLI

chmod +x watermark_cli.py

echo ""
echo -e "${GREEN}================================================${NC}"
echo -e "${GREEN}✓ Setup complete!${NC}"
echo -e "${GREEN}================================================${NC}"
echo ""
echo -e "${BLUE}Next steps:${NC}"
echo "1. Activate virtual environment: ${GREEN}source .venv/bin/activate${NC}"
echo "2. Add your images to: ${GREEN}data/input_images/${NC}"
echo "3. Start Claude Code and provide the prompt"
echo ""
echo -e "${BLUE}Project structure:${NC}"
tree -L 2 -I '__pycache__|*.pyc|.venv' || ls -R

